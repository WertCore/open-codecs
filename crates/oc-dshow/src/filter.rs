//! The DirectShow filter itself: one HEVC input pin and one uncompressed
//! video output pin, driving the oc-hevc decoder.

use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use oc_hevc::decoder::Decoder;
use oc_hevc::picture::Picture;

use windows::core::{implement, Error, GUID, Interface, IUnknown, PCWSTR, PWSTR, Result, HRESULT};
use windows::Win32::Foundation::{BOOL, E_FAIL, E_NOTIMPL, E_POINTER, E_UNEXPECTED, S_FALSE, S_OK};
use windows::Win32::Media::DirectShow::{
    ALLOCATOR_PROPERTIES, FILTER_INFO, FILTER_STATE, IBaseFilter, IBaseFilter_Impl, IEnumMediaTypes,
    IEnumMediaTypes_Impl, IEnumPins, IEnumPins_Impl, IFilterGraph, IMediaFilter_Impl,
    IMediaSample, IMemAllocator, IMemInputPin, IMemInputPin_Impl, IPin, IPin_Impl, PIN_DIRECTION,
    PIN_INFO, PINDIR_INPUT, PINDIR_OUTPUT, State_Paused, State_Running, State_Stopped,
    VFW_E_ALREADY_CONNECTED, VFW_E_NOT_CONNECTED, VFW_E_TYPE_NOT_ACCEPTED,
};
use windows::Win32::Media::MediaFoundation::{
    AM_MEDIA_TYPE, FORMAT_VideoInfo2, MEDIASUBTYPE_NV12, MEDIASUBTYPE_P010, MEDIATYPE_Video,
    VIDEOINFOHEADER2,
};
use windows::Win32::Media::IReferenceClock;
use windows::Win32::System::Com::{CoTaskMemAlloc, CoTaskMemFree, IPersist_Impl};

use crate::alloc::MemAllocator;
use crate::conv::{frame_size, to_nv12, to_p010};
use crate::media::{
    copy_media_type, free_media_type, parse_input, video_type, CLSID_DECODER, MEDIASUBTYPE_HEVC,
    MEDIASUBTYPE_HEV1, MEDIASUBTYPE_HVC1, MEDIASUBTYPE_H265,
};

/// A COM pointer without a Rust lifetime. DirectShow hands objects around on one
/// thread and keeps its own references; we only convert these back to typed
/// interfaces while a method is executing.
#[derive(Clone, Copy)]
struct ComPtr(*mut c_void);

unsafe impl Send for ComPtr {}
unsafe impl Sync for ComPtr {}

impl ComPtr {
    fn null() -> ComPtr {
        ComPtr(std::ptr::null_mut())
    }

    fn new<I: Interface>(value: &I) -> ComPtr {
        ComPtr(value.as_raw())
    }

    /// Take a new reference and return it as T, if the pointer is alive.
    fn get<T: Interface>(&self) -> Option<T> {
        if self.0.is_null() {
            return None;
        }
        unsafe {
            // We do not own a reference here, so claim one on paper only:
            // forgetting it keeps the object's count untouched, while the cast
            // returns the reference the caller gets to keep.
            let unknown = IUnknown::from_raw(self.0);
            let result = unknown.cast::<T>().ok();
            std::mem::forget(unknown);
            result
        }
    }
}

/// A media type we own, freed with CoTaskMemFree when it goes away.
struct OwnedMediaType(AM_MEDIA_TYPE);

unsafe impl Send for OwnedMediaType {}
unsafe impl Sync for OwnedMediaType {}

impl OwnedMediaType {
    fn new(mt: AM_MEDIA_TYPE) -> OwnedMediaType {
        OwnedMediaType(mt)
    }

    fn duplicate(&self) -> OwnedMediaType {
        unsafe {
            let copy = copy_media_type(&self.0);
            let value = std::ptr::read(copy);
            CoTaskMemFree(Some(copy as *const _));
            OwnedMediaType::new(value)
        }
    }
}

impl Drop for OwnedMediaType {
    fn drop(&mut self) {
        unsafe { free_media_type(&mut self.0) }
    }
}

/// Own a copy of a media type allocated with CoTaskMemAlloc.
unsafe fn owned_copy(media_type: &AM_MEDIA_TYPE) -> OwnedMediaType {
    let copy = copy_media_type(media_type);
    let value = std::ptr::read(copy);
    CoTaskMemFree(Some(copy as *const _));
    OwnedMediaType::new(value)
}

/// Copy a media type into caller supplied storage, the way IPin expects.
unsafe fn copy_into(dest: *mut AM_MEDIA_TYPE, media_type: &AM_MEDIA_TYPE) {
    std::ptr::write(dest, std::ptr::read(copy_media_type(media_type)));
}

use crate::log_line;

fn copy_name(text: &str, dest: &mut [u16; 128]) {
    dest.fill(0);
    for (slot, ch) in dest.iter_mut().zip(text.encode_utf16()) {
        *slot = ch;
    }
}

/// A NUL terminated wide string allocated with CoTaskMemAlloc, as DirectShow
/// expects for pin identifiers.
fn co_wide(text: &str) -> PWSTR {
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    unsafe {
        let memory = CoTaskMemAlloc(wide.len() * 2) as *mut u16;
        std::ptr::copy_nonoverlapping(wide.as_ptr(), memory, wide.len());
        PWSTR::from_raw(memory)
    }
}

struct InConnection {
    peer: ComPtr,
    media_type: OwnedMediaType,
    nal_length: usize,
}

struct OutConnection {
    peer: ComPtr,
    input: ComPtr,
    allocator: Option<IMemAllocator>,
    width: usize,
    height: usize,
    ten_bit: bool,
    frame_ns: i64,
    next_time: i64,
    frames: u64,
}

#[derive(Clone, Copy)]
struct StreamSize {
    width: usize,
    height: usize,
    ten_bit: bool,
}

struct Core {
    decoder: Decoder,
    extradata: Option<Vec<u8>>,
    fed_extradata: bool,
    last_error: Option<String>,
}

impl Core {
    fn new() -> Core {
        Core {
            decoder: Decoder::new(),
            extradata: None,
            fed_extradata: false,
            last_error: None,
        }
    }

    fn reset(&mut self) {
        self.decoder = Decoder::new();
        self.fed_extradata = false;
    }
}

struct FilterShared {
    filter_raw: AtomicPtr<c_void>,
    input_raw: AtomicPtr<c_void>,
    output_raw: AtomicPtr<c_void>,
    name: Mutex<Vec<u16>>,
    graph: Mutex<ComPtr>,
    state: Mutex<FILTER_STATE>,
    clock: Mutex<ComPtr>,
    size: Mutex<StreamSize>,
    input: Mutex<Option<InConnection>>,
    output: Mutex<Option<OutConnection>>,
    core: Mutex<Core>,
    input_allocator: OnceLock<IMemAllocator>,
}

impl FilterShared {
    fn new() -> FilterShared {
        FilterShared {
            filter_raw: AtomicPtr::new(std::ptr::null_mut()),
            input_raw: AtomicPtr::new(std::ptr::null_mut()),
            output_raw: AtomicPtr::new(std::ptr::null_mut()),
            name: Mutex::new("OC HEVC Decoder".encode_utf16().collect()),
            graph: Mutex::new(ComPtr::null()),
            state: Mutex::new(State_Stopped),
            clock: Mutex::new(ComPtr::null()),
            size: Mutex::new(StreamSize {
                width: 1920,
                height: 1080,
                ten_bit: false,
            }),
            input: Mutex::new(None),
            output: Mutex::new(None),
            core: Mutex::new(Core::new()),
            input_allocator: OnceLock::new(),
        }
    }

    fn filter(&self) -> Option<IBaseFilter> {
        ComPtr(self.filter_raw.load(Ordering::Acquire)).get()
    }

    fn input_pin(&self) -> Option<IPin> {
        ComPtr(self.input_raw.load(Ordering::Acquire)).get()
    }

    fn output_pin(&self) -> Option<IPin> {
        ComPtr(self.output_raw.load(Ordering::Acquire)).get()
    }

    fn size(&self) -> StreamSize {
        *self.size.lock().unwrap()
    }

    fn set_size(&self, width: usize, height: usize, ten_bit: bool) {
        let mut size = self.size.lock().unwrap();
        if width > 0 && height > 0 {
            size.width = width;
            size.height = height;
            size.ten_bit = ten_bit;
        }
    }

    fn reset_decoder(&self) {
        self.core.lock().unwrap().reset();
    }

    fn end_of_stream(&self) -> Result<()> {
        let pictures = self.core.lock().unwrap().decoder.flush();
        for picture in &pictures {
            let _ = self.push_picture(picture);
        }
        self.notify_end_of_stream()
    }

    fn notify_end_of_stream(&self) -> Result<()> {
        if let Some(input) = self
            .output
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|conn| conn.peer.get::<IPin>())
        {
            unsafe { input.EndOfStream()? };
        }
        Ok(())
    }

    fn begin_flush(&self) -> Result<()> {
        self.reset_decoder();
        if let Some(input) = self
            .output
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|conn| conn.peer.get::<IPin>())
        {
            unsafe { input.BeginFlush()? };
        }
        Ok(())
    }

    fn end_flush(&self) -> Result<()> {
        self.reset_decoder();
        if let Some(input) = self
            .output
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|conn| conn.peer.get::<IPin>())
        {
            unsafe { input.EndFlush()? };
        }
        Ok(())
    }

    fn new_segment(&self, start: i64, stop: i64, rate: f64) -> Result<()> {
        if let Some(input) = self
            .output
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|conn| conn.peer.get::<IPin>())
        {
            unsafe { input.NewSegment(start, stop, rate)? };
        }
        Ok(())
    }

    /// Decode one sample worth of bitstream and hand every finished picture to
    /// the renderer.
    fn receive(&self, data: &[u8]) -> Result<()> {
        let nal_length = self
            .input
            .lock()
            .unwrap()
            .as_ref()
            .map(|conn| conn.nal_length)
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))?;
        let mut pictures = Vec::new();
        {
            let mut core = self.core.lock().unwrap();
            if !core.fed_extradata {
            if let Some(extra) = core.extradata.clone() {
                    for nal in oc_hevc::nal::split_annex_b(&extra) {
                match core.decoder.decode_nal(nal) {
                            Ok(Some(picture)) => pictures.push(picture),
                            Ok(None) => {}
                            Err(err) => {
                                core.last_error = Some(err.to_string());
                                log_line(&format!("decode error: {err}"));
                                return Err(E_FAIL.into());
                            }
                        }
                    }
                }
                core.fed_extradata = true;
            }
            let nals = split_nals(data, nal_length);
        for nal in nals {
                match core.decoder.decode_nal(nal) {
                Ok(Some(picture)) => pictures.push(picture),
                    Ok(None) => {}
                    Err(err) => {
                        core.last_error = Some(err.to_string());
                        log_line(&format!("decode error: {err}"));
                        return Err(E_FAIL.into());
                    }
                }
            }
        }
        for picture in &pictures {
            self.push_picture(picture)?;
        }
        Ok(())
    }

    /// Decode one sample handed over by ReceiveMultiple.
    fn receive_sample(&self, sample: &IMediaSample) -> Result<()> {
        let length = unsafe { sample.GetActualDataLength() };
        if length <= 0 {
            return Ok(());
        }
        let pointer = unsafe { sample.GetPointer()? };
        if pointer.is_null() {
            return Err(E_POINTER.into());
        }
        let data = unsafe { std::slice::from_raw_parts(pointer, length as usize) };
        self.receive(data)
    }

    fn push_picture(&self, picture: &Picture) -> Result<()> {
        if picture.visible_width == 0 || picture.visible_height == 0 {
            return Ok(());
        }
        self.set_size(
            picture.visible_width as usize,
            picture.visible_height as usize,
            picture.bit_depth > 8,
        );
        let mut output = self.output.lock().unwrap();
        let Some(conn) = output.as_mut() else {
            return Ok(());
        };
        let frame = if conn.ten_bit {
            to_p010(picture)
        } else {
            to_nv12(picture)
        };
        if frame.data.len() > frame_size(conn.width, conn.height, conn.ten_bit) {
            return Err(E_UNEXPECTED.into());
        }
        let allocator = conn
            .allocator
            .clone()
            .ok_or_else(|| Error::from(E_FAIL))?;
        let mut buffer: Option<IMediaSample> = None;
        unsafe {
            allocator.GetBuffer(&mut buffer, None, None, 0)?;
        }
        let sample = buffer.ok_or_else(|| Error::from(E_FAIL))?;
        let size = frame.data.len();
        if unsafe { sample.GetSize() } < size as i32 {
            return Err(E_FAIL.into());
        }
        let pointer = unsafe { sample.GetPointer()? };
        if pointer.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            std::ptr::copy_nonoverlapping(frame.data.as_ptr(), pointer, size);
            sample.SetActualDataLength(size as i32)?;
            let start = conn.next_time;
            let stop = start + conn.frame_ns;
            sample.SetTime(Some(&start), Some(&stop))?;
            sample.SetSyncPoint(BOOL(1))?;
        }
        let input = conn
            .input
            .get::<IMemInputPin>()
            .ok_or_else(|| Error::from(E_FAIL))?;
        unsafe { input.Receive(Some(&sample))? };
        conn.next_time += conn.frame_ns;
        conn.frames += 1;
        log_line(&format!(
            "frame {} {}x{} {} bytes",
            conn.frames, conn.width, conn.height, size
        ));
        Ok(())
    }
}

/// Split a sample into NAL units: Annex B start codes or a length prefix.
///
/// The prefix width normally comes from the `hvcC` of the input media type, but
/// some players hand us Annex B extradata (so the width is unknown) and a few
/// muxers pick a different width than their `hvcC` claims. A width is accepted
/// only when it walks the whole sample exactly, preferring the declared one.
/// Split a sample into NAL units: Annex B start codes or a length prefix.
///
/// A sample starting with `00 00 01` may be either Annex B or a four byte
/// length that happens to look like a start code, so the length walk gets the
/// first try, and Annex B is used when no width fits the sample exactly.
fn split_nals(data: &[u8], nal_length: usize) -> Vec<&[u8]> {
    let mut tried = [false; 5];
    for width in [nal_length, 4, 2, 1] {
        if width == 0 || width > 4 || tried[width] {
            continue;
        }
        tried[width] = true;
        if let Some(nals) = walk_nals(data, width) {
            return nals;
        }
    }
    if data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1]) {
        return oc_hevc::nal::split_annex_b(data);
    }
    walk_prefixes(data, nal_length)
}

/// Every NAL unit of `data`, or `None` when `width` does not fit the sample.
fn walk_nals(data: &[u8], width: usize) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut index = 0;
    while index < data.len() {
        if index + width > data.len() {
            return None;
        }
        let mut length = 0usize;
        for offset in 0..width {
            length = (length << 8) | data[index + offset] as usize;
        }
        index += width;
        if length == 0 || index + length > data.len() {
            return None;
        }
        let nal = &data[index..index + length];
        // Reject lengths that cannot be NAL units: a forbidden zero bit or a zero
        // temporal id means the width guess is wrong.
        if length < 2 || nal[0] & 0x80 != 0 || nal[1] & 0x07 == 0 {
            return None;
        }
        out.push(nal);
        index += length;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// The tolerant walk used when no width fits: keep what parses, stop at the
/// first length that runs past the end.
fn walk_prefixes(data: &[u8], width: usize) -> Vec<&[u8]> {
    let width = width.clamp(1, 4);
    let mut out = Vec::new();
    let mut index = 0;
    while index + width <= data.len() {
        let mut length = 0usize;
        for offset in 0..width {
            length = (length << 8) | data[index + offset] as usize;
        }
        index += width;
        if length == 0 || index + length > data.len() {
            break;
        }
        out.push(&data[index..index + length]);
        index += length;
    }
    out
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------

#[implement(IBaseFilter)]
struct DecoderFilter {
    shared: Arc<FilterShared>,
    input: IPin,
    output: IPin,
}

impl Drop for DecoderFilter {
    fn drop(&mut self) {
        self.shared
            .filter_raw
            .store(std::ptr::null_mut(), Ordering::Release);
    }
}

/// Create the filter and its two pins. The filter owns the pins; the pins keep
/// the shared state alive.
pub fn create_filter() -> IBaseFilter {
    let shared = Arc::new(FilterShared::new());
    let input: IPin = InPin {
        shared: shared.clone(),
    }
    .into();
    let output: IPin = OutPin {
        shared: shared.clone(),
    }
    .into();
    let filter: IBaseFilter = DecoderFilter {
        shared: shared.clone(),
        input: input.clone(),
        output: output.clone(),
    }
    .into();
    shared.input_raw.store(input.as_raw(), Ordering::Release);
    shared.output_raw.store(output.as_raw(), Ordering::Release);
    shared.filter_raw.store(filter.as_raw(), Ordering::Release);
    filter
}

impl IBaseFilter_Impl for DecoderFilter_Impl {
    fn EnumPins(&self) -> Result<IEnumPins> {
        let pins = vec![ComPtr::new(&self.this.input), ComPtr::new(&self.this.output)];
        let enumerator: IEnumPins = PinEnumerator {
            pins,
            index: Mutex::new(0),
        }
        .into();
        Ok(enumerator)
    }

    fn FindPin(&self, id: &PCWSTR) -> Result<IPin> {
        let wanted = unsafe { id.to_string() }.unwrap_or_default();
        let shared = &self.this.shared;
        let matches = |pin: Option<IPin>| -> Option<IPin> {
            let pin = pin?;
            let name = unsafe { pin.QueryId() }.ok()?;
            let text = unsafe { name.to_string() }.ok()?;
            unsafe { CoTaskMemFree(Some(name.as_ptr() as *const _)) };
            (text == wanted).then_some(pin)
        };
        matches(shared.input_pin())
            .or_else(|| matches(shared.output_pin()))
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))
    }

    fn QueryFilterInfo(&self, pinfo: *mut FILTER_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            let info = &mut *pinfo;
            copy_name(
                &String::from_utf16_lossy(&self.this.shared.name.lock().unwrap()),
                &mut info.achName,
            );
            info.pGraph =
                std::mem::ManuallyDrop::new(self.this.shared.graph.lock().unwrap().get::<IFilterGraph>());
        }
        Ok(())
    }

    fn JoinFilterGraph(&self, pgraph: Option<&IFilterGraph>, pname: &PCWSTR) -> Result<()> {
        *self.this.shared.graph.lock().unwrap() = match pgraph {
            Some(graph) => ComPtr::new(graph),
            None => ComPtr::null(),
        };
        if unsafe { pname.is_empty() } {
            *self.this.shared.name.lock().unwrap() = "OC HEVC Decoder".encode_utf16().collect();
        } else if let Ok(name) = unsafe { pname.to_string() } {
            *self.this.shared.name.lock().unwrap() = name.encode_utf16().collect();
        }
        Ok(())
    }

    fn QueryVendorInfo(&self) -> Result<PWSTR> {
        Err(E_NOTIMPL.into())
    }
}

impl IMediaFilter_Impl for DecoderFilter_Impl {
    fn Stop(&self) -> Result<()> {
        *self.this.shared.state.lock().unwrap() = State_Stopped;
        self.this.shared.reset_decoder();
        if let Some(output) = self.this.shared.output.lock().unwrap().as_mut() {
            output.next_time = 0;
            output.frames = 0;
        }
        Ok(())
    }

    fn Pause(&self) -> Result<()> {
        *self.this.shared.state.lock().unwrap() = State_Paused;
        Ok(())
    }

    fn Run(&self, _start: i64) -> Result<()> {
        *self.this.shared.state.lock().unwrap() = State_Running;
        Ok(())
    }

    fn GetState(&self, _millis: u32) -> Result<FILTER_STATE> {
        Ok(*self.this.shared.state.lock().unwrap())
    }

    fn SetSyncSource(&self, clock: Option<&IReferenceClock>) -> Result<()> {
        *self.this.shared.clock.lock().unwrap() = match clock {
            Some(clock) => ComPtr::new(clock),
            None => ComPtr::null(),
        };
        Ok(())
    }

    fn GetSyncSource(&self) -> Result<IReferenceClock> {
        self.this
            .shared
            .clock
            .lock()
            .unwrap()
            .get::<IReferenceClock>()
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))
    }
}

impl IPersist_Impl for DecoderFilter_Impl {
    fn GetClassID(&self) -> Result<GUID> {
        Ok(CLSID_DECODER)
    }
}
// ---------------------------------------------------------------------------
// Input pin
// ---------------------------------------------------------------------------

#[implement(IPin, IMemInputPin)]
struct InPin {
    shared: Arc<FilterShared>,
}

impl InPin {
    fn connect(&self, peer: &IPin, media_type: &AM_MEDIA_TYPE) -> Result<()> {
        let shared = &self.shared;
        if shared.input.lock().unwrap().is_some() {
            return Err(VFW_E_ALREADY_CONNECTED.into());
        }
        let parsed = unsafe { parse_input(media_type) }
            .ok_or_else(|| Error::from(VFW_E_TYPE_NOT_ACCEPTED))?;
        let mut nal_length = 4;
        if let Some(extra) = &parsed.extradata {
            if extra.first() == Some(&1) {
                if let Ok(hvcc) = oc_mp4::hvcc::HvcC::parse(extra) {
                    nal_length = hvcc.length_size();
                }
            }
        }
        let annex = parsed
            .extradata
            .as_ref()
            .map(|data| annex_b(data))
            .unwrap_or_default();
        {
            let mut core = shared.core.lock().unwrap();
            core.reset();
        core.extradata = if annex.is_empty() { None } else { Some(annex) };
        }
        let mut size = shared.size();
        if parsed.width > 0 && parsed.height > 0 {
            size.width = parsed.width as usize;
            size.height = parsed.height as usize;
        }
        if let Some(depth) = parsed.bit_depth {
            size.ten_bit = depth > 8;
        }
        *shared.size.lock().unwrap() = size;
        let me = shared
            .input_pin()
            .ok_or_else(|| Error::from(E_UNEXPECTED))?;
        unsafe { peer.ReceiveConnection(&me, media_type)? };
        *shared.input.lock().unwrap() = Some(InConnection {
            peer: ComPtr::new(peer),
            media_type: unsafe { owned_copy(media_type) },
            nal_length,
        });
        Ok(())
    }
}

/// Turn hvcC extradata into Annex B parameter sets.
fn annex_b(data: &[u8]) -> Vec<u8> {
    if data.first() == Some(&1) {
        if let Ok(hvcc) = oc_mp4::hvcc::HvcC::parse(data) {
            let mut out = Vec::new();
            for nal_type in [32u8, 33, 34] {
                for nal in hvcc.nal_units(nal_type) {
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(nal);
                }
            }
            return out;
        }
    }
    data.to_vec()
}

impl IPin_Impl for InPin_Impl {
    fn Connect(&self, preceivepin: Option<&IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        let peer = preceivepin.ok_or_else(|| Error::from(E_POINTER))?;
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        self.this.connect(peer, unsafe { &*pmt })
    }

    fn ReceiveConnection(&self, pconnector: Option<&IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        let peer = pconnector.ok_or_else(|| Error::from(E_POINTER))?;
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        self.this.connect(peer, unsafe { &*pmt })
    }

    fn Disconnect(&self) -> Result<()> {
        *self.this.shared.input.lock().unwrap() = None;
        self.this.shared.reset_decoder();
        Ok(())
    }

    fn ConnectedTo(&self) -> Result<IPin> {
        self.this
            .shared
            .input
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|conn| conn.peer.get::<IPin>())
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))
    }

    fn ConnectionMediaType(&self, pmt: *mut AM_MEDIA_TYPE) -> Result<()> {
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        let input = self.this.shared.input.lock().unwrap();
        let conn = input
            .as_ref()
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))?;
        unsafe { copy_into(pmt, &conn.media_type.0) };
        Ok(())
    }

    fn QueryPinInfo(&self, pinfo: *mut PIN_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        let shared = &self.this.shared;
        unsafe {
            let info = &mut *pinfo;
            info.dir = PINDIR_INPUT;
            info.pFilter = std::mem::ManuallyDrop::new(shared.filter());
            copy_name("HEVC input", &mut info.achName);
        }
        Ok(())
    }

    fn QueryDirection(&self) -> Result<PIN_DIRECTION> {
        Ok(PINDIR_INPUT)
    }

    fn QueryId(&self) -> Result<PWSTR> {
        Ok(co_wide("Input"))
    }

    fn QueryAccept(&self, pmt: *const AM_MEDIA_TYPE) -> HRESULT {
        if pmt.is_null() {
            return S_FALSE;
        }
        match unsafe { parse_input(pmt) } {
            Some(_) => S_OK,
            None => VFW_E_TYPE_NOT_ACCEPTED,
        }
    }

    fn EnumMediaTypes(&self) -> Result<IEnumMediaTypes> {
        let enumerator: IEnumMediaTypes = MediaTypeEnumerator {
            types: input_media_types(),
            index: Mutex::new(0),
        }
        .into();
        Ok(enumerator)
    }

    fn QueryInternalConnections(&self, apin: *mut Option<IPin>, napin: *mut u32) -> Result<()> {
        if !napin.is_null() {
            unsafe { *napin = 0 };
        }
        if apin.is_null() {
            return Ok(());
        }
        Err(E_NOTIMPL.into())
    }

    fn EndOfStream(&self) -> Result<()> {
        self.this.shared.end_of_stream()
    }

    fn BeginFlush(&self) -> Result<()> {
        self.this.shared.begin_flush()
    }

    fn EndFlush(&self) -> Result<()> {
        self.this.shared.end_flush()
    }

    fn NewSegment(&self, start: i64, stop: i64, rate: f64) -> Result<()> {
        self.this.shared.new_segment(start, stop, rate)
    }
}

impl IMemInputPin_Impl for InPin_Impl {
    fn GetAllocator(&self) -> Result<IMemAllocator> {
        let shared = &self.this.shared;
        Ok(shared
            .input_allocator
            .get_or_init(MemAllocator::new)
            .clone())
    }

    fn NotifyAllocator(&self, _allocator: Option<&IMemAllocator>, _read_only: BOOL) -> Result<()> {
        Ok(())
    }

    fn GetAllocatorRequirements(&self) -> Result<ALLOCATOR_PROPERTIES> {
        Ok(ALLOCATOR_PROPERTIES {
            cBuffers: 4,
            cbBuffer: frame_size(3840, 2160, true) as i32,
            cbAlign: 1,
            cbPrefix: 0,
        })
    }

    fn Receive(&self, psample: Option<&IMediaSample>) -> Result<()> {
        let sample = psample.ok_or_else(|| Error::from(E_POINTER))?;
        let length = unsafe { sample.GetActualDataLength() };
        if length <= 0 {
            return Ok(());
        }
        let pointer = unsafe { sample.GetPointer()? };
        if pointer.is_null() {
            return Err(E_POINTER.into());
        }
        let data = unsafe { std::slice::from_raw_parts(pointer, length as usize) };
        self.this.shared.receive(data)
    }

    fn ReceiveMultiple(&self, samples: *const Option<IMediaSample>, count: i32) -> Result<i32> {
        if samples.is_null() || count <= 0 {
            return Ok(0);
        }
        let mut delivered = 0;
        for index in 0..count as usize {
            let sample = unsafe { (*samples.add(index)).clone() };
            if let Some(sample) = sample {
                self.this.shared.receive_sample(&sample)?;
                delivered += 1;
            }
        }
        Ok(delivered)
    }

    fn ReceiveCanBlock(&self) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Output pin
// ---------------------------------------------------------------------------

#[implement(IPin)]
struct OutPin {
    shared: Arc<FilterShared>,
}

impl OutPin {
    fn connect(&self, peer: &IPin, media_type: &AM_MEDIA_TYPE) -> Result<()> {
        let shared = &self.shared;
        if shared.output.lock().unwrap().is_some() {
            return Err(VFW_E_ALREADY_CONNECTED.into());
        }
        if !output_media_type_ok(media_type, shared) {
            return Err(VFW_E_TYPE_NOT_ACCEPTED.into());
        }
        let size = shared.size();
        let ten_bit = media_type.subtype == MEDIASUBTYPE_P010;
        let frame_bytes = frame_size(size.width, size.height, ten_bit) as i32;
        let sink = peer.cast::<IMemInputPin>().ok();
        let allocator = sink
            .as_ref()
            .and_then(|sink| unsafe { sink.GetAllocator().ok() })
            .unwrap_or_else(MemAllocator::new);
        let props = ALLOCATOR_PROPERTIES {
            cBuffers: 4,
            cbBuffer: frame_bytes,
            cbAlign: 1,
            cbPrefix: 0,
        };
        unsafe {
            allocator.SetProperties(&props)?;
            allocator.Commit()?;
        }
        if let Some(sink) = &sink {
            let _ = unsafe { sink.NotifyAllocator(&allocator, BOOL(0)) };
        }
        let me = shared
            .output_pin()
            .ok_or_else(|| Error::from(E_UNEXPECTED))?;
        unsafe { peer.ReceiveConnection(&me, media_type)? };
        let mut frame_ns = 33_333_333;
        if let Some(header) = video_header(media_type) {
            if header.AvgTimePerFrame > 0 {
                frame_ns = header.AvgTimePerFrame;
            }
        }
        *shared.output.lock().unwrap() = Some(OutConnection {
            peer: ComPtr::new(peer),
            input: sink.as_ref().map(ComPtr::new).unwrap_or_else(ComPtr::null),
            allocator: Some(allocator.clone()),
            width: size.width,
            height: size.height,
            ten_bit,
            frame_ns,
            next_time: 0,
            frames: 0,
        });
        Ok(())
    }
}

fn video_header<'a>(media_type: &'a AM_MEDIA_TYPE) -> Option<&'a VIDEOINFOHEADER2> {
    if media_type.formattype != FORMAT_VideoInfo2
        || media_type.pbFormat.is_null()
        || (media_type.cbFormat as usize) < std::mem::size_of::<VIDEOINFOHEADER2>()
    {
        return None;
    }
    unsafe { (media_type.pbFormat as *const VIDEOINFOHEADER2).as_ref() }
}

fn output_media_type_ok(media_type: &AM_MEDIA_TYPE, shared: &Arc<FilterShared>) -> bool {
    if media_type.majortype != MEDIATYPE_Video {
        return false;
    }
    if media_type.subtype != MEDIASUBTYPE_NV12 && media_type.subtype != MEDIASUBTYPE_P010 {
        return false;
    }
    if media_type.formattype != FORMAT_VideoInfo2 {
        return false;
    }
    let size = shared.size();
    if let Some(header) = video_header(media_type) {
        let width = header.bmiHeader.biWidth.unsigned_abs() as usize;
        let height = header.bmiHeader.biHeight.unsigned_abs() as usize;
        if width > 0 && height > 0 && (width != size.width || height != size.height) {
            return false;
        }
    }
    true
}

fn input_media_types() -> Vec<OwnedMediaType> {
    let mut types = Vec::new();
    for subtype in [
        MEDIASUBTYPE_HEVC,
        MEDIASUBTYPE_H265,
        MEDIASUBTYPE_HVC1,
        MEDIASUBTYPE_HEV1,
    ] {
        let mut mt: AM_MEDIA_TYPE = unsafe { std::mem::zeroed() };
        mt.majortype = MEDIATYPE_Video;
        mt.subtype = subtype;
        mt.bFixedSizeSamples = BOOL(0);
        mt.bTemporalCompression = BOOL(1);
        mt.formattype = windows::Win32::Media::DirectShow::FORMAT_MPEG2Video;
        mt.pUnk = std::mem::ManuallyDrop::new(None);
        mt.cbFormat = 0;
        mt.pbFormat = std::ptr::null_mut();
        types.push(OwnedMediaType::new(mt));
    }
    types
}

fn output_media_types(size: StreamSize) -> Vec<OwnedMediaType> {
    let mut types = Vec::new();
    for (subtype, ten_bit) in [(MEDIASUBTYPE_NV12, false), (MEDIASUBTYPE_P010, true)] {
        let mt = unsafe {
            video_type(
                subtype,
                size.width as u32,
                size.height as u32,
                ten_bit,
                33_333_333,
            )
        };
        types.push(OwnedMediaType::new(mt));
    }
    types
}

impl IPin_Impl for OutPin_Impl {
    fn Connect(&self, preceivepin: Option<&IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        let peer = preceivepin.ok_or_else(|| Error::from(E_POINTER))?;
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        self.this.connect(peer, unsafe { &*pmt })
    }

    fn ReceiveConnection(&self, pconnector: Option<&IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        let peer = pconnector.ok_or_else(|| Error::from(E_POINTER))?;
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        self.this.connect(peer, unsafe { &*pmt })
    }

    fn Disconnect(&self) -> Result<()> {
        *self.this.shared.output.lock().unwrap() = None;
        Ok(())
    }

    fn ConnectedTo(&self) -> Result<IPin> {
        self.this
            .shared
            .output
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|conn| conn.peer.get::<IPin>())
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))
    }

    fn ConnectionMediaType(&self, pmt: *mut AM_MEDIA_TYPE) -> Result<()> {
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        let size = self.this.shared.size();
        let ten_bit = self
            .this
            .shared
            .output
            .lock()
            .unwrap()
            .as_ref()
            .map(|conn| conn.ten_bit)
            .unwrap_or(size.ten_bit);
        let mt = unsafe {
            video_type(
                if ten_bit { MEDIASUBTYPE_P010 } else { MEDIASUBTYPE_NV12 },
                size.width as u32,
                size.height as u32,
                ten_bit,
                33_333_333,
            )
        };
        unsafe { std::ptr::write(pmt, mt) };
        Ok(())
    }

    fn QueryPinInfo(&self, pinfo: *mut PIN_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        let shared = &self.this.shared;
        unsafe {
            let info = &mut *pinfo;
            info.dir = PINDIR_OUTPUT;
            info.pFilter = std::mem::ManuallyDrop::new(shared.filter());
            copy_name("Video output", &mut info.achName);
        }
        Ok(())
    }

    fn QueryDirection(&self) -> Result<PIN_DIRECTION> {
        Ok(PINDIR_OUTPUT)
    }

    fn QueryId(&self) -> Result<PWSTR> {
        Ok(co_wide("Output"))
    }

    fn QueryAccept(&self, pmt: *const AM_MEDIA_TYPE) -> HRESULT {
        if pmt.is_null() {
            return S_FALSE;
        }
        if output_media_type_ok(unsafe { &*pmt }, &self.this.shared) {
            S_OK
        } else {
            VFW_E_TYPE_NOT_ACCEPTED
        }
    }

    fn EnumMediaTypes(&self) -> Result<IEnumMediaTypes> {
        let enumerator: IEnumMediaTypes = MediaTypeEnumerator {
            types: output_media_types(self.this.shared.size()),
            index: Mutex::new(0),
        }
        .into();
        Ok(enumerator)
    }

    fn QueryInternalConnections(&self, apin: *mut Option<IPin>, napin: *mut u32) -> Result<()> {
        if !napin.is_null() {
            unsafe { *napin = 0 };
        }
        if apin.is_null() {
            return Ok(());
        }
        Err(E_NOTIMPL.into())
    }

    fn EndOfStream(&self) -> Result<()> {
        self.this.shared.notify_end_of_stream()
    }

    fn BeginFlush(&self) -> Result<()> {
        Ok(())
    }

    fn EndFlush(&self) -> Result<()> {
        Ok(())
    }

    fn NewSegment(&self, _start: i64, _stop: i64, _rate: f64) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Enumerators
// ---------------------------------------------------------------------------

#[implement(IEnumPins)]
struct PinEnumerator {
    pins: Vec<ComPtr>,
    index: Mutex<usize>,
}

impl IEnumPins_Impl for PinEnumerator_Impl {
    fn Next(&self, cpins: u32, pppins: *mut Option<IPin>, pcfetched: *mut u32) -> HRESULT {
        if pppins.is_null() {
            return E_POINTER;
        }
        let mut fetched = 0;
        {
            let mut index = self.this.index.lock().unwrap();
            for slot in 0..cpins as usize {
                if *index >= self.this.pins.len() {
                    break;
                }
                let pin = self.this.pins[*index].get::<IPin>();
                unsafe { *pppins.add(slot) = pin };
                *index += 1;
                fetched += 1;
            }
        }
        if !pcfetched.is_null() {
            unsafe { *pcfetched = fetched };
        }
        if fetched == cpins { S_OK } else { S_FALSE }
    }

    fn Skip(&self, cpins: u32) -> Result<()> {
        let mut index = self.this.index.lock().unwrap();
        *index = (*index + cpins as usize).min(self.this.pins.len());
        Ok(())
    }

    fn Reset(&self) -> Result<()> {
        *self.this.index.lock().unwrap() = 0;
        Ok(())
    }

    fn Clone(&self) -> Result<IEnumPins> {
        let index = *self.this.index.lock().unwrap();
        let enumerator: IEnumPins = PinEnumerator {
            pins: self.this.pins.clone(),
            index: Mutex::new(index),
        }
        .into();
        Ok(enumerator)
    }
}

#[implement(IEnumMediaTypes)]
struct MediaTypeEnumerator {
    types: Vec<OwnedMediaType>,
    index: Mutex<usize>,
}

impl IEnumMediaTypes_Impl for MediaTypeEnumerator_Impl {
    fn Next(
        &self,
        cmediatypes: u32,
        ppmediatypes: *mut *mut AM_MEDIA_TYPE,
        pcfetched: *mut u32,
    ) -> HRESULT {
        if ppmediatypes.is_null() {
            return E_POINTER;
        }
        let mut fetched = 0;
        {
            let mut index = self.this.index.lock().unwrap();
            for slot in 0..cmediatypes as usize {
                if *index >= self.this.types.len() {
                    break;
                }
                let copy = unsafe { copy_media_type(&self.this.types[*index].0) };
                unsafe { *ppmediatypes.add(slot) = copy };
                *index += 1;
                fetched += 1;
            }
        }
        if !pcfetched.is_null() {
            unsafe { *pcfetched = fetched };
        }
        if fetched == cmediatypes { S_OK } else { S_FALSE }
    }

    fn Skip(&self, cmediatypes: u32) -> Result<()> {
        let mut index = self.this.index.lock().unwrap();
        *index = (*index + cmediatypes as usize).min(self.this.types.len());
        Ok(())
    }

    fn Reset(&self) -> Result<()> {
        *self.this.index.lock().unwrap() = 0;
        Ok(())
    }

    fn Clone(&self) -> Result<IEnumMediaTypes> {
        let index = *self.this.index.lock().unwrap();
        let types = self.this.types.iter().map(OwnedMediaType::duplicate).collect();
        let enumerator: IEnumMediaTypes = MediaTypeEnumerator {
            types,
            index: Mutex::new(index),
        }
        .into();
        Ok(enumerator)
    }
}
