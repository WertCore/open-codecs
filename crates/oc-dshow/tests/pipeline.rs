//! End-to-end test: drive the DirectShow filter through its pins, exactly as
//! a player would, and compare the delivered NV12 frames with a direct decode.

use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

use oc_media::convert::{to_nv12, to_p010};
use oc_dshow::media::{free_media_type, subtype_of, video_type};
use oc_codecs::HEVC;
use oc_media::Codec;
use oc_media::Frame;
use windows::core::{implement, Error, HRESULT, Interface, PWSTR, Result};
use windows::Win32::Foundation::{BOOL, E_NOTIMPL, E_POINTER, S_OK};
use windows::Win32::Media::DirectShow::{
    ALLOCATOR_PROPERTIES, IEnumMediaTypes, IMediaSample, IMemAllocator, IMemInputPin, IPin,
    IPin_Impl, IMemInputPin_Impl, PIN_DIRECTION, PIN_INFO, PINDIR_INPUT, PINDIR_OUTPUT,
    FORMAT_MPEG2Video, VFW_E_NOT_CONNECTED,
};
use windows::Win32::Graphics::Gdi::BITMAPINFOHEADER;
use windows::Win32::Media::MediaFoundation::{
    AM_MEDIA_TYPE, MEDIASUBTYPE_NV12, MEDIASUBTYPE_P010, MEDIATYPE_Video, MPEG2VIDEOINFO,
};
use windows::Win32::System::Com::{CoInitializeEx, CoTaskMemAlloc, CoTaskMemFree, COINIT_MULTITHREADED};

struct Capture {
    frames: Mutex<Vec<Vec<u8>>>,
    media_type: Mutex<Option<AM_MEDIA_TYPE>>,
}

#[implement(IPin, IMemInputPin)]
struct SinkPin {
    capture: Arc<Capture>,
    peer: Mutex<Option<IPin>>,
}

impl IPin_Impl for SinkPin_Impl {
    fn Connect(&self, _receive: Option<&IPin>, _mt: *const AM_MEDIA_TYPE) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn ReceiveConnection(&self, pconnector: Option<&IPin>, pmt: *const AM_MEDIA_TYPE) -> Result<()> {
        let peer = pconnector.ok_or_else(|| Error::from(E_POINTER))?;
        if pmt.is_null() {
            return Err(E_POINTER.into());
        }
        let copy = unsafe { oc_dshow::media::copy_media_type(pmt) };
        let value = unsafe { std::ptr::read(copy) };
        unsafe { CoTaskMemFree(Some(copy as *const _)) };
        *self.this.capture.media_type.lock().unwrap() = Some(value);
        *self.this.peer.lock().unwrap() = Some(peer.clone());
        Ok(())
    }

    fn Disconnect(&self) -> Result<()> {
        *self.this.peer.lock().unwrap() = None;
        Ok(())
    }

    fn ConnectedTo(&self) -> Result<IPin> {
        self.this
            .peer
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))
    }

    fn ConnectionMediaType(&self, pmt: *mut AM_MEDIA_TYPE) -> Result<()> {
        let guard = self.this.capture.media_type.lock().unwrap();
        let value = guard.as_ref().ok_or_else(|| Error::from(VFW_E_NOT_CONNECTED))?;
        unsafe { std::ptr::write(pmt, std::ptr::read(value)) };
        std::mem::forget(guard);
        Ok(())
    }

    fn QueryPinInfo(&self, pinfo: *mut PIN_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            (*pinfo).dir = PINDIR_INPUT;
            (*pinfo).pFilter = ManuallyDrop::new(None);
            let info = &mut *pinfo;
            info.achName[..4].copy_from_slice(&[b'0' as u16, 0, 0, 0]);
        }
        Ok(())
    }

    fn QueryDirection(&self) -> Result<PIN_DIRECTION> {
        Ok(PINDIR_INPUT)
    }

    fn QueryId(&self) -> Result<PWSTR> {
        Ok(wide("Sink"))
    }

    fn QueryAccept(&self, _mt: *const AM_MEDIA_TYPE) -> HRESULT {
        S_OK
    }

    fn EnumMediaTypes(&self) -> Result<IEnumMediaTypes> {
        Err(E_NOTIMPL.into())
    }

    fn QueryInternalConnections(&self, _apin: *mut Option<IPin>, napin: *mut u32) -> Result<()> {
        if !napin.is_null() {
            unsafe { *napin = 0 };
        }
        Ok(())
    }

    fn EndOfStream(&self) -> Result<()> {
        Ok(())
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

impl IMemInputPin_Impl for SinkPin_Impl {
    fn GetAllocator(&self) -> Result<IMemAllocator> {
        Err(E_NOTIMPL.into())
    }

    fn NotifyAllocator(&self, _allocator: Option<&IMemAllocator>, _read_only: BOOL) -> Result<()> {
        Ok(())
    }

    fn GetAllocatorRequirements(&self) -> Result<ALLOCATOR_PROPERTIES> {
        Ok(ALLOCATOR_PROPERTIES::default())
    }

    fn Receive(&self, psample: Option<&IMediaSample>) -> Result<()> {
        let sample = psample.ok_or_else(|| Error::from(E_POINTER))?;
        let length = unsafe { sample.GetActualDataLength() } as usize;
        let pointer = unsafe { sample.GetPointer()? };
        let data = unsafe { std::slice::from_raw_parts(pointer, length) };
        self.this.capture.frames.lock().unwrap().push(data.to_vec());
        Ok(())
    }

    fn ReceiveMultiple(&self, samples: *const Option<IMediaSample>, count: i32) -> Result<i32> {
        for index in 0..count.max(0) as usize {
            let sample = unsafe { (*samples.add(index)).clone() };
            if let Some(sample) = sample {
                self.Receive(Some(&sample))?;
            }
        }
        Ok(count)
    }

    fn ReceiveCanBlock(&self) -> Result<()> {
        Ok(())
    }
}

#[implement(IPin)]
struct SourcePin;

impl IPin_Impl for SourcePin_Impl {
    fn Connect(&self, _receive: Option<&IPin>, _mt: *const AM_MEDIA_TYPE) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn ReceiveConnection(&self, _connector: Option<&IPin>, _mt: *const AM_MEDIA_TYPE) -> Result<()> {
        Ok(())
    }

    fn Disconnect(&self) -> Result<()> {
        Ok(())
    }

    fn ConnectedTo(&self) -> Result<IPin> {
        Err(Error::from(VFW_E_NOT_CONNECTED))
    }

    fn ConnectionMediaType(&self, _pmt: *mut AM_MEDIA_TYPE) -> Result<()> {
        Err(Error::from(VFW_E_NOT_CONNECTED))
    }

    fn QueryPinInfo(&self, pinfo: *mut PIN_INFO) -> Result<()> {
        if pinfo.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            (*pinfo).dir = PINDIR_OUTPUT;
            (*pinfo).pFilter = ManuallyDrop::new(None);
            let info = &mut *pinfo;
            info.achName[..4].copy_from_slice(&[b'0' as u16, 0, 0, 0]);
        }
        Ok(())
    }

    fn QueryDirection(&self) -> Result<PIN_DIRECTION> {
        Ok(PINDIR_OUTPUT)
    }

    fn QueryId(&self) -> Result<PWSTR> {
        Ok(wide("Source"))
    }

    fn QueryAccept(&self, _mt: *const AM_MEDIA_TYPE) -> HRESULT {
        S_OK
    }

    fn EnumMediaTypes(&self) -> Result<IEnumMediaTypes> {
        Err(E_NOTIMPL.into())
    }

    fn QueryInternalConnections(&self, _apin: *mut Option<IPin>, napin: *mut u32) -> Result<()> {
        if !napin.is_null() {
            unsafe { *napin = 0 };
        }
        Ok(())
    }

    fn EndOfStream(&self) -> Result<()> {
        Ok(())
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

fn wide(text: &str) -> PWSTR {
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let memory = unsafe { CoTaskMemAlloc(units.len() * 2) } as *mut u16;
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), memory, units.len()) };
    PWSTR(memory)
}

fn find_pins(filter: &windows::Win32::Media::DirectShow::IBaseFilter) -> (IPin, IPin) {
    let enumerator = unsafe { filter.EnumPins().unwrap() };
    let mut input = None;
    let mut output = None;
    loop {
        let mut pins: [Option<IPin>; 1] = [None];
        if unsafe { enumerator.Next(&mut pins, None) }.is_err() || pins[0].is_none() {
            break;
        }
        let pin = pins[0].take().unwrap();
        match unsafe { pin.QueryDirection() }.unwrap() {
            PINDIR_INPUT => input = Some(pin),
            PINDIR_OUTPUT => output = Some(pin),
            _ => {}
        }
    }
    (input.unwrap(), output.unwrap())
}

fn input_media_type(width: u32, height: u32, extradata: &[u8]) -> AM_MEDIA_TYPE {
    let size = std::mem::size_of::<MPEG2VIDEOINFO>() + extradata.len();
    unsafe {
        let memory = CoTaskMemAlloc(size) as *mut MPEG2VIDEOINFO;
        std::ptr::write_bytes(memory as *mut u8, 0, size);
        (*memory).hdr.bmiHeader = BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width as i32,
            biHeight: height as i32,
            biPlanes: 1,
            biBitCount: 16,
            biCompression: u32::from_le_bytes(*b"HEVC"),
            biSizeImage: width * height * 3,
            ..Default::default()
        };
        (*memory).cbSequenceHeader = extradata.len() as u32;
        let destination = (memory as *mut u8).add(std::mem::offset_of!(MPEG2VIDEOINFO, dwSequenceHeader));
        std::ptr::copy_nonoverlapping(extradata.as_ptr(), destination, extradata.len());
        AM_MEDIA_TYPE {
            majortype: MEDIATYPE_Video,
            subtype: subtype_of(u32::from_le_bytes(*b"HEVC")),
            bFixedSizeSamples: BOOL(0),
            bTemporalCompression: BOOL(1),
            lSampleSize: 0,
            formattype: FORMAT_MPEG2Video,
            pUnk: ManuallyDrop::new(None),
            cbFormat: size as u32,
            pbFormat: memory as *mut u8,
        }
    }
}

fn first_clip() -> String {
    if let Ok(name) = std::env::var("OC_TEST_CLIP") {
        let clips = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/clips");
        let path = clips.join(&name);
        println!("clip: {}", name);
        return path.to_string_lossy().to_string();
    }
    let mut best = None;
    let clips = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/clips");
    for entry in std::fs::read_dir(clips).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("mp4") {
            continue;
        }
        let Ok(movie) = oc_mp4::open(path.to_str().unwrap()) else {
            continue;
        };
        let Some(track) = movie.video_track() else { continue };
        let Some(entry) = &track.sample_entry else { continue };
        if entry.hvc_c.is_none() || track.sample_count() > 40 || track.sample_count() < 2 {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        best = Some((track.sample_count(), name, path.to_string_lossy().to_string()));
    }
    let (_, name, path) = best.expect("no usable clip");
    println!("clip: {} ({})", name, path);
    path
}

fn frame_bytes(picture: &Frame, ten_bit: bool) -> Vec<u8> {
    if ten_bit {
        to_p010(picture).data
    } else {
        to_nv12(picture).data
    }
}

fn expected_frames(
    entry: &oc_mp4::hvcc::SampleEntry,
    samples: &[Vec<u8>],
    ten_bit: bool,
) -> Vec<Vec<u8>> {
    let hvcc = entry.hvc_c.as_ref().unwrap();
    let mut decoder = HEVC.create();
    for nal_type in [32u8, 33, 34] {
        for nal in hvcc.nal_units(nal_type) {
            decoder.decode(nal).unwrap();
        }
    }
    let mut frames = Vec::new();
    for sample in samples {
        for nal in oc_mp4::sample_nals(sample, entry) {
            if let Some(picture) = decoder.decode(&nal).unwrap() {
                frames.push(frame_bytes(&picture, ten_bit));
            }
        }
    }
    for picture in decoder.flush() {
        let picture = picture.expect("decode");
        frames.push(frame_bytes(&picture, ten_bit));
    }
    frames
}

/// Push every sample of `path` through the filter's pins exactly as a player
/// would, and compare the frames the renderer receives with a direct decode.
fn run(path: &str, ten_bit: bool, hvc_extradata: bool) {
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let movie = oc_mp4::open(path).unwrap();
    let track = movie.video_track().unwrap().clone();
    let entry = track.sample_entry.clone().unwrap();
    let hvcc = entry.hvc_c.clone().unwrap();
    let table = track.sample_table();
    let width = entry.width as u32;
    let height = entry.height as u32;
    let mut annex = Vec::new();
    for nal_type in [32u8, 33, 34] {
        for nal in hvcc.nal_units(nal_type) {
            annex.extend_from_slice(&[0, 0, 0, 1]);
            annex.extend_from_slice(nal);
        }
    }
    let extradata = if hvc_extradata { hvcc.to_bytes() } else { annex };
    let mut file = std::fs::File::open(path).unwrap();
    let samples: Vec<Vec<u8>> = table
        .iter()
        .map(|&(offset, size)| oc_mp4::read_at(&mut file, offset, size as usize).unwrap())
        .collect();
    let expected = expected_frames(&entry, &samples, ten_bit);

    let filter = oc_dshow::filter::create_filter(&HEVC);
    let (input_pin, output_pin) = find_pins(&filter);
    let source: IPin = SourcePin.into();
    let mut input_mt = input_media_type(width, height, &extradata);
    unsafe { input_pin.Connect(Some(&source), Some(&input_mt as *const _)).unwrap() };
    unsafe { free_media_type(&mut input_mt) };

    let capture = Arc::new(Capture {
        frames: Mutex::new(Vec::new()),
        media_type: Mutex::new(None),
    });
    let sink: IPin = SinkPin {
        capture: capture.clone(),
        peer: Mutex::new(None),
    }
    .into();
    let subtype = if ten_bit { MEDIASUBTYPE_P010 } else { MEDIASUBTYPE_NV12 };
    let mut output_mt = unsafe { video_type(subtype, width, height, ten_bit, 33_333_333) };
    unsafe { output_pin.Connect(Some(&sink), Some(&output_mt as *const _)).unwrap() };
    unsafe { free_media_type(&mut output_mt) };

    let mem_input = input_pin.cast::<IMemInputPin>().unwrap();
    let allocator = unsafe { mem_input.GetAllocator().unwrap() };
    let largest = samples.iter().map(|sample| sample.len()).max().unwrap_or(0);
    let props = ALLOCATOR_PROPERTIES {
        cBuffers: 4,
        cbBuffer: largest.max(1024) as i32,
        cbAlign: 1,
        cbPrefix: 0,
    };
    unsafe {
        allocator.SetProperties(&props).unwrap();
        allocator.Commit().unwrap();
    }
    for sample in &samples {
        let mut buffer: Option<IMediaSample> = None;
        unsafe { allocator.GetBuffer(&mut buffer, None, None, 0).unwrap() };
        let media_sample = buffer.unwrap();
        let pointer = unsafe { media_sample.GetPointer().unwrap() };
        unsafe {
            std::ptr::copy_nonoverlapping(sample.as_ptr(), pointer, sample.len());
            media_sample.SetActualDataLength(sample.len() as i32).unwrap();
        }
        unsafe { mem_input.Receive(Some(&media_sample)).unwrap() };
    }
    unsafe { input_pin.EndOfStream().unwrap() };

    let frames = capture.frames.lock().unwrap();
    assert_eq!(frames.len(), expected.len(), "frame count for {path}");
    for (index, (got, want)) in frames.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got.len(), want.len(), "frame {index} size for {path}");
        assert!(got == want, "frame {index} differs for {path}");
    }
}

#[test]
fn decodes_through_pins() {
    let path = first_clip();
    run(&path, false, false);
}

#[test]
fn decodes_through_pins_from_hvcc() {
    let path = first_clip();
    run(&path, false, true);
}

#[test]
fn decodes_ten_bit_through_pins() {
    let path = clip_path("p10.mp4");
    run(&path, true, false);
}

fn clip_path(name: &str) -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/clips")
        .join(name)
        .to_string_lossy()
        .to_string()
}
