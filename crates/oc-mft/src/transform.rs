//! The Media Foundation decoder transform: one codec from the registry driven
//! through IMFTransform, exactly the way the Media Foundation pipeline drives
//! the in-box decoders.

use std::collections::VecDeque;
use std::sync::Mutex;

use oc_media::convert::{frame_size as packed_size, to_nv12, to_p010};
use oc_media::{Codec, Config, Decoder as FrameDecoder, Frame};
use windows::core::{implement, Result};
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER};
use windows::Win32::Media::MediaFoundation::{
    IMFMediaBuffer, IMFMediaType, IMFSample, IMFTransform, IMFTransform_Impl, MFCreateMemoryBuffer,
    MFCreateSample, MFMediaType_Video, MFVideoFormat_HEVC_ES, MFT_INPUT_STATUS_ACCEPT_DATA,
    MFT_INPUT_STREAM_INFO, MFT_INPUT_STREAM_SINGLE_SAMPLE_PER_BUFFER,
    MFT_INPUT_STREAM_WHOLE_SAMPLES, MFT_MESSAGE_COMMAND_DRAIN, MFT_MESSAGE_COMMAND_FLUSH,
    MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, MFT_MESSAGE_NOTIFY_END_OF_STREAM, MFT_MESSAGE_TYPE,
    MFT_OUTPUT_DATA_BUFFER, MFT_OUTPUT_STATUS_SAMPLE_READY, MFT_OUTPUT_STREAM_FIXED_SAMPLE_SIZE,
    MFT_OUTPUT_STREAM_INFO, MFT_OUTPUT_STREAM_SINGLE_SAMPLE_PER_BUFFER,
    MFT_OUTPUT_STREAM_WHOLE_SAMPLES, MF_E_BUFFERTOOSMALL, MF_E_INVALIDMEDIATYPE,
    MF_E_INVALIDSTREAMNUMBER, MF_E_INVALIDTYPE, MF_E_NOTACCEPTING, MF_E_NO_MORE_TYPES,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE, MF_E_TRANSFORM_TYPE_NOT_SET,
    MF_MT_MAJOR_TYPE, MF_MT_MPEG_SEQUENCE_HEADER, MF_MT_SUBTYPE,
};

use crate::media;

/// Cap decoded frames held for the caller before ProcessInput starts refusing
/// data. Four frames is far more than any HEVC reorder depth.
const MAX_PENDING: usize = 4;

struct State {
    input_type: Option<IMFMediaType>,
    output_type: Option<IMFMediaType>,
    decoder: Option<Box<dyn FrameDecoder>>,
    parameter_sets: Vec<Vec<u8>>,
    length_size: usize,
    width: u32,
    height: u32,
    frame_rate: (u32, u32),
    frame_duration: i64,
    source_ten_bit: bool,
    output_ten_bit: bool,
    pending: VecDeque<Frame>,
    /// (time, duration) of input samples in arrival order, consumed one
    /// per output frame so variable-frame-rate streams keep their timing
    /// instead of the negotiated constant frame duration.  Frames are
    /// assigned in decode order, so with B-frame reordering the times are
    /// shifted by the reorder depth (clamped monotonic here); exact PTS
    /// assignment would need timestamp plumbing through oc-media.
    sample_times: VecDeque<(i64, i64)>,
    next_time: Option<i64>,
    started: bool,
}

impl State {
    fn new() -> State {
        State {
            input_type: None,
            output_type: None,
            decoder: None,
            parameter_sets: Vec::new(),
            length_size: 4,
            width: 0,
            height: 0,
            frame_rate: (30, 1),
            frame_duration: 333_667,
            source_ten_bit: false,
            output_ten_bit: false,
            pending: VecDeque::new(),
            sample_times: VecDeque::new(),
            next_time: None,
            started: false,
        }
    }

    fn start_decoder(&mut self, codec: &dyn Codec) {
        self.pending.clear();
        self.sample_times.clear();
        self.next_time = None;
        let mut decoder = codec.create();
        for parameter_set in &self.parameter_sets {
            if let Ok(Some(frame)) = decoder.decode(parameter_set) {
                self.pending.push_back(frame);
            }
        }
        self.decoder = Some(decoder);
    }

    fn output_frame_size(&self) -> usize {
        packed_size(
            self.width as usize,
            self.height as usize,
            self.output_ten_bit,
        )
    }
}

/// The transform object. One instance decodes one stream.
#[implement(IMFTransform)]
pub struct DecoderMft {
    codec: &'static dyn Codec,
    state: Mutex<State>,
}

impl DecoderMft {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn frame_duration_for(rate: Option<(u32, u32)>) -> i64 {
        match rate {
            Some((numerator, denominator)) => {
                ((10_000_000u64 * denominator as u64) / numerator.max(1) as u64) as i64
            }
            None => 333_667,
        }
    }
}

/// Create a transform for a codec; this is what DllGetClassObject returns.
pub fn create_transform(codec: &'static dyn Codec) -> IMFTransform {
    DecoderMft {
        codec,
        state: Mutex::new(State::new()),
    }
    .into()
}

/// Copy the compressed bytes of one sample into a plain vector.
fn sample_bytes(sample: &IMFSample) -> Result<Vec<u8>> {
    let buffer: IMFMediaBuffer = unsafe { sample.ConvertToContiguousBuffer() }?;
    let mut pointer = std::ptr::null_mut();
    let mut maximum = 0u32;
    let mut current = 0u32;
    unsafe {
        buffer.Lock(
            &mut pointer,
            Some(std::ptr::from_mut(&mut maximum)),
            Some(std::ptr::from_mut(&mut current)),
        )?
    };
    if pointer.is_null() || current as usize > maximum as usize {
        unsafe { buffer.Unlock()? };
        return Err(E_POINTER.into());
    }
    let data = unsafe { std::slice::from_raw_parts(pointer, current as usize) }.to_vec();
    unsafe { buffer.Unlock()? };
    Ok(data)
}

/// Write one packed frame into a caller supplied sample.
fn write_sample(sample: &IMFSample, data: &[u8]) -> Result<()> {
    let buffer = match unsafe { sample.ConvertToContiguousBuffer() } {
        Ok(buffer) => buffer,
        Err(_) => {
            let buffer = unsafe { MFCreateMemoryBuffer(data.len() as u32) }?;
            unsafe { sample.AddBuffer(&buffer)? };
            buffer
        }
    };
    let mut pointer = std::ptr::null_mut();
    let mut maximum = 0u32;
    let mut current = 0u32;
    unsafe {
        buffer.Lock(
            &mut pointer,
            Some(std::ptr::from_mut(&mut maximum)),
            Some(std::ptr::from_mut(&mut current)),
        )?
    };
    if pointer.is_null() || (maximum as usize) < data.len() {
        unsafe { buffer.Unlock()? };
        return Err(MF_E_BUFFERTOOSMALL.into());
    }
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), pointer, data.len());
        buffer.SetCurrentLength(data.len() as u32)?;
        buffer.Unlock()?;
    }
    Ok(())
}

impl IMFTransform_Impl for DecoderMft_Impl {
    fn GetStreamLimits(
        &self,
        pdwinputminimum: *mut u32,
        pdwinputmaximum: *mut u32,
        pdwoutputminimum: *mut u32,
        pdwoutputmaximum: *mut u32,
    ) -> Result<()> {
        if pdwinputminimum.is_null()
            || pdwinputmaximum.is_null()
            || pdwoutputminimum.is_null()
            || pdwoutputmaximum.is_null()
        {
            return Err(E_POINTER.into());
        }
        unsafe {
            *pdwinputminimum = 1;
            *pdwinputmaximum = 1;
            *pdwoutputminimum = 1;
            *pdwoutputmaximum = 1;
        }
        Ok(())
    }

    fn GetStreamCount(&self, pcinputstreams: *mut u32, pcoutputstreams: *mut u32) -> Result<()> {
        if pcinputstreams.is_null() || pcoutputstreams.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            *pcinputstreams = 1;
            *pcoutputstreams = 1;
        }
        Ok(())
    }

    fn GetStreamIDs(
        &self,
        _dwinputidarraysize: u32,
        _pdwinputids: *mut u32,
        _dwoutputidarraysize: u32,
        _pdwoutputids: *mut u32,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn GetInputStreamInfo(
        &self,
        dwinputstreamid: u32,
        pstreaminfo: *mut MFT_INPUT_STREAM_INFO,
    ) -> Result<()> {
        if dwinputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        if pstreaminfo.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe {
            *pstreaminfo = MFT_INPUT_STREAM_INFO {
                hnsMaxLatency: 0,
                dwFlags: MFT_INPUT_STREAM_WHOLE_SAMPLES.0 as u32
                    | MFT_INPUT_STREAM_SINGLE_SAMPLE_PER_BUFFER.0 as u32,
                cbSize: 0,
                cbMaxLookahead: 0,
                cbAlignment: 0,
            }
        };
        Ok(())
    }

    fn GetOutputStreamInfo(&self, dwoutputstreamid: u32) -> Result<MFT_OUTPUT_STREAM_INFO> {
        if dwoutputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let state = self.this.lock();
        Ok(MFT_OUTPUT_STREAM_INFO {
            dwFlags: MFT_OUTPUT_STREAM_WHOLE_SAMPLES.0 as u32
                | MFT_OUTPUT_STREAM_SINGLE_SAMPLE_PER_BUFFER.0 as u32
                | MFT_OUTPUT_STREAM_FIXED_SAMPLE_SIZE.0 as u32,
            cbSize: state.output_frame_size() as u32,
            cbAlignment: 0,
        })
    }

    fn GetAttributes(&self) -> Result<windows::Win32::Media::MediaFoundation::IMFAttributes> {
        Err(E_NOTIMPL.into())
    }

    fn GetInputStreamAttributes(
        &self,
        _dwinputstreamid: u32,
    ) -> Result<windows::Win32::Media::MediaFoundation::IMFAttributes> {
        Err(E_NOTIMPL.into())
    }

    fn GetOutputStreamAttributes(
        &self,
        _dwoutputstreamid: u32,
    ) -> Result<windows::Win32::Media::MediaFoundation::IMFAttributes> {
        Err(E_NOTIMPL.into())
    }

    fn DeleteInputStream(&self, _dwstreamid: u32) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn AddInputStreams(&self, _cstreams: u32, _adwstreamids: *const u32) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn GetInputAvailableType(
        &self,
        dwinputstreamid: u32,
        dwtypeindex: u32,
    ) -> Result<IMFMediaType> {
        if dwinputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let state = self.this.lock();
        if let Some(input_type) = &state.input_type {
            if dwtypeindex != 0 {
                return Err(MF_E_NO_MORE_TYPES.into());
            }
            return Ok(input_type.clone());
        }
        // Every compressed subtype the codec advertises is offered in turn.
        // A container hands the decoder the fourcc from its sample entry
        // (hvc1, hev1, ...), so offering only the first one leaves the
        // topology unable to connect.
        let fourccs = self.this.codec.info().fourccs;
        let Some(&fourcc) = fourccs.get(dwtypeindex as usize) else {
            return Err(MF_E_NO_MORE_TYPES.into());
        };
        let media_type = media::partial_video_type(media::subtype_of(fourcc))?;
        if !state.parameter_sets.is_empty() {
            let mut annex_b = Vec::new();
            for parameter_set in &state.parameter_sets {
                annex_b.extend_from_slice(&[0, 0, 0, 1]);
                annex_b.extend_from_slice(parameter_set);
            }
            media::set_sequence_header(&media_type, &annex_b)?;
        }
        Ok(media_type)
    }

    fn GetOutputAvailableType(
        &self,
        dwoutputstreamid: u32,
        dwtypeindex: u32,
    ) -> Result<IMFMediaType> {
        if dwoutputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let state = self.this.lock();
        if state.input_type.is_none() || state.width == 0 || state.height == 0 {
            return Err(MF_E_TRANSFORM_TYPE_NOT_SET.into());
        }
        let subtypes = media::output_subtypes(state.source_ten_bit);
        let subtype = *subtypes
            .get(dwtypeindex as usize)
            .ok_or_else(|| windows::core::Error::from(MF_E_NO_MORE_TYPES))?;
        media::video_type(subtype, state.width, state.height, state.frame_rate)
    }

    fn SetInputType(
        &self,
        dwinputstreamid: u32,
        ptype: Option<&IMFMediaType>,
        _dwflags: u32,
    ) -> Result<()> {
        if dwinputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let mut state = self.this.lock();
        let Some(input_type) = ptype else {
            state.input_type = None;
            state.decoder = None;
            state.pending.clear();
            state.next_time = None;
            return Ok(());
        };
        let major = unsafe { input_type.GetGUID(&MF_MT_MAJOR_TYPE) }?;
        if major != MFMediaType_Video {
            return Err(MF_E_INVALIDMEDIATYPE.into());
        }
        let subtype = unsafe { input_type.GetGUID(&MF_MT_SUBTYPE) }?;
        if subtype != MFVideoFormat_HEVC_ES
            && media::input_subtype_of(self.this.codec, input_type).is_none()
        {
            return Err(MF_E_INVALIDMEDIATYPE.into());
        }
        let (width, height) = media::frame_size(input_type)
            .ok_or_else(|| windows::core::Error::from(MF_E_INVALIDMEDIATYPE))?;
        if width == 0 || height == 0 {
            return Err(MF_E_INVALIDMEDIATYPE.into());
        }
        let extradata = media::blob(input_type, &MF_MT_MPEG_SEQUENCE_HEADER).unwrap_or_default();
        let config: Config = if extradata.is_empty() {
            Config::default()
        } else {
            self.this
                .codec
                .parse_config(&extradata)
                .map_err(|_| windows::core::Error::from(MF_E_INVALIDMEDIATYPE))?
        };
        state.input_type = Some(input_type.clone());
        state.parameter_sets = config.parameter_sets;
        state.length_size = if config.length_size == 0 {
            4
        } else {
            config.length_size
        };
        // Report the visible (cropped) size when the parameter sets carry it,
        // so the player negotiates the display size before the first frame.
        // Players such as Windows Media Player Legacy do not renegotiate on
        // MF_E_TRANSFORM_STREAM_CHANGE.
        let (width, height) = match config.display_size {
            Some((display_width, display_height))
                if display_width > 0 && display_height > 0 =>
            {
                (display_width, display_height)
            }
            _ => (width, height),
        };
        state.width = width;
        state.height = height;
        state.source_ten_bit = config.bit_depth.map(|depth| depth > 8).unwrap_or(false);
        state.frame_rate = media::frame_rate(input_type).unwrap_or((30, 1));
        state.frame_duration = DecoderMft::frame_duration_for(media::frame_rate(input_type));
        if let Some(output_type) = &state.output_type {
            if let Some(subtype) = unsafe { output_type.GetGUID(&MF_MT_SUBTYPE) }.ok() {
                state.output_ten_bit =
                    subtype == windows::Win32::Media::MediaFoundation::MFVideoFormat_P010;
            }
        }
        let codec = self.this.codec;
        state.start_decoder(codec);
        Ok(())
    }

    fn SetOutputType(
        &self,
        dwoutputstreamid: u32,
        ptype: Option<&IMFMediaType>,
        _dwflags: u32,
    ) -> Result<()> {
        if dwoutputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let mut state = self.this.lock();
        let Some(output_type) = ptype else {
            state.output_type = None;
            return Ok(());
        };
        let major = unsafe { output_type.GetGUID(&MF_MT_MAJOR_TYPE) }?;
        if major != MFMediaType_Video {
            return Err(MF_E_INVALIDMEDIATYPE.into());
        }
        let subtype = unsafe { output_type.GetGUID(&MF_MT_SUBTYPE) }?;
        if !media::is_output_subtype(&subtype) {
            return Err(MF_E_INVALIDMEDIATYPE.into());
        }
        if state.input_type.is_none() {
            return Err(MF_E_TRANSFORM_TYPE_NOT_SET.into());
        }
        state.output_ten_bit =
            subtype == windows::Win32::Media::MediaFoundation::MFVideoFormat_P010;
        state.output_type = Some(output_type.clone());
        Ok(())
    }

    fn GetInputCurrentType(&self, dwinputstreamid: u32) -> Result<IMFMediaType> {
        if dwinputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let state = self.this.lock();
        state
            .input_type
            .clone()
            .ok_or_else(|| windows::core::Error::from(MF_E_TRANSFORM_TYPE_NOT_SET))
    }

    fn GetOutputCurrentType(&self, dwoutputstreamid: u32) -> Result<IMFMediaType> {
        if dwoutputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let state = self.this.lock();
        state
            .output_type
            .clone()
            .ok_or_else(|| windows::core::Error::from(MF_E_TRANSFORM_TYPE_NOT_SET))
    }

    fn GetInputStatus(&self, dwinputstreamid: u32) -> Result<u32> {
        if dwinputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let state = self.this.lock();
        if state.pending.len() >= MAX_PENDING {
            Ok(0)
        } else {
            Ok(MFT_INPUT_STATUS_ACCEPT_DATA.0 as u32)
        }
    }

    fn GetOutputStatus(&self) -> Result<u32> {
        let state = self.this.lock();
        if state.pending.is_empty() {
            Ok(0)
        } else {
            Ok(MFT_OUTPUT_STATUS_SAMPLE_READY.0 as u32)
        }
    }

    fn SetOutputBounds(&self, _hnslowerbound: i64, _hnsupperbound: i64) -> Result<()> {
        Ok(())
    }

    fn ProcessEvent(
        &self,
        _dwinputstreamid: u32,
        _pevent: Option<&windows::Win32::Media::MediaFoundation::IMFMediaEvent>,
    ) -> Result<()> {
        Err(E_NOTIMPL.into())
    }

    fn ProcessMessage(&self, emessage: MFT_MESSAGE_TYPE, _ulparam: usize) -> Result<()> {
        let mut state = self.this.lock();
        if emessage.0 == MFT_MESSAGE_COMMAND_FLUSH.0 {
            if state.input_type.is_some() {
                let codec = self.this.codec;
                state.start_decoder(codec);
            }
        } else if emessage.0 == MFT_MESSAGE_NOTIFY_BEGIN_STREAMING.0 {
            state.started = true;
        } else if emessage.0 == MFT_MESSAGE_NOTIFY_END_OF_STREAM.0
            || emessage.0 == MFT_MESSAGE_COMMAND_DRAIN.0
        {
            if let Some(decoder) = state.decoder.as_mut() {
                for frame in decoder.flush() {
                    match frame {
                        Ok(frame) => state.pending.push_back(frame),
                        Err(error) => crate::log_line(&format!("decode failed: {error}")),
                    }
                }
            }
        }
        Ok(())
    }

    fn ProcessInput(
        &self,
        dwinputstreamid: u32,
        psample: Option<&IMFSample>,
        _dwflags: u32,
    ) -> Result<()> {
        if dwinputstreamid != 0 {
            return Err(MF_E_INVALIDSTREAMNUMBER.into());
        }
        let Some(sample) = psample else {
            return Err(E_POINTER.into());
        };
        let mut state = self.this.lock();
        if state.decoder.is_none() {
            return Err(MF_E_TRANSFORM_TYPE_NOT_SET.into());
        }
        if state.pending.len() >= MAX_PENDING {
            return Err(MF_E_NOTACCEPTING.into());
        }
        let sample_time = unsafe { sample.GetSampleTime() }.ok();
        if state.next_time.is_none() {
            state.next_time = Some(sample_time.unwrap_or(0));
        }
        if let Some(t) = sample_time {
            let d = unsafe { sample.GetSampleDuration() }
                .ok()
                .filter(|&d| d > 0)
                .unwrap_or(state.frame_duration);
            state.sample_times.push_back((t, d));
        }
        let data = sample_bytes(sample)?;
        let Some(nals) = self.this.codec.split(&data, state.length_size) else {
            return Err(MF_E_INVALIDTYPE.into());
        };
        let mut produced = Vec::new();
        let mut result = Ok(());
        {
            let decoder = state
                .decoder
                .as_mut()
                .ok_or_else(|| windows::core::Error::from(E_FAIL))?;
            for nal in nals {
                match decoder.decode(nal) {
                    Ok(Some(frame)) => produced.push(frame),
                    Ok(None) => {}
                    // It may belong to an earlier picture than this sample
                    // does, so the rest of the sample is decoded all the same.
                    Err(error) => {
                        crate::log_line(&format!("decode failed: {error}"));
                        result = Err(E_FAIL.into());
                    }
                }
            }
        }
        state.pending.extend(produced);
        result
    }

    fn ProcessOutput(
        &self,
        _dwflags: u32,
        coutputbuffercount: u32,
        poutputsamples: *mut MFT_OUTPUT_DATA_BUFFER,
        pdwstatus: *mut u32,
    ) -> Result<()> {
        if poutputsamples.is_null() || pdwstatus.is_null() {
            return Err(E_POINTER.into());
        }
        if coutputbuffercount < 1 {
            return Err(E_INVALIDARG.into());
        }
        let mut state = self.this.lock();
        if state.decoder.is_none() || state.output_type.is_none() {
            return Err(MF_E_TRANSFORM_TYPE_NOT_SET.into());
        }
        let Some(frame) = state.pending.front() else {
            return Err(MF_E_TRANSFORM_NEED_MORE_INPUT.into());
        };
        // A stream whose first frames show new dimensions needs one more round
        // of type negotiation, as any Media Foundation decoder does.
        let (width, height) = (frame.info.width as u32, frame.info.height as u32);
        if width != state.width || height != state.height {
            state.width = width;
            state.height = height;
            return Err(MF_E_TRANSFORM_STREAM_CHANGE.into());
        }
        let frame = state.pending.pop_front().expect("frame was peeked");
        let packed = if state.output_ten_bit {
            to_p010(&frame)
        } else {
            to_nv12(&frame)
        };
        let outputs =
            unsafe { std::slice::from_raw_parts_mut(poutputsamples, coutputbuffercount as usize) };
        let entry = &mut outputs[0];
        let provided: Option<IMFSample> = {
            let option: &Option<IMFSample> = &entry.pSample;
            option.clone()
        };
        let target = match provided {
            Some(sample) => sample,
            None => {
                let sample = unsafe { MFCreateSample()? };
                entry.pSample = std::mem::ManuallyDrop::new(Some(sample.clone()));
                sample
            }
        };
        write_sample(&target, &packed.data)?;
        let (time, duration) = if let Some((t, d)) = state.sample_times.pop_front() {
            (t.max(state.next_time.unwrap_or(t)), d.max(1))
        } else {
            (state.next_time.unwrap_or(0), state.frame_duration.max(1))
        };
        unsafe {
            target.SetSampleTime(time)?;
            target.SetSampleDuration(duration)?;
        }
        entry.dwStatus = 0;
        entry.pEvents = std::mem::ManuallyDrop::new(None);
        state.next_time = Some(time + duration);
        unsafe { *pdwstatus = 0 };
        Ok(())
    }
}
