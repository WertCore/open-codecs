//! Media type helpers shared by the transform and its tests.

use std::mem::ManuallyDrop;

use oc_media::convert::frame_size as packed_size;
use oc_media::Codec;
use windows::core::{Error, Result, GUID};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Media::MediaFoundation::{
    IMFMediaType, MFCreateMediaType, MFMediaType_Video, MFVideoFormat_NV12, MFVideoFormat_P010,
    MFVideoInterlace_Progressive, MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_FRAME_RATE,
    MF_MT_FRAME_SIZE, MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_MPEG_SEQUENCE_HEADER,
    MF_MT_PIXEL_ASPECT_RATIO, MF_MT_SUBTYPE,
};
use windows::Win32::System::Com::CoTaskMemFree;

/// A FOURCC packed into the data1 field of a MFVideoFormat subtype.
pub fn subtype_of(fourcc: u32) -> GUID {
    GUID::from_values(
        fourcc,
        0,
        0x0010,
        [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
    )
}

/// The compressed subtype a codec advertises.
pub fn input_subtype(codec: &dyn Codec) -> GUID {
    subtype_of(codec.info().fourccs[0])
}

/// Build a complete video media type for a subtype.
pub fn video_type(
    subtype: GUID,
    width: u32,
    height: u32,
    frame_rate: (u32, u32),
) -> Result<IMFMediaType> {
    let media_type = unsafe { MFCreateMediaType() }?;
    unsafe {
        media_type.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        media_type.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
        media_type.SetUINT64(&MF_MT_FRAME_SIZE, ((width as u64) << 32) | height as u64)?;
        media_type.SetUINT64(
            &MF_MT_FRAME_RATE,
            ((frame_rate.0 as u64) << 32) | frame_rate.1 as u64,
        )?;
        media_type.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, (1u64 << 32) | 1)?;
        media_type.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
        media_type.SetUINT32(&MF_MT_ALL_SAMPLES_INDEPENDENT, 1)?;
    }
    Ok(media_type)
}

/// A media type that only names the compression, which is what a decoder
/// advertises as its first available input type.
pub fn partial_video_type(subtype: GUID) -> Result<IMFMediaType> {
    let media_type = unsafe { MFCreateMediaType() }?;
    unsafe {
        media_type.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        media_type.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
    }
    Ok(media_type)
}

/// Attach an Annex B parameter set blob to a media type.
pub fn set_sequence_header(media_type: &IMFMediaType, blob: &[u8]) -> Result<()> {
    unsafe { media_type.SetBlob(&MF_MT_MPEG_SEQUENCE_HEADER, blob) }
}

/// Read the width and height out of MF_MT_FRAME_SIZE.
pub fn frame_size(media_type: &IMFMediaType) -> Option<(u32, u32)> {
    let value = unsafe { media_type.GetUINT64(&MF_MT_FRAME_SIZE) }.ok()?;
    Some(((value >> 32) as u32, value as u32))
}

/// Read a numerator and denominator out of MF_MT_FRAME_RATE.
pub fn frame_rate(media_type: &IMFMediaType) -> Option<(u32, u32)> {
    let value = unsafe { media_type.GetUINT64(&MF_MT_FRAME_RATE) }.ok()?;
    let (numerator, denominator) = ((value >> 32) as u32, value as u32);
    (numerator != 0 && denominator != 0).then_some((numerator, denominator))
}

/// Copy one blob attribute out of a media type.
pub fn blob(media_type: &IMFMediaType, key: &GUID) -> Option<Vec<u8>> {
    let mut pointer = std::ptr::null_mut();
    let mut size = 0u32;
    unsafe { media_type.GetAllocatedBlob(key, &mut pointer, &mut size) }.ok()?;
    if pointer.is_null() {
        return Some(Vec::new());
    }
    let data = unsafe { std::slice::from_raw_parts(pointer, size as usize) }.to_vec();
    unsafe { CoTaskMemFree(Some(pointer as *const _)) };
    Some(data)
}

/// Bytes one decoded frame occupies in the requested output form.
pub fn frame_bytes(width: u32, height: u32, ten_bit: bool) -> usize {
    packed_size(width as usize, height as usize, ten_bit)
}

/// Wrap a media type in an owned, manually released pointer for tests.
pub fn owned(media_type: IMFMediaType) -> ManuallyDrop<Option<IMFMediaType>> {
    ManuallyDrop::new(Some(media_type))
}

/// Build the input type a source reader would propose.
pub fn input_type(
    codec: &dyn Codec,
    width: u32,
    height: u32,
    frame_rate: (u32, u32),
    extradata: &[u8],
) -> Result<IMFMediaType> {
    let media_type = video_type(input_subtype(codec), width, height, frame_rate)?;
    if !extradata.is_empty() {
        set_sequence_header(&media_type, extradata)?;
    }
    Ok(media_type)
}

/// Check that a proposed input type is one of the codec's fourccs.
pub fn input_subtype_of(codec: &dyn Codec, media_type: &IMFMediaType) -> Option<u32> {
    let subtype = unsafe { media_type.GetGUID(&MF_MT_SUBTYPE) }.ok()?;
    codec
        .info()
        .fourccs
        .iter()
        .copied()
        .find(|fourcc| subtype_of(*fourcc) == subtype)
}

/// The two output forms the transform offers, preferred first for the current
/// stream depth.
pub fn output_subtypes(ten_bit: bool) -> [GUID; 2] {
    if ten_bit {
        [MFVideoFormat_P010, MFVideoFormat_NV12]
    } else {
        [MFVideoFormat_NV12, MFVideoFormat_P010]
    }
}

/// Validate that an output subtype is one the transform packs.
pub fn is_output_subtype(subtype: &GUID) -> bool {
    *subtype == MFVideoFormat_NV12 || *subtype == MFVideoFormat_P010
}

/// Return E_INVALIDARG for a malformed request.
pub fn invalid_argument() -> Error {
    Error::from(E_INVALIDARG)
}
