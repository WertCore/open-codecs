//! Media type construction and the parameter sets carried by the input type.

use std::mem::size_of;

use windows::core::GUID;
use windows::Win32::Foundation::{BOOL, RECT};
use windows::Win32::Graphics::Gdi::BITMAPINFOHEADER;
use windows::Win32::Media::DirectShow::FORMAT_MPEG2Video;
use windows::Win32::Media::MediaFoundation::{
    AM_MEDIA_TYPE, FORMAT_VideoInfo2, MEDIASUBTYPE_NV12, MEDIASUBTYPE_P010, MEDIATYPE_Video,
    MPEG2VIDEOINFO, VIDEOINFOHEADER2,
};
use windows::Win32::System::Com::{CoTaskMemAlloc, CoTaskMemFree};

use oc_media::convert::frame_size;
use oc_media::Codec;

/// The `data2..data4` half of a DirectShow video subtype, which is the same for
/// every FOURCC based type: `{FOURCC-0000-0010-8000-00AA00389B71}`.
fn is_subtype_base(subtype: &GUID) -> bool {
    subtype.data2 == 0
        && subtype.data3 == 0x0010
        && subtype.data4 == [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71]
}

/// The DirectShow subtype for a FOURCC, as DirectShow stores it.
pub fn subtype_of(value: u32) -> GUID {
    GUID::from_values(
        value,
        0,
        0x0010,
        [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
    )
}

/// The codec that owns a compressed subtype, when the type is one of ours.
pub fn codec_for_subtype(subtype: &GUID) -> Option<&'static dyn Codec> {
    if !is_subtype_base(subtype) {
        return None;
    }
    oc_codecs::find_by_fourcc(subtype.data1)
}

/// An uncompressed video type: `NV12` for 8-bit and `P010` for 10-bit, both
/// described by a `VIDEOINFOHEADER2` because that is what renderers expect.
pub unsafe fn video_type(
    subtype: GUID,
    width: u32,
    height: u32,
    ten_bit: bool,
    frame_ns: i64,
) -> AM_MEDIA_TYPE {
    let size = size_of::<VIDEOINFOHEADER2>();
    let format = CoTaskMemAlloc(size) as *mut u8;
    std::ptr::write_bytes(format, 0, size);
    let header = &mut *(format as *mut VIDEOINFOHEADER2);
    header.rcSource = RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    };
    header.rcTarget = header.rcSource;
    header.AvgTimePerFrame = frame_ns;
    header.dwPictAspectRatioX = width;
    header.dwPictAspectRatioY = height;
    header.bmiHeader = BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: width as i32,
        biHeight: height as i32,
        biPlanes: 1,
        biBitCount: if ten_bit { 16 } else { 12 },
        biCompression: if ten_bit {
            u32::from_le_bytes(*b"P010")
        } else {
            u32::from_le_bytes(*b"NV12")
        },
        biSizeImage: frame_size(width as usize, height as usize, ten_bit) as u32,
        ..Default::default()
    };
    AM_MEDIA_TYPE {
        majortype: MEDIATYPE_Video,
        subtype,
        bFixedSizeSamples: BOOL(1),
        bTemporalCompression: BOOL(0),
        lSampleSize: frame_size(width as usize, height as usize, ten_bit) as u32,
        formattype: FORMAT_VideoInfo2,
        pUnk: std::mem::ManuallyDrop::new(None),
        cbFormat: size as u32,
        pbFormat: format,
    }
}

/// Release the format block and the interface a media type owns.
pub unsafe fn free_media_type(mt: &mut AM_MEDIA_TYPE) {
    if !mt.pbFormat.is_null() {
        CoTaskMemFree(Some(mt.pbFormat as *const _));
    }
    mt.pbFormat = std::ptr::null_mut();
    std::mem::ManuallyDrop::drop(&mut mt.pUnk);
}

/// A deep copy for `IEnumMediaTypes::Next`, whose callers free the result.
pub unsafe fn copy_media_type(src: *const AM_MEDIA_TYPE) -> *mut AM_MEDIA_TYPE {
    let copy = CoTaskMemAlloc(size_of::<AM_MEDIA_TYPE>()) as *mut AM_MEDIA_TYPE;
    if copy.is_null() {
        return std::ptr::null_mut();
    }
    std::ptr::copy_nonoverlapping(src, copy, 1);
    let mt = &mut *copy;
    mt.pUnk = std::mem::ManuallyDrop::new((*(*src).pUnk).clone());
    if !(*src).pbFormat.is_null() {
        let format = CoTaskMemAlloc((*src).cbFormat as usize) as *mut u8;
        if format.is_null() {
            CoTaskMemFree(Some(copy as *const _));
            return std::ptr::null_mut();
        }
        std::ptr::copy_nonoverlapping((*src).pbFormat, format, (*src).cbFormat as usize);
        mt.pbFormat = format;
    }
    copy
}

/// What the input media type tells us before the first sample arrives.
pub struct InputFormat {
    pub width: u32,
    pub height: u32,
    /// The compressed subtype, which names the codec.
    pub subtype: GUID,
    /// Extradata as the format block carries it: a configuration record or
    /// Annex B. Interpreting it is the codec's job.
    pub extradata: Option<Vec<u8>>,
}

/// Extract the picture size, subtype and parameter sets from an input media
/// type.
pub unsafe fn parse_input(mt: *const AM_MEDIA_TYPE) -> Option<InputFormat> {
    let mt = &*mt;
    if mt.majortype != MEDIATYPE_Video || codec_for_subtype(&mt.subtype).is_none() {
        return None;
    }
    if mt.pbFormat.is_null() {
        return Some(InputFormat {
            width: 0,
            height: 0,
            subtype: mt.subtype,
            extradata: None,
        });
    }
    let mut width = 0;
    let mut height = 0;
    let mut extradata = None;
    if mt.formattype == FORMAT_MPEG2Video && mt.cbFormat as usize >= size_of::<MPEG2VIDEOINFO>() {
        let info = &*(mt.pbFormat as *const MPEG2VIDEOINFO);
        width = info.hdr.bmiHeader.biWidth.max(0) as u32;
        height = info.hdr.bmiHeader.biHeight.max(0) as u32;
        let length = info.cbSequenceHeader as usize;
        // `offset_of!` takes Rust 1.77.
        let header = std::ptr::addr_of!(info.dwSequenceHeader);
        let offset = header as usize - mt.pbFormat as usize;
        if length > 0 && offset + length <= mt.cbFormat as usize {
            let bytes = std::slice::from_raw_parts(mt.pbFormat.add(offset), length);
            extradata = Some(bytes.to_vec());
        }
    } else if mt.formattype == FORMAT_VideoInfo2 && mt.cbFormat as usize >= size_of::<VIDEOINFOHEADER2>() {
        let info = &*(mt.pbFormat as *const VIDEOINFOHEADER2);
        width = info.bmiHeader.biWidth.max(0) as u32;
        height = info.bmiHeader.biHeight.max(0) as u32;
        let offset = size_of::<VIDEOINFOHEADER2>();
        let length = mt.cbFormat as usize - offset;
        if length > 0 {
            let bytes = std::slice::from_raw_parts(mt.pbFormat.add(offset), length);
            extradata = Some(bytes.to_vec());
        }
    }
    Some(InputFormat {
        width,
        height,
        subtype: mt.subtype,
        extradata,
    })
}

/// The `NV12`/`P010` subtype a renderer will be offered for this bit depth.
pub fn uncompressed_subtype(ten_bit: bool) -> GUID {
    if ten_bit {
        MEDIASUBTYPE_P010
    } else {
        MEDIASUBTYPE_NV12
    }
}
