//! Media type construction and the parameter sets carried by the input type.

use std::mem::{offset_of, size_of};

use windows::core::GUID;
use windows::Win32::Foundation::{BOOL, RECT};
use windows::Win32::Graphics::Gdi::BITMAPINFOHEADER;
use windows::Win32::Media::DirectShow::FORMAT_MPEG2Video;
use windows::Win32::Media::MediaFoundation::{
    AM_MEDIA_TYPE, FORMAT_VideoInfo2, MEDIASUBTYPE_NV12, MEDIASUBTYPE_P010, MEDIATYPE_Video,
    MPEG2VIDEOINFO, VIDEOINFOHEADER2,
};
use windows::Win32::System::Com::{CoTaskMemAlloc, CoTaskMemFree};

use crate::conv::frame_size;

/// Our filter class id. It never changes: registration and instantiation both
/// use it.
pub const CLSID_DECODER: GUID = GUID::from_u128(0x7a1c5d0e_9b2f_4a63_b1e8_4f0d3c6a9b21);

/// `MEDIASUBTYPE_HEVC`: the FOURCC 'HEVC' as a DirectShow subtype. The HEVC
/// extensions use the same value, which is what makes a splitter hand the
/// stream to whichever decoder is installed.
pub const MEDIASUBTYPE_HEVC: GUID = GUID::from_u128(0x43564548_0000_0010_8000_00aa00389b71);
/// 'H265', used by some encoders and splitters.
pub const MEDIASUBTYPE_H265: GUID = GUID::from_u128(0x35363248_0000_0010_8000_00aa00389b71);
/// 'HVC1': samples carry parameter sets out of band.
pub const MEDIASUBTYPE_HVC1: GUID = GUID::from_u128(0x31435648_0000_0010_8000_00aa00389b71);
/// 'HEV1': parameter sets may be in band.
pub const MEDIASUBTYPE_HEV1: GUID = GUID::from_u128(0x31564548_0000_0010_8000_00aa00389b71);

pub fn is_hevc_subtype(subtype: &GUID) -> bool {
    *subtype == MEDIASUBTYPE_HEVC
        || *subtype == MEDIASUBTYPE_H265
        || *subtype == MEDIASUBTYPE_HVC1
        || *subtype == MEDIASUBTYPE_HEV1
}

fn fourcc(text: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*text)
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
        biCompression: if ten_bit { fourcc(b"P010") } else { fourcc(b"NV12") },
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
    /// Parameter sets as Annex B, ready for the decoder.
    pub extradata: Option<Vec<u8>>,
    /// Luma bit depth from the SPS, when the parameter sets are available.
    pub bit_depth: Option<u32>,
}

fn extradata_from(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() >= 4 && bytes[..4] == [0, 0, 0, 1] {
        return Some(bytes.to_vec());
    }
    if bytes.len() >= 3 && bytes[..3] == [0, 0, 1] {
        return Some(bytes.to_vec());
    }
    // An hvcC box (ISO/IEC 14496-15) rather than Annex B.
    if bytes.first() == Some(&1) {
        if let Ok(hvcc) = oc_mp4::hvcc::HvcC::parse(bytes) {
            let mut annex_b = Vec::new();
            for nal_type in [32u8, 33, 34] {
                for nal in hvcc.nal_units(nal_type) {
                    annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    annex_b.extend_from_slice(nal);
                }
            }
            if !annex_b.is_empty() {
                return Some(annex_b);
            }
        }
    }
    None
}

/// Extract the picture size and parameter sets from an input media type.
pub unsafe fn parse_input(mt: *const AM_MEDIA_TYPE) -> Option<InputFormat> {
    let mt = &*mt;
    if mt.majortype != MEDIATYPE_Video || !is_hevc_subtype(&mt.subtype) {
        return None;
    }
    let mut width = 0;
    let mut height = 0;
    let mut extradata = None;
    if mt.pbFormat.is_null() {
        return Some(InputFormat {
            width,
            height,
            extradata,
            bit_depth: None,
        });
    }
    if mt.formattype == FORMAT_MPEG2Video && mt.cbFormat as usize >= size_of::<MPEG2VIDEOINFO>() {
        let info = &*(mt.pbFormat as *const MPEG2VIDEOINFO);
        width = info.hdr.bmiHeader.biWidth.max(0) as u32;
        height = info.hdr.bmiHeader.biHeight.max(0) as u32;
        let length = info.cbSequenceHeader as usize;
        let offset = offset_of!(MPEG2VIDEOINFO, dwSequenceHeader);
        if length > 0 && offset + length <= mt.cbFormat as usize {
            let bytes = std::slice::from_raw_parts(mt.pbFormat.add(offset), length);
            extradata = extradata_from(bytes);
        }
    } else if mt.formattype == FORMAT_VideoInfo2 && mt.cbFormat as usize >= size_of::<VIDEOINFOHEADER2>() {
        let info = &*(mt.pbFormat as *const VIDEOINFOHEADER2);
        width = info.bmiHeader.biWidth.max(0) as u32;
        height = info.bmiHeader.biHeight.max(0) as u32;
        let offset = size_of::<VIDEOINFOHEADER2>();
        if mt.cbFormat as usize > offset {
            let bytes = std::slice::from_raw_parts(mt.pbFormat.add(offset), mt.cbFormat as usize - offset);
            extradata = extradata_from(bytes);
        }
    }
    let bit_depth = bit_depth_of(&extradata);
    Some(InputFormat {
        width,
        height,
        extradata,
        bit_depth,
    })
}

fn bit_depth_of(extradata: &Option<Vec<u8>>) -> Option<u32> {
    let data = extradata.as_ref()?;
    for nal in oc_hevc::nal::split_annex_b(data) {
        if let Some(header) = oc_hevc::nal::NalHeader::parse(nal) {
            if header.nal_unit_type == 33 {
                if let Ok(sps) = oc_hevc::param::Sps::parse_nal(nal) {
                    return Some(sps.bit_depth_luma);
                }
            }
        }
    }
    None
}

/// The `NV12`/`P010` subtype a renderer will be offered for this bit depth.
pub fn uncompressed_subtype(ten_bit: bool) -> GUID {
    if ten_bit {
        MEDIASUBTYPE_P010
    } else {
        MEDIASUBTYPE_NV12
    }
}