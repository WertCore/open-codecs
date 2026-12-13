//! VVC NAL unit headers and framing (H.266 7.3.1).
//!
//! The VVC NAL header is two bytes:
//! `forbidden_zero_bit u(1)`, `nuh_reserved_zero_bit u(1)`,
//! `nuh_layer_id u(6)`, `nuh_unit_type u(5)`,
//! `nuh_temporal_id_plus1 u(3)`.
//!
//! NAL unit types in use (Table 7-1): 0 TRAIL_NUT, 1 STSA_NUT,
//! 2 RADL_NUT, 3 RASL_NUT, 7 IDR_W_RADL, 8 IDR_N_LP, 9 CRA_NUT,
//! 10 GDR_NUT, 14 VPS_NUT, 15 SPS_NUT, 16 PPS_NUT, 17 APS_PREFIX,
//! 18 APS_SUFFIX, 19 PH_NUT, 20 AUD_NUT, 21 EOS_NUT, 22 EOB_NUT,
//! 23 PREFIX_SEI_NUT, 24 SUFFIX_SEI_NUT, 25 FD_NUT, 26 OPI_NUT.
//! Types 4-6, 11-13 and 27-31 are reserved.

use crate::error::{Error, Result};

pub const NAL_TRAIL: u8 = 0;
pub const NAL_STSA: u8 = 1;
pub const NAL_RADL: u8 = 2;
pub const NAL_RASL: u8 = 3;
pub const NAL_IDR_W_RADL: u8 = 7;
pub const NAL_IDR_N_LP: u8 = 8;
pub const NAL_CRA: u8 = 9;
pub const NAL_GDR: u8 = 10;
pub const NAL_VPS: u8 = 14;
pub const NAL_SPS: u8 = 15;
pub const NAL_PPS: u8 = 16;
pub const NAL_APS_PREFIX: u8 = 17;
pub const NAL_APS_SUFFIX: u8 = 18;
pub const NAL_PH: u8 = 19;
pub const NAL_AUD: u8 = 20;
pub const NAL_EOS: u8 = 21;
pub const NAL_EOB: u8 = 22;
pub const NAL_PREFIX_SEI: u8 = 23;
pub const NAL_SUFFIX_SEI: u8 = 24;
pub const NAL_FD: u8 = 25;
pub const NAL_OPI: u8 = 12;
pub const NAL_DCI: u8 = 13;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub forbidden_zero_bit: bool,
    pub nuh_reserved_zero_bit: bool,
    pub nuh_layer_id: u8,
    pub nuh_unit_type: u8,
    pub nuh_temporal_id_plus1: u8,
}

impl NalHeader {
    pub fn parse(nal: &[u8]) -> Result<NalHeader> {
        if nal.len() < 2 {
            return Err(Error::InvalidNalHeader("NAL unit shorter than header"));
        }
        let b0 = nal[0];
        let b1 = nal[1];
        if b0 & 0x80 != 0 {
            return Err(Error::InvalidNalHeader("forbidden_zero_bit set"));
        }
        if b0 & 0x40 != 0 {
            return Err(Error::InvalidNalHeader("nuh_reserved_zero_bit set"));
        }
        if b1 & 0x07 == 0 {
            return Err(Error::InvalidNalHeader(
                "nuh_temporal_id_plus1 is zero",
            ));
        }
        Ok(NalHeader {
            forbidden_zero_bit: false,
            nuh_reserved_zero_bit: (b0 >> 6) & 1 != 0,
            nuh_layer_id: b0 & 0x3f,
            nuh_unit_type: (b1 >> 3) & 0x1f,
            nuh_temporal_id_plus1: b1 & 0x07,
        })
    }

    pub fn temporal_id(&self) -> u8 {
        self.nuh_temporal_id_plus1.saturating_sub(1)
    }

    pub fn is_vcl(&self) -> bool {
        is_vcl(self.nuh_unit_type)
    }

    pub fn is_irap(&self) -> bool {
        is_irap(self.nuh_unit_type)
    }
}

/// True only for the defined VCL NAL unit types. Reserved types
/// 4-6 and 11-13 are *not* VCL units in the spec naming scheme
/// and are rejected by the decoder as invalid types.
pub fn is_vcl(nal_unit_type: u8) -> bool {
    matches!(nal_unit_type, 0 | 1 | 2 | 3 | 7 | 8 | 9 | 10)
}

pub fn is_irap(nal_unit_type: u8) -> bool {
    matches!(nal_unit_type, 7 | 8 | 9)
}

pub fn is_idr(nal_unit_type: u8) -> bool {
    matches!(nal_unit_type, 7 | 8)
}

pub fn nal_type_name(nal_unit_type: u8) -> &'static str {
    match nal_unit_type {
        0 => "TRAIL_NUT",
        1 => "STSA_NUT",
        2 => "RADL_NUT",
        3 => "RASL_NUT",
        7 => "IDR_W_RADL",
        8 => "IDR_N_LP",
        9 => "CRA_NUT",
        10 => "GDR_NUT",
        14 => "VPS_NUT",
        15 => "SPS_NUT",
        16 => "PPS_NUT",
        17 => "APS_PREFIX",
        18 => "APS_SUFFIX",
        19 => "PH_NUT",
        20 => "AUD_NUT",
        21 => "EOS_NUT",
        22 => "EOB_NUT",
        23 => "PREFIX_SEI_NUT",
        24 => "SUFFIX_SEI_NUT",
        25 => "FD_NUT",
        12 => "OPI_NUT",
        13 => "DCI_NUT",
        26 => "RSV_NVCL_26",
        27 => "RSV_NVCL_27",
        _ => "RESERVED",
    }
}

pub fn starts_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// Splits an Annex-B byte stream into NAL units (start codes stripped,
/// trailing zero bytes that belong to the next start code removed).
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &start) in starts.iter().enumerate() {
        let mut end = if idx + 1 < starts.len() {
            starts[idx + 1] - 3
        } else {
            data.len()
        };
        while end > start && data[end - 1] == 0 && idx + 1 < starts.len() {
            end -= 1;
        }
        if end > start {
            out.push(&data[start..end]);
        }
    }
    out
}

/// Splits a length-prefixed sample into NAL units.
pub fn split_length_prefixed(data: &[u8], length_size: usize) -> Vec<&[u8]> {
    if length_size == 0 || length_size > 4 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + length_size <= data.len() {
        let mut len = 0usize;
        for k in 0..length_size {
            len = (len << 8) | data[pos + k] as usize;
        }
        pos += length_size;
        if len == 0 || pos + len > data.len() {
            break;
        }
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_header_fields() {
        // 00 79: layer 0, unit type 15 (SPS), temporal_id_plus1 1.
        let h = NalHeader::parse(&[0x00, 0x79, 0x8d]).unwrap();
        assert_eq!(h.nuh_layer_id, 0);
        assert_eq!(h.nuh_unit_type, NAL_SPS);
        assert_eq!(h.temporal_id(), 0);
        assert!(!h.is_vcl());

        // 00 01: unit type 0 (TRAIL), temporal_id_plus1 1.
        let h = NalHeader::parse(&[0x00, 0x01]).unwrap();
        assert_eq!(h.nuh_unit_type, NAL_TRAIL);
        assert!(h.is_vcl());

        // 00 42: unit type 8 (IDR_N_LP) >> 3 = 8, temporal_id_plus1 2.
        let h = NalHeader::parse(&[0x00, 0x42]).unwrap();
        assert_eq!(h.nuh_unit_type, NAL_IDR_N_LP);
        assert_eq!(h.temporal_id(), 1);
        assert!(h.is_irap());
    }

    #[test]
    fn rejects_bad_headers() {
        assert!(NalHeader::parse(&[0x00]).is_err());
        assert!(NalHeader::parse(&[0x80, 0x79]).is_err());
        // nuh_reserved_zero_bit set (byte0 bit 6).
        assert!(NalHeader::parse(&[0x40, 0x79]).is_err());
        assert!(NalHeader::parse(&[0x00, 0x78]).is_err());
    }

    #[test]
    fn splits_annex_b() {
        let mut data = vec![0, 0, 0, 1, 0x00, 0x79, 1, 2];
        data.extend_from_slice(&[0, 0, 1, 0x00, 0x81, 3]);
        let units = split_annex_b(&data);
        assert_eq!(units, vec![&[0x00, 0x79, 1, 2][..], &[0x00, 0x81, 3][..]]);
        assert!(starts_annex_b(&data));
    }

    #[test]
    fn splits_length_prefixed() {
        let sample = [0u8, 0, 0, 3, 0x00, 0x79, 0xaa, 0, 0, 0, 2, 0x00, 0x81];
        let units = split_length_prefixed(&sample, 4);
        assert_eq!(units.len(), 2);
        assert_eq!(units[0], &[0x00, 0x79, 0xaa]);
    }
}
