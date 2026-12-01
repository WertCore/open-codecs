//! NAL unit framing for HEVC.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    pub forbidden_zero_bit: bool,
    pub nal_unit_type: u8,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

impl NalHeader {
    pub fn parse(bytes: &[u8]) -> Option<NalHeader> {
        if bytes.len() < 2 {
            return None;
        }
        Some(NalHeader {
            forbidden_zero_bit: (bytes[0] & 0x80) != 0,
            nal_unit_type: (bytes[0] >> 1) & 0x3f,
            nuh_layer_id: ((bytes[0] & 1) << 5) | (bytes[1] >> 3),
            nuh_temporal_id_plus1: bytes[1] & 0x07,
        })
    }

    pub fn temporal_id(&self) -> u8 {
        self.nuh_temporal_id_plus1.saturating_sub(1)
    }
}

pub fn is_vcl(nal_type: u8) -> bool {
    nal_type <= 31
}

pub fn is_irap(nal_type: u8) -> bool {
    (16..=23).contains(&nal_type)
}

pub fn is_idr(nal_type: u8) -> bool {
    nal_type == 19 || nal_type == 20
}

pub fn is_cra(nal_type: u8) -> bool {
    nal_type == 21
}

pub fn is_bla(nal_type: u8) -> bool {
    (16..=18).contains(&nal_type)
}

pub fn is_rasl(nal_type: u8) -> bool {
    nal_type == 8 || nal_type == 9
}

pub fn is_radl(nal_type: u8) -> bool {
    nal_type == 6 || nal_type == 7
}

pub fn nal_type_name(nal_type: u8) -> &'static str {
    match nal_type {
        0 => "TRAIL_N",
        1 => "TRAIL_R",
        2 => "TSA_N",
        3 => "TSA_R",
        4 => "STSA_N",
        5 => "STSA_R",
        6 => "RADL_N",
        7 => "RADL_R",
        8 => "RASL_N",
        9 => "RASL_R",
        16 => "BLA_W_LP",
        17 => "BLA_W_RADL",
        18 => "BLA_N_LP",
        19 => "IDR_W_RADL",
        20 => "IDR_N_LP",
        21 => "CRA_NUT",
        32 => "VPS",
        33 => "SPS",
        34 => "PPS",
        35 => "AUD",
        36 => "EOS",
        37 => "EOB",
        38 => "FD",
        39 => "PREFIX_SEI",
        40 => "SUFFIX_SEI",
        _ => "RESERVED",
    }
}

/// Splits an Annex-B byte stream into NAL units (start codes stripped).
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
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
        let end = if idx + 1 < starts.len() {
            let mut end = starts[idx + 1] - 3;
            while end > start && data[end - 1] == 0 {
                end -= 1;
            }
            end
        } else {
            let mut end = data.len();
            while end > start && data[end - 1] == 0 {
                end -= 1;
            }
            end
        };
        if end > start {
            out.push(&data[start..end]);
        }
    }
    out
}

/// Splits a length-prefixed sample into NAL units.
pub fn split_length_prefixed(data: &[u8], length_size: usize) -> Vec<&[u8]> {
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
