//! HEVC decoder configuration record (hvcC) and visual sample entries.

use crate::bytes::{child_boxes, fourcc, Buf, Result};

#[derive(Debug, Clone, Default)]
pub struct HvcC {
    pub configuration_version: u8,
    pub general_profile_space: u8,
    pub general_tier_flag: u8,
    pub general_profile_idc: u8,
    pub general_profile_compatibility_flags: u32,
    pub general_constraint_indicator_flags: u64,
    pub general_level_idc: u8,
    pub min_spatial_segmentation_idc: u16,
    pub parallelism_type: u8,
    pub chroma_format: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub avg_frame_rate: u16,
    pub constant_frame_rate: u8,
    pub num_temporal_layers: u8,
    pub temporal_id_nested: u8,
    pub length_size_minus_one: u8,
    pub arrays: Vec<(u8, bool, Vec<Vec<u8>>)>,
}

impl HvcC {
    pub fn parse(data: &[u8]) -> Result<HvcC> {
        let mut b = Buf::new(data);
        let mut h = HvcC::default();
        h.configuration_version = b.u8()?;
        let byte = b.u8()?;
        h.general_profile_space = byte >> 6;
        h.general_tier_flag = (byte >> 5) & 1;
        h.general_profile_idc = byte & 0x1f;
        h.general_profile_compatibility_flags = b.u32()?;
        let constraint_hi = b.u32()? as u64;
        let constraint_lo = b.u16()? as u64;
        h.general_constraint_indicator_flags = (constraint_hi << 16) | constraint_lo;
        h.general_level_idc = b.u8()?;
        h.min_spatial_segmentation_idc = b.u16()? & 0x0fff;
        h.parallelism_type = b.u8()? & 0x03;
        h.chroma_format = b.u8()? & 0x03;
        h.bit_depth_luma_minus8 = b.u8()? & 0x07;
        h.bit_depth_chroma_minus8 = b.u8()? & 0x07;
        h.avg_frame_rate = b.u16()?;
        let packed = b.u8()?;
        h.constant_frame_rate = packed >> 6;
        h.num_temporal_layers = (packed >> 3) & 0x07;
        h.temporal_id_nested = (packed >> 2) & 1;
        h.length_size_minus_one = packed & 0x03;
        let num_arrays = b.u8()?;
        for _ in 0..num_arrays {
            let first = b.u8()?;
            let complete = (first & 0x80) != 0;
            let nal_type = first & 0x3f;
            let count = b.u16()?;
            let mut nals = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let len = b.u16()? as usize;
                nals.push(b.take(len)?.to_vec());
            }
            h.arrays.push((nal_type, complete, nals));
        }
        Ok(h)
    }

    /// Serialise back to an ISO/IEC 14496-15 configuration record, which is
    /// what players put in `MPEG2VIDEOINFO` extradata for `HEVC` subtypes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(self.configuration_version);
        out.push(
            (self.general_profile_space << 6)
                | (self.general_tier_flag << 5)
                | self.general_profile_idc,
        );
        out.extend_from_slice(&self.general_profile_compatibility_flags.to_be_bytes());
        out.extend_from_slice(&self.general_constraint_indicator_flags.to_be_bytes()[2..]);
        out.push(self.general_level_idc);
        out.extend_from_slice(&(0xf000 | self.min_spatial_segmentation_idc).to_be_bytes());
        out.push(0xfc | self.parallelism_type);
        out.push(0xfc | self.chroma_format);
        out.push(0xf8 | self.bit_depth_luma_minus8);
        out.push(0xf8 | self.bit_depth_chroma_minus8);
        out.extend_from_slice(&self.avg_frame_rate.to_be_bytes());
        out.push(
            (self.constant_frame_rate << 6)
                | (self.num_temporal_layers << 3)
                | (self.temporal_id_nested << 2)
                | self.length_size_minus_one,
        );
        out.push(self.arrays.len() as u8);
        for (nal_type, complete, nals) in &self.arrays {
            out.push((if *complete { 0x80 } else { 0 }) | (nal_type & 0x3f));
            out.extend_from_slice(&(nals.len() as u16).to_be_bytes());
            for nal in nals {
                out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
                out.extend_from_slice(nal);
            }
        }
        out
    }

    pub fn nal_units(&self, nal_type: u8) -> Vec<&[u8]> {
        let mut out = Vec::new();
        for (t, _, units) in &self.arrays {
            if *t == nal_type {
                for u in units {
                    out.push(u.as_slice());
                }
            }
        }
        out
    }

    pub fn profile_space_letter(&self) -> &'static str {
        match self.general_profile_space {
            1 => "A",
            2 => "B",
            3 => "C",
            _ => "",
        }
    }

    pub fn tier_letter(&self) -> &'static str {
        if self.general_tier_flag == 1 {
            "H"
        } else {
            "L"
        }
    }

    /// RFC 6381 codec string, for example hev1.2.4.L153.B0.
    pub fn codec_string(&self, entry_fourcc: &str) -> String {
        let mut out = format!(
            "{}.{}{}.{:X}.{}{}",
            entry_fourcc,
            self.profile_space_letter(),
            self.general_profile_idc,
            self.general_profile_compatibility_flags,
            self.tier_letter(),
            self.general_level_idc
        );
        let bits = self.general_constraint_indicator_flags;
        let bytes = [
            ((bits >> 40) & 0xff) as u8,
            ((bits >> 32) & 0xff) as u8,
            ((bits >> 24) & 0xff) as u8,
            ((bits >> 16) & 0xff) as u8,
            ((bits >> 8) & 0xff) as u8,
            (bits & 0xff) as u8,
        ];
        let mut last: Option<usize> = None;
        for (i, b) in bytes.iter().enumerate() {
            if *b != 0 {
                last = Some(i);
            }
        }
        match last {
            Some(idx) => {
                for b in bytes.iter().take(idx + 1) {
                    out.push('.');
                    out.push_str(&format!("{:02X}", b));
                }
            }
            None => out.push_str(".B0"),
        }
        out
    }

    pub fn length_size(&self) -> usize {
        self.length_size_minus_one as usize + 1
    }
}

#[derive(Debug, Clone, Default)]
pub struct SampleEntry {
    pub fourcc: [u8; 4],
    pub width: u16,
    pub height: u16,
    pub hvc_c: Option<HvcC>,
    pub avc_c: Option<Vec<u8>>,
    pub colr: Option<String>,
    pub pasp: Option<(u32, u32)>,
    pub btrt: Option<(u32, u32, u32)>,
    pub compressor: String,
}

impl SampleEntry {
    pub fn parse(data: &[u8]) -> Result<SampleEntry> {
        let mut b = Buf::new(data);
        let mut entry = SampleEntry {
            fourcc: b.fourcc()?,
            ..Default::default()
        };
        b.skip(6)?;
        b.skip(2)?;
        b.skip(16)?;
        entry.width = b.u16()?;
        entry.height = b.u16()?;
        b.skip(4)?;
        b.skip(4)?;
        b.skip(4)?;
        b.skip(2)?;
        entry.compressor = b.cstring(32)?;
        b.skip(2)?;
        b.skip(2)?;
        let rest = b.rest();
        for (typ, payload) in child_boxes(rest) {
            match &typ {
                b"hvcC" => entry.hvc_c = HvcC::parse(payload).ok(),
                b"avcC" => entry.avc_c = Some(payload.to_vec()),
                b"colr" => {
                    if payload.len() >= 4 {
                        let kind = fourcc(&[payload[0], payload[1], payload[2], payload[3]]);
                        let mut desc = kind;
                        if payload.len() >= 10 {
                            desc = format!(
                                "{} primaries={} transfer={} matrix={}",
                                desc, payload[4], payload[5], payload[6]
                            );
                            if payload.len() >= 11 {
                                desc.push_str(&format!(" full_range={}", payload[8]));
                            }
                        }
                        entry.colr = Some(desc);
                    }
                }
                b"pasp" => {
                    if payload.len() >= 8 {
                        let mut pb = Buf::new(payload);
                        let hs = pb.u32()?;
                        let vs = pb.u32()?;
                        entry.pasp = Some((hs, vs));
                    }
                }
                b"btrt" => {
                    if payload.len() >= 12 {
                        let mut pb = Buf::new(payload);
                        let br = pb.u32()?;
                        let mx = pb.u32()?;
                        let av = pb.u32()?;
                        entry.btrt = Some((br, mx, av));
                    }
                }
                _ => {}
            }
        }
        Ok(entry)
    }

    pub fn codec_name(&self) -> String {
        fourcc(&self.fourcc)
    }
}
