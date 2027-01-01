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
    /// Raw `av1C` configuration record payload of an `av01` entry.
    pub av1_c: Option<Vec<u8>>,
    /// The magic cookie of an `alac` entry, without the version of its box.
    pub alac_cookie: Option<Vec<u8>>,
    /// The content of the `dOps` box of an `Opus` entry.
    pub opus_config: Option<Vec<u8>>,
    /// The metadata blocks in the `dfLa` box of a `fLaC` entry, without the version
    /// of the box.
    pub flac_blocks: Option<Vec<u8>>,
    /// Raw `vpcC` configuration record payload of a `vp09` entry.
    pub vp9_c: Option<Vec<u8>>,
    pub colr: Option<Colr>,
    pub pasp: Option<(u32, u32)>,
    /// The two bytes of a `fiel` box of a QuickTime file: how many fields a
    /// picture has, and a number for their order.
    pub fields: Option<(u8, u8)>,
    pub btrt: Option<(u32, u32, u32)>,
    pub compressor: String,
    /// Audio sample rate, as a 16.16 fixed point value from an `mp4a` entry.
    pub sample_rate: Option<u32>,
    /// Number of channels from an `mp4a` entry.
    pub channels: Option<u16>,
    /// Bytes per audio frame from an `mp4a` entry (or the `esds` decoder config).
    pub frame_size: Option<u16>,
    /// Bits per audio sample from an `mp4a` entry.
    pub bits_per_sample: Option<u16>,
    /// The `esds` decoder-specific info, when the entry carries one.
    pub esds: Option<Vec<u8>>,
    /// Version of an audio entry; QuickTime files have others than 0.
    pub version: u16,
    /// The whole box as it is in the file, to copy it.
    pub raw: Vec<u8>,
}

/// A `colr` box that names colours by their numbers in ITU-T H.273, and not
/// with an ICC profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Colr {
    /// `nclx`, or `nclc` in QuickTime files.
    pub kind: [u8; 4],
    pub primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    /// Only `nclx` has this.
    pub full_range: bool,
}

impl Colr {
    fn parse(payload: &[u8]) -> Option<Colr> {
        let mut b = Buf::new(payload);
        let kind = b.fourcc().ok()?;
        if !matches!(&kind, b"nclx" | b"nclc") {
            return None;
        }
        Some(Colr {
            kind,
            primaries: b.u16().ok()?,
            transfer: b.u16().ok()?,
            matrix: b.u16().ok()?,
            full_range: &kind == b"nclx" && payload.get(10)? & 0x80 != 0,
        })
    }
}

impl std::fmt::Display for Colr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} primaries={} transfer={} matrix={}",
            fourcc(&self.kind),
            self.primaries,
            self.transfer,
            self.matrix
        )?;
        match &self.kind {
            b"nclx" => write!(f, " full_range={}", self.full_range as u8),
            _ => Ok(()),
        }
    }
}

/// The names of AC-3 and E-AC-3, of AC-3 in the first QuickTime files that had it, and of
/// the format tag of WAVE in QuickTime.
fn is_ac3(fourcc: &[u8; 4]) -> bool {
    matches!(fourcc, b"ac-3" | b"ec-3" | b"sac3" | b"ms\x20\x00")
}

impl SampleEntry {
    /// Parses an entry from its type on, without the size before that.
    pub fn parse(data: &[u8]) -> Result<SampleEntry> {
        SampleEntry::parse_fields(data).map(|entry| entry.with_raw(data))
    }

    /// [`SampleEntry::parse`] for a sound track, whose codec may be unknown.
    pub fn parse_sound(data: &[u8]) -> Result<SampleEntry> {
        SampleEntry::parse_audio(Buf::new(data).fourcc()?, data).map(|entry| entry.with_raw(data))
    }

    fn with_raw(mut self, data: &[u8]) -> SampleEntry {
        self.raw = (data.len() as u32 + 4).to_be_bytes().to_vec();
        self.raw.extend_from_slice(data);
        self
    }

    fn parse_fields(data: &[u8]) -> Result<SampleEntry> {
        let mut b = Buf::new(data);
        let entry_type = b.fourcc()?;
        if matches!(&entry_type, b"dtsc" | b"dtsh" | b"dtsl" | b"dtse") {
            return SampleEntry::parse_audio(entry_type, data);
        }
        if is_ac3(&entry_type) {
            return SampleEntry::parse_audio(entry_type, data);
        }
        if entry_type == *b"mp4a" || entry_type == *b".mp3" || entry_type == *b"mp3 " {
            return SampleEntry::parse_audio(entry_type, data);
        }
        let mut entry = SampleEntry {
            fourcc: entry_type,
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
                b"av1C" => entry.av1_c = Some(payload.to_vec()),
                b"vpcC" => entry.vp9_c = Some(payload.to_vec()),
                // An `mp4v` entry says what it holds in here.
                b"esds" => entry.esds = Some(payload.to_vec()),
                // An ICC profile may come first.
                b"colr" => entry.colr = Colr::parse(payload).or(entry.colr),
                b"fiel" => entry.fields = payload.get(..2).map(|fields| (fields[0], fields[1])),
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

    /// Parse an audio sample entry.  ISO/IEC 14496-12 gives these a 28-byte
    /// fixed part after the 8-byte box header, unlike the 70-byte visual
    /// sample entries above.  `data` starts at the fourcc (the caller has
    /// already stripped the size field):
    ///
    /// ```text
    /// format[4] reserved[6] data_reference_index[2]
    /// version[2] revision[2] vendor[4]
    /// channelcount[2] samplesize[2] compression_id[2] packet_size[2]
    /// samplerate[4]   (16.16 fixed point)
    /// ```
    fn parse_audio(fourcc: [u8; 4], data: &[u8]) -> Result<SampleEntry> {
        let mut b = Buf::new(data);
        b.skip(4)?; // format, already peeked
        b.skip(6)?;
        b.skip(2)?; // data_reference_index
        let version = b.u16()?;
        b.skip(6)?; // revision, vendor
        let channels = b.u16()?;
        let bits_per_sample = b.u16()?;
        b.skip(4)?; // compression id, packet size
        let rate = b.u32()?;
        let mut entry = SampleEntry {
            fourcc,
            channels: Some(channels),
            bits_per_sample: Some(bits_per_sample),
            sample_rate: Some(rate),
            version,
            ..Default::default()
        };
        // QuickTime has more fields in version 1 and 2, and can have the
        // children one level deeper, in `wave`.
        b.skip(match version {
            1 => 16,
            2 => 36,
            _ => 0,
        })?;
        let mut children: Vec<_> = child_boxes(b.rest()).into_iter().collect();
        if let Some(wave) = children.iter().find(|(typ, _)| typ == b"wave").map(|&(_, payload)| payload) {
            children.extend(child_boxes(wave));
        }
        for (typ, payload) in children {
            match &typ {
                b"esds" => {
                    // Keep the raw descriptor chain: callers that need the
                    // AudioSpecificConfig can walk it themselves.
                    entry.esds = Some(payload.to_vec());
                }
                b"dOps" => entry.opus_config = Some(payload.to_vec()),
                b"btrt" => {
                    if payload.len() >= 12 {
                        let mut pb = Buf::new(payload);
                        entry.btrt = Some((pb.u32()?, pb.u32()?, pb.u32()?));
                    }
                }
                _ => {}
            }
        }
        if fourcc == *b"alac" {
            entry.alac_cookie = full_box(data, "alac");
        }
        if fourcc == *b"fLaC" {
            entry.flac_blocks = full_box(data, "dfLa");
        }
        Ok(entry)
    }

    pub fn codec_name(&self) -> String {
        fourcc(&self.fourcc)
    }

    /// Whether the field that is stored first has the second line of the
    /// picture, and not the first one.
    pub fn is_bottom_field_first(&self) -> bool {
        matches!(self.fields, Some((2, 6 | 14)))
    }

    /// True when this entry describes MPEG audio.
    pub fn is_mpeg_audio(&self) -> bool {
        matches!(&self.fourcc, b"mp4a" | b".mp3" | b"mp3 ")
    }

    /// True when this entry describes AC-3 or E-AC-3 (TS 102 366 annex F), also as
    /// QuickTime names it. The `dac3` and `dec3` boxes repeat what the frames say and
    /// are not needed. `mp4a` can hold both as well, by object type.
    pub fn is_ac3(&self) -> bool {
        let esds = self.esds.as_deref().and_then(|esds| esds.get(4..));
        let config = esds.and_then(|esds| descriptor_payload(esds, 0x04));
        is_ac3(&self.fourcc)
            || (&self.fourcc == b"mp4a" && matches!(config, Some([0xA5 | 0xA6, ..])))
    }

    /// True when this entry describes DTS: core, DTS-HD with a core, lossless
    /// alone, or Express (TS 102 114 annex E). The `ddts` box repeats what the
    /// frames say and is not needed. `mp4a` can hold DTS as well, by the object
    /// types 0xA9 to 0xAC of the MP4 registration authority.
    pub fn is_dts(&self) -> bool {
        match &self.fourcc {
            b"dtsc" | b"dtsh" | b"dtsl" | b"dtse" => true,
            b"mp4a" => {
                let esds = self.esds.as_deref().and_then(|esds| esds.get(4..));
                let config = esds.and_then(|esds| descriptor_payload(esds, 0x04));
                matches!(config, Some([0xA9..=0xAC, ..]))
            }
            _ => false,
        }
    }

    /// Sample rate in Hz, from the 16.16 fixed point entry field.
    pub fn sample_rate_hz(&self) -> Option<u32> {
        self.sample_rate.map(|rate| rate >> 16)
    }

    /// The `AudioSpecificConfig` carried by `esds`, if there is one.
    ///
    /// ISO/IEC 14496-1 puts the codec's configuration at the leaf of a
    /// descriptor chain: `ES_Descriptor` (0x03) contains a
    /// `DecoderConfigDescriptor` (0x04), which contains a
    /// `DecSpecificInfo` (0x05) holding the config bytes verbatim.
    ///
    /// Walking the tag/length chain is the only safe way to find it.  A
    /// scan for the byte 0x05 would be wrong: the config is arbitrary
    /// bit-packed data and contains 0x05 by chance on some streams.
    pub fn audio_specific_config(&self) -> Option<&[u8]> {
        // Skip the FullBox version and flags, then walk from the top.
        descriptor_payload(self.esds.as_deref()?.get(4..)?, 0x05)
    }

    /// The `objectTypeIndication` of the `DecoderConfigDescriptor` in
    /// `esds` (0x40 = MPEG-4 audio/AAC, 0x69/0x6b = MPEG-1/2 audio/MP3).
    pub fn object_type_indication(&self) -> Option<u8> {
        self.mpeg4_config().map(|(object_type, _)| object_type)
    }

    /// The `objectTypeIndication` of the `DecoderConfigDescriptor` in
    /// `esds` (ISO/IEC 14496-1, Table 9) and the `DecSpecificInfo` under
    /// it, which may be empty. The `mp4v` entry name says MPEG-4 Visual
    /// only: what the track holds is this indication, `0x20` for MPEG-4
    /// Visual, `0x6C` for MPEG-JPEG, and so on.
    pub fn mpeg4_config(&self) -> Option<(u8, &[u8])> {
        let descriptors = self.esds.as_deref()?.get(4..)?;
        let config = descriptor_payload(descriptors, 0x04)?;
        let object_type = *config.first()?;
        // objectTypeIndication (1), streamType (1), bufferSizeDB (3),
        // maxBitrate (4), avgBitrate (4) come before the nested descriptors.
        let info = config
            .get(13..)
            .and_then(|nested| descriptor_payload(nested, 0x05))
            .unwrap_or(&[]);
        Some((object_type, info))
    }
}

/// The contents of the box `name` in an Apple Lossless or FLAC entry, without its
/// version. QuickTime writes entries of version 1 and 2, which have more fields
/// before the children, and puts the configuration in a `wave` atom. An ISO file
/// can say version 1 without having the fields, so look for the children in both
/// places.
///
/// The entry's own rate and sample size are not to be relied on: the rate has
/// 16 bits, and encoders write 16 for every sample size.
fn full_box(data: &[u8], name: &str) -> Option<Vec<u8>> {
    let version = data.get(12..14)?;
    let extra = match version {
        [0, 1] => 16,
        [0, 2] => 36,
        _ => 0,
    };
    let config = |children: &[u8]| {
        // Behind the version and flags of a full box.
        let config = super::find_child(children, name).and_then(|payload| payload.get(4..));
        config.map(<[u8]>::to_vec)
    };
    [extra, 0].into_iter().find_map(|skip| {
        let children = data.get(32 + skip..)?;
        config(children).or_else(|| config(super::find_child(children, "wave")?))
    })
}

/// Find the payload of the first descriptor with `want` inside `data`.
///
/// Each descriptor is a one-byte tag, a variable-length quantity giving the
/// payload size (seven bits per byte, high bit set means "more bytes" to a
/// maximum of four), then the payload.
fn descriptor_payload(data: &[u8], want: u8) -> Option<&[u8]> {
    descriptor_within(data, want, 3)
}

/// The descriptor that callers want is at most the third level: an ES, a
/// decoder config, the decoder's own. Nothing valid goes deeper.
fn descriptor_within(data: &[u8], want: u8, levels: u32) -> Option<&[u8]> {
    if levels == 0 {
        return None;
    }
    let mut p = 0usize;
    while p < data.len() {
        let tag = data[p];
        p += 1;
        let mut len = 0usize;
        for _ in 0..4 {
            let byte = *data.get(p)?;
            p += 1;
            len = (len << 7) | (byte & 0x7f) as usize;
            if byte & 0x80 == 0 {
                break;
            }
        }
        let payload = data.get(p..p.checked_add(len)?)?;
        if tag == want {
            return Some(payload);
        }
        // Both container descriptors put their fixed header before the
        // nested descriptors, so skip that many bytes and recurse.
        let skip = match tag {
            // ES_ID (2) + flags (1), then the optional fields the flags
            // announce, then nested descriptors.
            0x03 => {
                let flags = *payload.get(2)?;
                let mut n = 3usize;
                if flags & 0x80 != 0 {
                    n += 2; // dependsOn_ES_ID
                }
                if flags & 0x40 != 0 {
                    // URLlength, then that many URL bytes.
                    let url_len = *payload.get(n)? as usize;
                    n += 1 + url_len;
                }
                if flags & 0x20 != 0 {
                    n += 2; // OCR_ES_Id
                }
                n
            }
            // objectTypeIndication (1), streamType (1), bufferSizeDB (3),
            // maxBitrate (4), avgBitrate (4).
            0x04 => 13,
            _ => continue,
        };
        if let Some(found) = descriptor_within(payload.get(skip..)?, want, levels - 1) {
            return Some(found);
        }
        p += len;
    }
    None
}

#[cfg(test)]
mod audio_tests {
    use super::*;

    /// Build a minimal `mp4a` sample entry: 8-byte box header plus the 28-byte
    /// audio fixed part, followed by an optional `esds` child.
    fn audio_entry(children: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"mp4a");
        out.extend_from_slice(&[0u8; 6]); // reserved
        out.extend_from_slice(&1u16.to_be_bytes()); // data reference index
        out.extend_from_slice(&[0u8; 8]); // version, revision, vendor
        out.extend_from_slice(&2u16.to_be_bytes()); // channels
        out.extend_from_slice(&16u16.to_be_bytes()); // bits per sample
        out.extend_from_slice(&[0u8; 4]); // compression id, packet size
        out.extend_from_slice(&0xac44_0000u32.to_be_bytes()); // 44100 Hz
        out.extend_from_slice(children);
        out
    }

    #[test]
    fn parses_an_mp4a_audio_entry() {
        let entry = SampleEntry::parse(&audio_entry(&[])).unwrap();
        assert!(entry.is_mpeg_audio());
        assert_eq!(entry.sample_rate_hz(), Some(44100));
        assert_eq!(entry.channels, Some(2));
        assert_eq!(entry.bits_per_sample, Some(16));
    }

    #[test]
    fn finds_the_configuration_in_quicktime_entries() {
        let boxed = |kind: &[u8; 4], payload: &[u8]| {
            [&(payload.len() as u32 + 8).to_be_bytes()[..], kind, payload].concat()
        };
        let wave = boxed(b"wave", &[boxed(b"frma", b"mp4a"), boxed(b"esds", &[0, 0, 0, 0, 9]), vec![0, 0, 0, 8, 0, 0, 0, 0]].concat());
        for (version, more) in [(1, 16), (2, 36)] {
            let mut data = audio_entry(&[vec![0; more], wave.clone()].concat());
            data[13] = version;
            let entry = SampleEntry::parse(&data).unwrap();
            assert_eq!((entry.version, entry.esds.as_deref()), (version as u16, Some(&[0, 0, 0, 0, 9][..])));
            assert_eq!(entry.raw[4..], data);
        }
    }

    #[test]
    fn finds_the_decoder_specific_info_in_esds() {
        // esds box: size, type, version/flags, then ES_Descriptor (0x03)
        // containing DecoderConfigDescriptor (0x04) containing DSI (0x05).
        let dsi = [0x12, 0x10];
        // DecoderConfigDescriptor payload: object type, stream type, buffer
        // size, max/avg bitrate, then the DSI tag.
        let mut dec_payload = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        dec_payload.push(0x05);
        dec_payload.push(2);
        dec_payload.extend_from_slice(&dsi);
        let mut dec = vec![0x04, dec_payload.len() as u8];
        dec.extend_from_slice(&dec_payload);
        // ES_Descriptor payload: 3-byte header then the decoder config.
        let mut es_payload = vec![0, 1, 0];
        es_payload.extend_from_slice(&dec);
        let mut descriptors = vec![0x03, es_payload.len() as u8];
        descriptors.extend_from_slice(&es_payload);
        let mut esds = Vec::new();
        esds.extend_from_slice(b"esds");
        esds.extend_from_slice(&[0, 0, 0, 0]);
        esds.extend_from_slice(&descriptors);
        // The caller of SampleEntry::parse supplies children without the
        // enclosing length, so build the box here for child_boxes to find.
        let mut boxed = Vec::new();
        boxed.extend_from_slice(&(esds.len() as u32).to_be_bytes());
        boxed.extend_from_slice(&esds);
        let entry = SampleEntry::parse(&audio_entry(&boxed)).unwrap();
        assert!(entry.esds.is_some());
        assert!(entry.esds.as_ref().unwrap().len() > 4);
    }

    #[test]
    fn descriptors_nest_no_deeper_than_valid_ones() {
        // ES descriptors one in the other, around the info itself.
        let nested = |depth: usize| {
            let mut out = Vec::new();
            for inner in (0..depth).rev() {
                let len = 3 + 8 * inner + 3;
                let size = [21, 14, 7, 0].map(|shift| (len >> shift) as u8 & 0x7f | 0x80);
                out.extend([0x03, size[0], size[1], size[2], size[3] & 0x7f, 0, 0, 0]);
            }
            out.extend([0x05, 1, 0x12]);
            out
        };
        assert_eq!(descriptor_payload(&nested(2), 0x05), Some(&[0x12][..]));
        assert_eq!(descriptor_payload(&nested(3), 0x05), None);
        assert_eq!(descriptor_payload(&nested(1_000_000), 0x05), None);
    }

    /// An Apple Lossless entry of an iTunes file, and those QuickTime writes.
    #[test]
    fn finds_the_alac_cookie_in_every_version_of_the_entry() {
        let atom = |name: &[u8; 4], body: &[u8]| {
            [&(body.len() as u32 + 8).to_be_bytes()[..], name, body].concat()
        };
        let config = [0u8, 0, 16, 0, 0, 24, 40, 10, 14, 2, 0, 255];
        let child = atom(b"alac", &[&[0; 4], &config[..]].concat());
        let wave = atom(b"wave", &[atom(b"frma", b"alac"), child.clone()].concat());
        for (version, extra, children) in [(0u8, 0, &child), (1, 16, &wave), (2, 36, &wave), (1, 0, &child)] {
            let mut entry = audio_entry(&[]);
            entry[..4].copy_from_slice(b"alac");
            entry[13] = version;
            entry.extend(vec![0; extra]);
            entry.extend_from_slice(children);
            let entry = SampleEntry::parse_sound(&entry).unwrap();
            assert_eq!(entry.alac_cookie.as_deref(), Some(&config[..]), "version {version}");
        }
    }

    #[test]
    fn finds_the_configuration_of_an_opus_entry() {
        let mut entry = audio_entry(&[]);
        entry[..4].copy_from_slice(b"Opus");
        entry.extend(b"\0\0\0\x13dOps\0\x02\x01\x38\0\0\xbb\x80\0\0\0");
        let entry = SampleEntry::parse_sound(&entry).unwrap();
        assert_eq!(entry.opus_config.as_deref().map(<[u8]>::len), Some(11));
    }

    #[test]
    fn finds_the_metadata_of_a_flac_entry() {
        for version in [0, 1] {
            let mut entry = audio_entry(&[]);
            entry[..4].copy_from_slice(b"fLaC");
            entry[13] = version;
            entry.extend(b"\0\0\0\x20dfLa\0\0\0\0these are 20 letters");
            let entry = SampleEntry::parse_sound(&entry).unwrap();
            assert_eq!(entry.flac_blocks.as_deref(), Some(&b"these are 20 letters"[..]));
        }
    }

    #[test]
    fn a_visual_entry_says_how_its_fields_are_stored() {
        for (order, bottom) in [(0, false), (1, false), (6, true), (9, false), (14, true)] {
            let mut data = vec![0u8; 4 + 78];
            data[..4].copy_from_slice(b"mjpa");
            data.extend([0, 0, 0, 10, b'f', b'i', b'e', b'l', 2, order]);
            let entry = SampleEntry::parse(&data).unwrap();
            assert_eq!(entry.fields, Some((2, order)));
            assert_eq!(entry.is_bottom_field_first(), bottom, "{order}");
        }
    }

    #[test]
    fn a_visual_entry_is_not_confused_for_audio() {
        let mut data = vec![0u8; 8 + 78];
        data[4..8].copy_from_slice(b"hvc1");
        let mut entry = SampleEntry::parse(&data).unwrap();
        assert!(!entry.is_mpeg_audio());
        entry.fourcc = *b"mp4a";
        assert!(entry.is_mpeg_audio());
    }

    /// Wrap descriptor bytes in an `esds` box inside an `mp4a` entry.
    fn entry_with_esds(descriptors: &[u8]) -> SampleEntry {
        let mut esds = Vec::new();
        esds.extend_from_slice(&(descriptors.len() as u32 + 12).to_be_bytes());
        esds.extend_from_slice(b"esds");
        esds.extend_from_slice(&[0, 0, 0, 0]);
        esds.extend_from_slice(descriptors);
        SampleEntry::parse(&audio_entry(&esds)).unwrap()
    }

    #[test]
    fn the_audio_specific_config_comes_out_of_esds() {
        // The exact layout faac writes, taken from a real file:
        // ES_Descriptor(ES_ID 0, flags 0) -> DecoderConfigDescriptor ->
        // DecSpecificInfo holding `12 10` (AAC-LC, 44100 Hz, stereo).
        let descriptors = [
            0x03, 0x80, 0x80, 0x80, 0x22, 0x00, 0x00, 0x00, 0x04, 0x80, 0x80, 0x80, 0x14, 0x40,
            0x15, 0x00, 0x01, 0xcd, 0x00, 0x02, 0x2a, 0xf8, 0x00, 0x01, 0xca, 0xc8, 0x05, 0x80,
            0x80, 0x80, 0x02, 0x12, 0x10, 0x06, 0x80, 0x80, 0x80, 0x01, 0x02,
        ];
        let entry = entry_with_esds(&descriptors);
        assert_eq!(entry.audio_specific_config(), Some(&[0x12, 0x10][..]));
    }

    #[test]
    fn the_object_type_indication_comes_out_of_esds() {
        // The exact layout FFmpeg writes for Motion JPEG in an `mp4v`
        // entry: ES_Descriptor -> DecoderConfigDescriptor with the MPEG-JPEG
        // indication (0x6c) and no DecSpecificInfo -> SLConfigDescriptor.
        let descriptors = [
            0x03, 0x80, 0x80, 0x80, 0x1b, 0x00, 0x01, 0x00, 0x04, 0x80, 0x80, 0x80, 0x0d, 0x6c, 0x11,
            0x00, 0x00, 0x00, 0x00, 0x1f, 0x97, 0x80, 0x00, 0x1f, 0x97, 0x80, 0x68, 0x80, 0x80, 0x80,
            0x01, 0x02,
        ];
        let entry = entry_with_esds(&descriptors);
        assert_eq!(entry.mpeg4_config(), Some((0x6c, &[][..])));
        // With a DecSpecificInfo, as for AAC: it follows the fixed fields.
        let descriptors = [
            0x03, 0x80, 0x80, 0x80, 0x22, 0x00, 0x00, 0x00, 0x04, 0x80, 0x80, 0x80, 0x14, 0x40, 0x15,
            0x00, 0x01, 0xcd, 0x00, 0x02, 0x2a, 0xf8, 0x00, 0x01, 0xca, 0xc8, 0x05, 0x80, 0x80, 0x80,
            0x02, 0x12, 0x10, 0x06, 0x80, 0x80, 0x80, 0x01, 0x02,
        ];
        let entry = entry_with_esds(&descriptors);
        assert_eq!(entry.mpeg4_config(), Some((0x40, &[0x12, 0x10][..])));
        assert_eq!(SampleEntry::default().mpeg4_config(), None);
    }

    #[test]
    fn a_config_byte_that_looks_like_a_tag_is_not_mistaken_for_one() {
        // The DSI is arbitrary bit-packed data.  If decoding walked the
        // chain by scanning for 0x05 it would stop inside these bytes and
        // hand the AAC decoder garbage; walking lengths keeps it intact.
        let dsi = [0x2b, 0x92, 0x08, 0x05, 0x05, 0x03, 0xff];
        let mut dec_payload = vec![0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        dec_payload.push(0x05);
        dec_payload.push(dsi.len() as u8);
        dec_payload.extend_from_slice(&dsi);
        let mut dec = vec![0x04, dec_payload.len() as u8];
        dec.extend_from_slice(&dec_payload);
        let mut es_payload = vec![0, 1, 0];
        es_payload.extend_from_slice(&dec);
        let mut descriptors = vec![0x03, es_payload.len() as u8];
        descriptors.extend_from_slice(&es_payload);
        let entry = entry_with_esds(&descriptors);
        assert_eq!(entry.audio_specific_config(), Some(&dsi[..]));
    }

    #[test]
    fn ac3_entries_are_audio() {
        for name in [b"ac-3", b"ec-3", b"sac3", b"ms\x20\x00"] {
            let mut data = audio_entry(&[]);
            data[..4].copy_from_slice(name);
            let entry = SampleEntry::parse(&data).unwrap();
            assert!(entry.is_ac3() && !entry.is_dts() && !entry.is_mpeg_audio());
            assert!(entry.channels.is_some() && entry.width == 0);
        }
        for (object, ac3) in [(0x40, false), (0xA5, true), (0xA6, true), (0xA9, false)] {
            let mut es = vec![0x03, 18, 0, 1, 0, 0x04, 13, object];
            es.extend([0; 12]);
            assert_eq!(entry_with_esds(&es).is_ac3(), ac3, "{object:x}");
        }
    }

    #[test]
    fn dts_entries_are_audio() {
        for name in [b"dtsc", b"dtsh", b"dtsl", b"dtse"] {
            let mut data = audio_entry(&[]);
            data[..4].copy_from_slice(name);
            let entry = SampleEntry::parse(&data).unwrap();
            assert!(entry.is_dts() && !entry.is_mpeg_audio());
            assert!(entry.channels.is_some() && entry.width == 0);
        }
        for (object, dts) in [(0x40, false), (0xA9, true), (0xAC, true), (0xAD, false)] {
            let mut es = vec![0x03, 18, 0, 1, 0, 0x04, 13, object];
            es.extend([0; 12]);
            assert_eq!(entry_with_esds(&es).is_dts(), dts, "{object:x}");
        }
        // ES descriptors in one another, a million deep.
        let mut es = Vec::new();
        for inner in (0..1_000_000).rev() {
            let size = [21, 14, 7, 0].map(|shift| ((3 + 8 * inner) >> shift) as u8 & 0x7f);
            es.extend([3, size[0] | 0x80, size[1] | 0x80, size[2] | 0x80, size[3], 0, 0, 0]);
        }
        assert!(!entry_with_esds(&es).is_dts());
    }

    #[test]
    fn an_entry_without_esds_has_no_config() {
        let entry = SampleEntry::parse(&audio_entry(&[])).unwrap();
        assert_eq!(entry.audio_specific_config(), None);
    }
}

