//! HEIF image sequences (`msf1` brand, ISO/IEC 23008-12).
//!
//! Parses the `moov` box of an `msf1` file into tracks, their visual sample
//! entries (`hvc1`/`hev1`, `av01`, `uncv`) and sample tables.  Pixel decoding
//! lives in the parent module so the sequence path shares the still-image
//! decoders, colour handling and ICC conversion.

use crate::{
    boxes, parse_cmpd, parse_colr_property, parse_hvcc_property, parse_unc_config, read_u16,
    read_u32, read_u64, fourcc, Color, Error, HvcC, Result, UncConfig,
};

#[derive(Clone, Debug)]
pub(crate) enum EntryKind {
    Hevc { hvcc: HvcC },
    Av1 { av1c: Vec<u8> },
    Unc { unc: UncConfig, cmpd: Vec<u16> },
    Unsupported([u8; 4]),
}

#[derive(Clone, Debug)]
pub(crate) struct SampleEntry {
    pub fourcc: [u8; 4],
    pub kind: EntryKind,
    pub width: usize,
    pub height: usize,
    pub color: Color,
    pub icc: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub(crate) struct Track {
    pub id: u32,
    pub handler: [u8; 4],
    pub timescale: u32,
    pub duration: u64,
    pub width: usize,
    pub height: usize,
    pub entries: Vec<SampleEntry>,
    /// (file offset, size, 1-based sample_description_index)
    pub samples: Vec<(u64, u32, u32)>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SequenceFile {
    pub timescale: u32,
    pub duration: u64,
    pub tracks: Vec<Track>,
}

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(message.into()))
}

/// Whether the buffer is a HEIF image sequence container: an `ftyp` whose
/// major or compatible brand is `msf1`, or a `moov` without `meta`/`mini`.
pub(crate) fn is_sequence(data: &[u8]) -> bool {
    let Ok(top) = boxes(data, 0) else {
        return false;
    };
    let mut has_moov = false;
    let mut has_meta = false;
    let mut is_msf1 = false;
    for b in &top {
        match &b.kind {
            b"ftyp" => {
                if b.payload.len() >= 8 {
                    let brands = &b.payload[8..];
                    if &b.payload[..4] == b"msf1"
                        || brands.chunks_exact(4).any(|c| c == b"msf1")
                    {
                        is_msf1 = true;
                    }
                }
            }
            b"moov" => has_moov = true,
            b"meta" | b"mini" => has_meta = true,
            _ => {}
        }
    }
    is_msf1 || (has_moov && !has_meta)
}

pub(crate) fn parse(data: &[u8]) -> Result<SequenceFile> {
    let top = boxes(data, 0)?;
    let moov = top
        .iter()
        .find(|b| &b.kind == b"moov")
        .ok_or_else(|| Error("HEIF sequence has no moov box".into()))?;
    let mut seq = SequenceFile::default();
    for b in boxes(moov.payload, 0)? {
        match &b.kind {
            b"mvhd" => {
                let p = b.payload;
                if p.len() < 20 {
                    return err("mvhd box is too short");
                }
                if p[0] == 1 {
                    if p.len() < 32 {
                        return err("mvhd v1 box is too short");
                    }
                    seq.timescale = read_u32(p, 20)?;
                    seq.duration = read_u64(p, 24)?;
                } else {
                    seq.timescale = read_u32(p, 12)?;
                    seq.duration = read_u32(p, 16)? as u64;
                }
            }
            b"trak" => {
                if let Some(track) = parse_trak(b.payload, data.len())? {
                    seq.tracks.push(track);
                }
            }
            _ => {}
        }
    }
    Ok(seq)
}

fn parse_trak(data: &[u8], file_len: usize) -> Result<Option<Track>> {
    // Every sample occupies at least one byte of the file, so the sample
    // count of any table in a track cannot exceed the file length. Bounding
    // by file_len prevents tiny malformed files from requesting gigabytes
    // of sample-table entries.
    let max_samples = file_len.max(1);
    let mut track = Track {
        id: 0,
        handler: [0; 4],
        timescale: 0,
        duration: 0,
        width: 0,
        height: 0,
        entries: Vec::new(),
        samples: Vec::new(),
    };
    let mut mdia = None;
    for b in boxes(data, 0)? {
        match &b.kind {
            b"tkhd" => {
                let p = b.payload;
                if p.is_empty() {
                    return err("tkhd box is empty");
                }
                if p[0] == 1 {
                    if p.len() < 24 {
                        return err("tkhd v1 box is too short");
                    }
                    track.id = read_u32(p, 20)?;
                } else {
                    if p.len() < 16 {
                        return err("tkhd v0 box is too short");
                    }
                    track.id = read_u32(p, 12)?;
                }
                if p.len() >= 8 {
                    let n = p.len();
                    track.width = (read_u32(p, n - 8)? >> 16) as usize;
                    track.height = (read_u32(p, n - 4)? >> 16) as usize;
                }
            }
            b"mdia" => mdia = Some(b.payload),
            _ => {}
        }
    }
    let Some(mdia) = mdia else {
        return Ok(None);
    };
    let mut minf = None;
    for b in boxes(mdia, 0)? {
        match &b.kind {
            b"mdhd" => {
                let p = b.payload;
                if p.is_empty() {
                    return err("mdhd box is empty");
                }
                if p[0] == 1 {
                    if p.len() < 32 {
                        return err("mdhd v1 box is too short");
                    }
                    track.timescale = read_u32(p, 20)?;
                    track.duration = read_u64(p, 24)?;
                } else {
                    if p.len() < 20 {
                        return err("mdhd v0 box is too short");
                    }
                    track.timescale = read_u32(p, 12)?;
                    track.duration = read_u32(p, 16)? as u64;
                }
            }
            b"hdlr" => {
                if b.payload.len() >= 12 {
                    track.handler.copy_from_slice(&b.payload[8..12]);
                }
            }
            b"minf" => minf = Some(b.payload),
            _ => {}
        }
    }
    let Some(minf) = minf else {
        return Ok(Some(track));
    };
    let Some(stbl) = boxes(minf, 0)?
        .into_iter()
        .find(|b| &b.kind == b"stbl")
        .map(|b| b.payload)
    else {
        return Ok(Some(track));
    };
    parse_stbl(stbl, &mut track, max_samples)?;
    if track.width == 0 && track.height == 0 {
        if let Some(e) = track.entries.first() {
            track.width = e.width;
            track.height = e.height;
        }
    }
    Ok(Some(track))
}

fn parse_stbl(stbl: &[u8], track: &mut Track, max_samples: usize) -> Result<()> {
    let mut sizes: Vec<u32> = Vec::new();
    let mut stsc: Vec<(u32, u32, u32)> = Vec::new();
    let mut chunk_offsets: Vec<u64> = Vec::new();
    for b in boxes(stbl, 0)? {
        let p = b.payload;
        match &b.kind {
            b"stsd" => {
                if p.len() < 8 {
                    return err("stsd box is too short");
                }
                for e in boxes(&p[8..], 0)? {
                    let entry = parse_sample_entry(e.kind, e.payload)?;
                    track.entries.push(entry);
                }
            }
            b"stsc" => {
                if p.len() < 8 {
                    return err("stsc box is too short");
                }
                let count = read_u32(p, 4)? as usize;
                if count > (p.len() - 8) / 12 {
                    return err("stsc entries are truncated");
                }
                for i in 0..count {
                    let at = 8 + i * 12;
                    stsc.push((read_u32(p, at)?, read_u32(p, at + 4)?, read_u32(p, at + 8)?));
                }
            }
            b"stsz" => {
                if p.len() < 12 {
                    return err("stsz box is too short");
                }
                let fixed = read_u32(p, 4)?;
                let count = read_u32(p, 8)? as usize;
                if count > max_samples {
                    return err("stsz sample count exceeds file size");
                }
                if fixed != 0 {
                    sizes = vec![fixed; count];
                } else {
                    if count > (p.len() - 12) / 4 {
                        return err("stsz sample sizes are truncated");
                    }
                    sizes.reserve(count);
                    for i in 0..count {
                        sizes.push(read_u32(p, 12 + i * 4)?);
                    }
                }
            }
            b"stco" => {
                if p.len() < 8 {
                    return err("stco box is too short");
                }
                let count = read_u32(p, 4)? as usize;
                if count > (p.len() - 8) / 4 {
                    return err("stco chunk offsets are truncated");
                }
                for i in 0..count {
                    chunk_offsets.push(read_u32(p, 8 + i * 4)? as u64);
                }
            }
            b"co64" => {
                if p.len() < 8 {
                    return err("co64 box is too short");
                }
                let count = read_u32(p, 4)? as usize;
                if count > (p.len() - 8) / 8 {
                    return err("co64 chunk offsets are truncated");
                }
                for i in 0..count {
                    chunk_offsets.push(read_u64(p, 8 + i * 8)?);
                }
            }
            _ => {}
        }
    }
    if stsc.is_empty() || chunk_offsets.is_empty() || sizes.is_empty() {
        return Ok(());
    }
    let mut sample_index = 0usize;
    for (chunk_idx, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_num = chunk_idx as u32 + 1;
        let mut spc = 0u32;
        let mut desc = 1u32;
        for &(first, count, index) in &stsc {
            if first <= chunk_num {
                spc = count;
                desc = index;
            } else {
                break;
            }
        }
        let mut off = chunk_off;
        for _ in 0..spc {
            if sample_index >= sizes.len() {
                return Ok(());
            }
            let size = sizes[sample_index];
            track.samples.push((off, size, desc));
            off = off
                .checked_add(size as u64)
                .ok_or_else(|| Error("sequence sample offset overflows".into()))?;
            sample_index += 1;
        }
    }
    Ok(())
}

fn parse_sample_entry(kind: [u8; 4], payload: &[u8]) -> Result<SampleEntry> {
    if payload.len() < 78 {
        return err(format!(
            "sequence sample entry '{}' is too short",
            fourcc(&kind)
        ));
    }
    let width = read_u16(payload, 24)? as usize;
    let height = read_u16(payload, 26)? as usize;
    let mut color = Color::default();
    let mut icc = None;
    let mut entry_kind = EntryKind::Unsupported(kind);
    let mut have_kind = false;
    for child in boxes(&payload[78..], 0)? {
        match &child.kind {
            b"colr" => parse_colr_property(child.payload, &mut color, &mut icc),
            b"hvcC" => {
                if kind == *b"hvc1" || kind == *b"hev1" {
                    if let Some(hvcc) = parse_hvcc_property(child.payload) {
                        entry_kind = EntryKind::Hevc { hvcc };
                        have_kind = true;
                    }
                }
            }
            b"av1C" => {
                if kind == *b"av01" {
                    entry_kind = EntryKind::Av1 {
                        av1c: child.payload.to_vec(),
                    };
                    have_kind = true;
                }
            }
            b"uncC" => {
                if kind == *b"uncv" {
                    if let Some(unc) = parse_unc_config(child.payload) {
                        entry_kind = EntryKind::Unc {
                            unc,
                            cmpd: Vec::new(),
                        };
                        have_kind = true;
                    }
                }
            }
            b"cmpd" => {
                if let EntryKind::Unc { cmpd, .. } = &mut entry_kind {
                    *cmpd = parse_cmpd(child.payload);
                }
            }
            _ => {}
        }
    }
    if (kind == *b"hvc1" || kind == *b"hev1" || kind == *b"av01" || kind == *b"uncv")
        && !have_kind
    {
        return err(format!(
            "sequence sample entry '{}' has no codec configuration",
            fourcc(&kind)
        ));
    }
    Ok(SampleEntry {
        fourcc: kind,
        kind: entry_kind,
        width,
        height,
        color,
        icc,
    })
}
