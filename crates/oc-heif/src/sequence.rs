//! HEIF image sequences (`msf1` brand, ISO/IEC 23008-12).
//!
//! Parses the `moov` box of an `msf1` file into tracks, their visual sample
//! entries (`hvc1`/`hev1`, `av01`, `uncv`) and sample tables.  Pixel decoding
//! lives in the parent module so the sequence path shares the still-image
//! decoders, colour handling and ICC conversion.

use std::io::{Read, Seek, SeekFrom};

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

/// Walks top-level box headers to classify a HEIF image sequence: `msf1` in
/// the `ftyp` major or compatible brands, or another brand of HEIF and a
/// `moov` box without `meta`/`mini`. Without such a brand it is a movie, which
/// has a `moov` as well. Seeking past box payloads keeps this cheap on large
/// files while allowing arbitrarily long `ftyp` brand lists.
pub fn is_sequence(mut f: impl Read + Seek) -> bool {
    const HEIF: [&[u8; 4]; 12] = [
        b"mif1", b"mif2", b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs",
        b"avif", b"avis",
    ];
    let Ok(len) = f.seek(SeekFrom::End(0)) else {
        return false;
    };
    if f.seek(SeekFrom::Start(0)).is_err() {
        return false;
    }
    let mut pos = 0u64;
    let mut has_moov = false;
    let mut has_meta = false;
    let mut is_msf1 = false;
    let mut is_heif = false;
    while len - pos >= 8 {
        let mut hdr = [0u8; 8];
        if f.read_exact(&mut hdr).is_err() {
            return false;
        }
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let kind = &hdr[4..8];
        let (header, size) = match size32 {
            0 => (8u64, len - pos),
            1 => {
                if len - pos < 16 {
                    return false;
                }
                let mut ext = [0u8; 8];
                if f.read_exact(&mut ext).is_err() {
                    return false;
                }
                (16u64, u64::from_be_bytes(ext))
            }
            v => (8u64, v),
        };
        if size < header {
            return false;
        }
        let Some(end) = pos.checked_add(size).filter(|&end| end <= len) else {
            return false;
        };
        match kind {
            b"ftyp" => {
                let payload_len = size - header;
                if payload_len >= 8 {
                    let read_len = payload_len.min(1 << 20) as usize;
                    let mut brands = vec![0u8; read_len];
                    if f.read_exact(&mut brands).is_err() {
                        return false;
                    }
                    // The major brand, its version, and the compatible brands.
                    let has = |brand: &[u8; 4]| {
                        &brands[..4] == brand || brands[8..].chunks_exact(4).any(|c| c == brand)
                    };
                    is_msf1 |= has(b"msf1");
                    is_heif |= HEIF.into_iter().any(has);
                }
            }
            b"moov" => has_moov = true,
            b"meta" | b"mini" => has_meta = true,
            _ => {}
        }
        if f.seek(SeekFrom::Start(end)).is_err() {
            return false;
        }
        pos = end;
    }
    is_msf1 || (is_heif && has_moov && !has_meta)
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

#[cfg(test)]
mod tests {
    use super::is_sequence;
    use std::io::Cursor;

    fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let size = (8 + payload.len() as u32).to_be_bytes();
        [&size[..], kind, payload].concat()
    }

    fn file(brands: &[&[u8; 4]], boxes: &[&[u8; 4]]) -> Cursor<Vec<u8>> {
        let mut ftyp = [brands[0], &[0; 4][..]].concat();
        brands.iter().for_each(|brand| ftyp.extend(*brand));
        let mut data = boxed(b"ftyp", &ftyp);
        boxes.iter().for_each(|kind| data.extend(boxed(kind, &[0; 12])));
        Cursor::new(data)
    }

    #[test]
    fn a_movie_is_no_image_sequence() {
        let movie: [&[u8; 4]; 3] = [b"free", b"mdat", b"moov"];
        assert!(!is_sequence(file(&[b"isom", b"iso2", b"mp41"], &movie)));
        assert!(!is_sequence(file(&[b"mp42", b"hvc1"], &movie)));
        // QuickTime files may have no `ftyp` at all.
        assert!(!is_sequence(Cursor::new(boxed(b"moov", &[0; 12]))));
        assert!(!is_sequence(Cursor::new(Vec::new())));
    }

    #[test]
    fn brands_tell_image_sequences() {
        assert!(is_sequence(file(&[b"msf1", b"hevc"], &[b"moov"])));
        assert!(is_sequence(file(&[b"heic", b"mif1", b"msf1"], &[b"meta", b"moov"])));
        assert!(is_sequence(file(&[b"avis", b"iso8"], &[b"moov"])));
        assert!(is_sequence(file(&[b"mif1"], &[b"moov"])));
        // Still images, one of them next to a sequence.
        assert!(!is_sequence(file(&[b"mif1"], &[b"meta", b"mdat"])));
        assert!(!is_sequence(file(&[b"avif", b"avis"], &[b"meta", b"moov"])));
        // `msf1` as the last of many brands.
        let mut brands = vec![b"mif1"; 1025];
        brands.push(b"msf1");
        assert!(is_sequence(file(&brands, &[b"meta", b"mdat"])));
    }

    /// A size that overflows the offset is refused, without a panic or a seek
    /// to somewhere else.
    #[test]
    fn a_box_size_that_overflows_is_refused() {
        let mut data = file(&[b"mif1"], &[b"moov"]).into_inner();
        data.extend([&[0, 0, 0, 1], &b"free"[..], &[255; 8], &[0; 8]].concat());
        assert!(!is_sequence(Cursor::new(data)));
    }
}
