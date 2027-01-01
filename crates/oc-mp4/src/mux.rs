//! Minimal MP4 muxer for a single HEVC video track.
//!
//! Writes a progressive (faststart-free) `isom` file: ftyp, one mdat
//! holding every sample in one chunk, and a moov with mvhd/trak/mdia
//! describing `length_size_minus_one = 3` samples.  This is the write
//! counterpart of the demuxer in this crate; it exists so the encoder
//! in `oc-hevc-enc` can emit ordinary `.mp4` files.  Timestamps are
//! constant-rate (one stts entry per run of equal sample durations);
//! when composition offsets are supplied (reordered B-frame streams)
//! a version-1 (signed) ctts box carries them.

use crate::hvcc::HvcC;

fn bx(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 8);
    out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

struct W {
    buf: Vec<u8>,
}

impl W {
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn zeros(&mut self, n: usize) {
        self.buf.resize(self.buf.len() + n, 0);
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
}

/// Serialises a one-track hvc1 MP4 file.
///
/// `samples` are complete samples in stream (length-prefixed) format;
/// `sample_durations`[i] is sample i's duration in `timescale` units.
pub fn write_hvc1_mp4(
    hvcc: &HvcC,
    width: u32,
    height: u32,
    timescale: u32,
    sample_durations: &[u32],
    samples: &[Vec<u8>],
) -> Vec<u8> {
    write_hvc1_mp4_inner(hvcc, width, height, timescale, sample_durations, samples, None, None)
}

/// Like `write_hvc1_mp4`, but each sample also carries a signed
/// composition offset (presentation time minus decode time, in
/// timescale units, samples in decode order).  Emits a ctts v1 box
/// when any offset is non-zero.
pub fn write_hvc1_mp4_with_offsets(
    hvcc: &HvcC,
    width: u32,
    height: u32,
    timescale: u32,
    sample_durations: &[u32],
    samples: &[Vec<u8>],
    composition_offsets: &[i32],
) -> Vec<u8> {
    assert_eq!(composition_offsets.len(), samples.len());
    write_hvc1_mp4_inner(
        hvcc,
        width,
        height,
        timescale,
        sample_durations,
        samples,
        Some(composition_offsets),
        None,
    )
}

/// Like `write_hvc1_mp4_with_offsets`, and says which samples decoding can
/// start at (`stss`), where not all of them are.
#[allow(clippy::too_many_arguments)]
pub fn write_hvc1_mp4_with_sync(
    hvcc: &HvcC,
    width: u32,
    height: u32,
    timescale: u32,
    sample_durations: &[u32],
    samples: &[Vec<u8>],
    composition_offsets: &[i32],
    sync: &[bool],
) -> Vec<u8> {
    assert_eq!(composition_offsets.len(), samples.len());
    assert_eq!(sync.len(), samples.len());
    let offsets = Some(composition_offsets);
    write_hvc1_mp4_inner(hvcc, width, height, timescale, sample_durations, samples, offsets, Some(sync))
}

#[allow(clippy::too_many_arguments)]
fn write_hvc1_mp4_inner(
    hvcc: &HvcC,
    width: u32,
    height: u32,
    timescale: u32,
    sample_durations: &[u32],
    samples: &[Vec<u8>],
    composition_offsets: Option<&[i32]>,
    sync: Option<&[bool]>,
) -> Vec<u8> {
    assert_eq!(sample_durations.len(), samples.len());
    let total_duration: u64 = sample_durations.iter().map(|&d| d as u64).sum();

    // ftyp
    let mut ftyp = W { buf: Vec::new() };
    ftyp.bytes(b"isom");
    ftyp.u32(512);
    for brand in [b"isom", b"iso2", b"mp41"] {
        ftyp.bytes(brand);
    }
    let ftyp_box = bx(b"ftyp", &ftyp.buf);

    // mdat (single chunk at a known offset), with a 64-bit size if it needs one.
    let mdat_size = samples.iter().map(|s| s.len() as u64).sum::<u64>() + 8;
    let large = mdat_size > u32::MAX as u64;
    let chunk_offset = (ftyp_box.len() + if large { 16 } else { 8 }) as u32;

    // mvhd (version 0)
    let mut mvhd = W { buf: Vec::new() };
    mvhd.u32(0); // version + flags
    mvhd.u32(0); // creation
    mvhd.u32(0); // modification
    mvhd.u32(timescale);
    mvhd.u32(total_duration.min(u32::MAX as u64) as u32);
    mvhd.u32(0x0001_0000); // rate 1.0
    mvhd.u16(0x0100); // volume 1.0
    mvhd.u16(0); // reserved
    mvhd.zeros(8); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        mvhd.u32(v);
    }
    mvhd.zeros(24); // pre_defined
    mvhd.u32(2); // next_track_id
    let mvhd_box = bx(b"mvhd", &mvhd.buf);

    // tkhd (version 0, flags = enabled | in_movie | in_preview)
    let mut tkhd = W { buf: Vec::new() };
    tkhd.u32(0x0000_0007);
    tkhd.u32(0);
    tkhd.u32(0);
    tkhd.u32(1); // track id
    tkhd.u32(0); // reserved
    tkhd.u32(total_duration.min(u32::MAX as u64) as u32);
    tkhd.zeros(8); // reserved
    tkhd.u16(0); // layer
    tkhd.u16(0); // alternate group
    tkhd.u16(0); // volume (video: 0)
    tkhd.u16(0); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        tkhd.u32(v);
    }
    tkhd.u32(width << 16);
    tkhd.u32(height << 16);
    let tkhd_box = bx(b"tkhd", &tkhd.buf);

    // mdhd
    let mut mdhd = W { buf: Vec::new() };
    mdhd.u32(0);
    mdhd.u32(0);
    mdhd.u32(0);
    mdhd.u32(timescale);
    mdhd.u32(total_duration.min(u32::MAX as u64) as u32);
    mdhd.u16(0x55c4); // language: 'und'
    mdhd.u16(0); // pre_defined
    let mdhd_box = bx(b"mdhd", &mdhd.buf);

    // hdlr
    let mut hdlr = W { buf: Vec::new() };
    hdlr.u32(0);
    hdlr.u32(0); // pre_defined
    hdlr.bytes(b"vide");
    hdlr.zeros(12);
    hdlr.bytes(b"VideoHandler\0");
    let hdlr_box = bx(b"hdlr", &hdlr.buf);

    // vmhd
    let mut vmhd = W { buf: Vec::new() };
    vmhd.u32(1); // version 0, flags 1 (data_reference_index via dinf instead)
    vmhd.u16(0); // graphicsmode
    vmhd.u16(0);
    vmhd.u16(0);
    vmhd.u16(0);
    let vmhd_box = bx(b"vmhd", &vmhd.buf);

    // dinf > dref > url
    let url_box = bx(b"url ", &[0, 0, 0, 1]);
    let mut dref = W { buf: Vec::new() };
    dref.u32(0);
    dref.u32(1);
    dref.bytes(&url_box);
    let dref_box = bx(b"dref", &dref.buf);
    let dinf_box = bx(b"dinf", &dref_box);

    // stsd > hvc1 > hvcC
    let mut entry = W { buf: Vec::new() };
    entry.zeros(6);
    entry.u16(1); // data_reference_index
    entry.u16(0); // pre_defined
    entry.u16(0); // reserved
    entry.zeros(12); // pre_defined[3]
    entry.u16(width.min(u16::MAX as u32) as u16);
    entry.u16(height.min(u16::MAX as u32) as u16);
    entry.u32(0x0048_0000); // horizresolution 72 dpi
    entry.u32(0x0048_0000); // vertresolution
    entry.u32(0); // reserved
    entry.u16(1); // frame_count
    entry.zeros(32); // compressorname
    entry.u16(0x0018); // depth
    entry.i16(-1); // pre_defined
    entry.bytes(&bx(b"hvcC", &hvcc.to_bytes()));
    let mut stsd = W { buf: Vec::new() };
    stsd.u32(0);
    stsd.u32(1);
    stsd.bytes(&bx(b"hvc1", &entry.buf));
    let stsd_box = bx(b"stsd", &stsd.buf);

    // stts (run-length compressed)
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &d in sample_durations {
        match runs.last_mut() {
            Some((_, last)) if *last == d => runs.last_mut().unwrap().0 += 1,
            _ => runs.push((1, d)),
        }
    }
    let mut stts = W { buf: Vec::new() };
    stts.u32(0);
    stts.u32(runs.len() as u32);
    for (count, delta) in &runs {
        stts.u32(*count);
        stts.u32(*delta);
    }
    let stts_box = bx(b"stts", &stts.buf);

    // ctts v1 (signed offsets), run-length compressed; only when the
    // stream actually reorders (some offset differs from zero).
    let ctts_box = composition_offsets
        .filter(|offs| offs.iter().any(|&o| o != 0))
        .map(|offs| {
            let mut runs: Vec<(u32, i32)> = Vec::new();
            for &o in offs {
                match runs.last_mut() {
                    Some((_, last)) if *last == o => runs.last_mut().unwrap().0 += 1,
                    _ => runs.push((1, o)),
                }
            }
            let mut ctts = W { buf: Vec::new() };
            ctts.u32(0x0100_0000); // version 1 + flags
            ctts.u32(runs.len() as u32);
            for (count, offset) in &runs {
                ctts.u32(*count);
                ctts.u32(*offset as u32);
            }
            bx(b"ctts", &ctts.buf)
        });

    // stsc: one chunk holding every sample.
    let mut stsc = W { buf: Vec::new() };
    stsc.u32(0);
    stsc.u32(1);
    stsc.u32(1);
    stsc.u32(samples.len() as u32);
    stsc.u32(1);
    let stsc_box = bx(b"stsc", &stsc.buf);

    // stsz
    let mut stsz = W { buf: Vec::new() };
    stsz.u32(0);
    stsz.u32(0);
    stsz.u32(samples.len() as u32);
    for s in samples {
        stsz.u32(s.len() as u32);
    }
    let stsz_box = bx(b"stsz", &stsz.buf);

    // stco
    let mut stco = W { buf: Vec::new() };
    stco.u32(0);
    stco.u32(1);
    stco.u32(chunk_offset);
    let stco_box = bx(b"stco", &stco.buf);

    // stss: absent when every sample is one.
    let stss_box = sync.filter(|sync| sync.iter().any(|&s| !s)).map(|sync| {
        let numbers: Vec<u32> = (1..).zip(sync).filter(|(_, &s)| s).map(|(i, _)| i).collect();
        let mut stss = W { buf: Vec::new() };
        stss.u32(0);
        stss.u32(numbers.len() as u32);
        for number in numbers {
            stss.u32(number);
        }
        bx(b"stss", &stss.buf)
    });

    let mut stbl_payload = Vec::new();
    stbl_payload.extend_from_slice(&stsd_box);
    stbl_payload.extend_from_slice(&stts_box);
    if let Some(ctts) = &ctts_box {
        stbl_payload.extend_from_slice(ctts);
    }
    if let Some(stss) = &stss_box {
        stbl_payload.extend_from_slice(stss);
    }
    stbl_payload.extend_from_slice(&stsc_box);
    stbl_payload.extend_from_slice(&stsz_box);
    stbl_payload.extend_from_slice(&stco_box);
    let stbl_box = bx(b"stbl", &stbl_payload);

    let mut minf_payload = Vec::new();
    minf_payload.extend_from_slice(&vmhd_box);
    minf_payload.extend_from_slice(&dinf_box);
    minf_payload.extend_from_slice(&stbl_box);
    let minf_box = bx(b"minf", &minf_payload);

    let mut mdia_payload = Vec::new();
    mdia_payload.extend_from_slice(&mdhd_box);
    mdia_payload.extend_from_slice(&hdlr_box);
    mdia_payload.extend_from_slice(&minf_box);
    let mdia_box = bx(b"mdia", &mdia_payload);

    let mut trak_payload = Vec::new();
    trak_payload.extend_from_slice(&tkhd_box);
    trak_payload.extend_from_slice(&mdia_box);
    let trak_box = bx(b"trak", &trak_payload);

    let mut moov_payload = Vec::new();
    moov_payload.extend_from_slice(&mvhd_box);
    moov_payload.extend_from_slice(&trak_box);
    let moov_box = bx(b"moov", &moov_payload);

    let mut out = ftyp_box;
    if large {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&(mdat_size + 8).to_be_bytes());
    } else {
        out.extend_from_slice(&(mdat_size as u32).to_be_bytes());
        out.extend_from_slice(b"mdat");
    }
    for s in samples {
        out.extend_from_slice(s);
    }
    out.extend_from_slice(&moov_box);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hvcc::HvcC;
    use crate::Movie;

    #[test]
    fn written_file_parses_back() {
        let mut hvcc = HvcC::default();
        hvcc.configuration_version = 1;
        hvcc.general_profile_idc = 1;
        hvcc.general_profile_compatibility_flags = 0x6000_0000;
        hvcc.general_level_idc = 120;
        hvcc.length_size_minus_one = 3;
        hvcc.arrays = vec![
            (32, true, vec![vec![0x40, 0x01, 1, 2, 3]]),
            (33, true, vec![vec![0x42, 0x01, 4, 5]]),
            (34, true, vec![vec![0x44, 0x01, 6]]),
        ];
        let samples = vec![vec![0, 0, 0, 4, 0x26, 1, 9, 9], vec![0, 0, 0, 3, 0x26, 1, 7]];
        let bytes = write_hvc1_mp4(&hvcc, 128, 64, 90000, &[3000, 3000], &samples);
        let movie = crate::parse(&bytes).unwrap();
        let track = movie.video_track().unwrap();
        assert_eq!(track.stsz, vec![8, 7]);
        assert_eq!(track.stts, vec![(2, 3000)]);
        assert_eq!(track.stco, vec![36]);
        let entry = track.sample_entry.as_ref().unwrap();
        let parsed = entry.hvc_c.as_ref().unwrap();
        assert_eq!(parsed.general_profile_idc, 1);
        assert_eq!(parsed.length_size_minus_one, 3);
        assert_eq!(parsed.arrays.len(), 3);
    }

    #[test]
    fn samples_to_start_at_are_told() {
        let samples = vec![vec![0u8; 5]; 4];
        let write = |sync: &[bool]| {
            let hvcc = HvcC { configuration_version: 1, length_size_minus_one: 3, ..HvcC::default() };
            write_hvc1_mp4_with_sync(&hvcc, 64, 64, 90000, &[3000; 4], &samples, &[0, 3000, -3000, 0], sync)
        };
        let stss = |file: &[u8]| {
            let movie = crate::parse(file).unwrap();
            movie.tracks[0].stss.clone()
        };
        assert_eq!(stss(&write(&[true, false, true, false])), [1, 3]);
        // All of them, which is what a missing box means.
        assert!(stss(&write(&[true; 4])).is_empty());
    }
}
