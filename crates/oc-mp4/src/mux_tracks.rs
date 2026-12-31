//! Minimal multi-track MP4 muxer used by the Android video editor's
//! lossless remux and HEVC re-encode export paths.
//!
//! One progressive file is written: `ftyp`, a single `mdat` holding all
//! tracks' samples (one chunk per track, track order), then `moov` with
//! `mvhd` and one `trak` per track.  Sample entries (`stsd` children) are
//! written verbatim, so a remux can copy an `hvc1`, `avc1` or `mp4a`
//! entry straight from the source without re-encoding anything.
//!
//! Samples are given in decode order with their duration (track
//! timescale), optional signed composition offset (`ctts` version 1 when
//! any offset is non-zero) and sync flag (`stss` only when not every
//! sample is a sync sample).

/// One sample in decode order.
#[derive(Debug, Clone, Default)]
pub struct MuxSample {
    /// Duration in the track's timescale units.
    pub duration: u32,
    /// Presentation minus decode time in timescale units (0 when unused).
    pub composition_offset: i32,
    /// True when this sample is a random-access (IDR) sync sample.
    pub sync: bool,
    /// Length-prefixed sample bytes, exactly as stored in `mdat`.
    pub data: Vec<u8>,
}

/// One track to write.
#[derive(Debug, Clone)]
pub struct MuxTrack {
    /// `vide` or `soun`.
    pub handler: [u8; 4],
    /// Media timescale (ticks per second).
    pub timescale: u32,
    /// Complete `stsd` sample entry box bytes (size + fourcc + payload).
    pub sample_entry: Vec<u8>,
    /// Track width in pixels (video); 0 for audio.
    pub width: u16,
    /// Track height in pixels (video); 0 for audio.
    pub height: u16,
    /// Track volume (0x0100 for audio, 0 for video).
    pub volume: u16,
    /// `tkhd` display matrix, row-major 16.16 fixed point
    /// (use [`identity_matrix`] or [`rotation_matrix`]).
    pub matrix: [u32; 9],
    /// Samples in decode order.
    pub samples: Vec<MuxSample>,
}

/// Identity display matrix for `tkhd`.
pub fn identity_matrix() -> [u32; 9] {
    [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000]
}

/// `tkhd` display matrix for a clockwise rotation in degrees
/// (0, 90, 180 or 270).  This is the standard ISO BMFF rotation
/// matrix: rotating the coded picture by `rotation` clockwise puts it
/// upright.
pub fn rotation_matrix(rotation: u16) -> [u32; 9] {
    match rotation % 360 {
        90 => [0, 0x0001_0000, 0, 0xFFFF_0000, 0, 0, 0, 0, 0x4000_0000],
        180 => [0xFFFF_0000, 0, 0, 0, 0xFFFF_0000, 0, 0, 0, 0x4000_0000],
        270 => [0, 0xFFFF_0000, 0, 0x0001_0000, 0, 0, 0, 0, 0x4000_0000],
        _ => identity_matrix(),
    }
}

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
    fn new() -> W {
        W { buf: Vec::new() }
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }
    fn bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn zeros(&mut self, n: usize) {
        self.buf.resize(self.buf.len() + n, 0);
    }
}

/// Serialises `tracks` into one progressive MP4 file.  Returns `None`
/// when there are no tracks or the payload does not fit a 32-bit `mdat`
/// box (the editor's exports are small).
pub fn write_multi_track_mp4(tracks: &[MuxTrack]) -> Option<Vec<u8>> {
    if tracks.is_empty() {
        return None;
    }
    let movie_timescale: u32 = 1000;

    // Track timing in movie timescale for mvhd/tkhd.
    let mut track_duration_ticks = Vec::with_capacity(tracks.len());
    let mut track_duration_movie = Vec::with_capacity(tracks.len());
    for t in tracks {
        let ts = t.timescale.max(1) as u64;
        let ticks: u64 = t.samples.iter().map(|s| s.duration as u64).sum();
        track_duration_ticks.push(ticks);
        let movie = (ticks * movie_timescale as u64 + ts / 2) / ts;
        track_duration_movie.push(movie);
    }
    let movie_duration = track_duration_movie.iter().copied().max().unwrap_or(0);

    // ftyp
    let mut ftyp = W::new();
    ftyp.bytes(b"isom");
    ftyp.u32(512);
    for brand in [b"isom", b"iso2", b"mp41"] {
        ftyp.bytes(brand);
    }
    let ftyp_box = bx(b"ftyp", &ftyp.buf);

    // mdat: one chunk per track, in track order.
    let mdat_payload_len: u64 = tracks
        .iter()
        .flat_map(|t| t.samples.iter())
        .map(|s| s.data.len() as u64)
        .sum();
    if mdat_payload_len + 8 > u32::MAX as u64 {
        return None;
    }
    let mdat_start = ftyp_box.len() as u64;
    let payload_start = mdat_start + 8;
    let mut chunk_offsets = Vec::with_capacity(tracks.len());
    let mut cursor = payload_start;
    for t in tracks {
        chunk_offsets.push(cursor as u32);
        for s in &t.samples {
            cursor += s.data.len() as u64;
        }
    }

    // Build trak boxes (stco uses the offsets computed above).
    let mut traks = Vec::new();
    for (idx, t) in tracks.iter().enumerate() {
        let is_video = &t.handler == b"vide";
        let is_audio = &t.handler == b"soun";
        let id = idx as u32 + 1;
        let media_duration = track_duration_ticks[idx].min(u32::MAX as u64) as u32;
        let tkhd_duration = track_duration_movie[idx].min(u32::MAX as u64) as u32;
        let sample_count = t.samples.len() as u32;

        // tkhd
        let mut tkhd = W::new();
        tkhd.u32(0x0000_0007); // version 0, flags: enabled | in_movie | in_preview
        tkhd.u32(0);
        tkhd.u32(0);
        tkhd.u32(id);
        tkhd.u32(0);
        tkhd.u32(tkhd_duration);
        tkhd.zeros(8);
        tkhd.u16(0); // layer
        tkhd.u16(0); // alternate group
        tkhd.u16(t.volume);
        tkhd.u16(0);
        for v in t.matrix {
            tkhd.u32(v);
        }
        tkhd.u32((t.width as u32) << 16);
        tkhd.u32((t.height as u32) << 16);
        let tkhd_box = bx(b"tkhd", &tkhd.buf);

        // mdhd
        let mut mdhd = W::new();
        mdhd.u32(0);
        mdhd.u32(0);
        mdhd.u32(0);
        mdhd.u32(t.timescale.max(1));
        mdhd.u32(media_duration);
        mdhd.u16(0x55c4); // 'und'
        mdhd.u16(0);
        let mdhd_box = bx(b"mdhd", &mdhd.buf);

        // hdlr
        let mut hdlr = W::new();
        hdlr.u32(0);
        hdlr.u32(0);
        hdlr.bytes(&t.handler);
        hdlr.zeros(12);
        if is_video {
            hdlr.bytes(b"VideoHandler\0");
        } else if is_audio {
            hdlr.bytes(b"SoundHandler\0");
        } else {
            hdlr.bytes(b"MediaHandler\0");
        }
        let hdlr_box = bx(b"hdlr", &hdlr.buf);

        // minf header box: vmhd for video, smhd for audio, nmhd otherwise.
        let minf_header = if is_video {
            let mut vmhd = W::new();
            vmhd.u32(1);
            vmhd.zeros(8);
            bx(b"vmhd", &vmhd.buf)
        } else if is_audio {
            let mut smhd = W::new();
            smhd.u32(0);
            smhd.u16(0);
            smhd.u16(0);
            bx(b"smhd", &smhd.buf)
        } else {
            bx(b"nmhd", &[0, 0, 0, 0])
        };

        // stsd with the verbatim sample entry.
        let mut stsd = W::new();
        stsd.u32(0);
        stsd.u32(1);
        stsd.bytes(&t.sample_entry);
        let stsd_box = bx(b"stsd", &stsd.buf);

        // stts
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for s in &t.samples {
            match runs.last_mut() {
                Some((count, last)) if *last == s.duration => *count += 1,
                _ => runs.push((1, s.duration)),
            }
        }
        let mut stts = W::new();
        stts.u32(0);
        stts.u32(runs.len() as u32);
        for (count, delta) in &runs {
            stts.u32(*count);
            stts.u32(*delta);
        }
        let stts_box = bx(b"stts", &stts.buf);

        // ctts v1 when any offset is non-zero.
        let mut stbl_payload = Vec::new();
        stbl_payload.extend_from_slice(&stsd_box);
        stbl_payload.extend_from_slice(&stts_box);
        if t.samples.iter().any(|s| s.composition_offset != 0) {
            let mut cruns: Vec<(u32, i32)> = Vec::new();
            for s in &t.samples {
                match cruns.last_mut() {
                    Some((count, last)) if *last == s.composition_offset => *count += 1,
                    _ => cruns.push((1, s.composition_offset)),
                }
            }
            let mut ctts = W::new();
            ctts.u32(0x0100_0000); // version 1 + flags
            ctts.u32(cruns.len() as u32);
            for (count, off) in &cruns {
                ctts.u32(*count);
                ctts.u32(*off as u32);
            }
            stbl_payload.extend_from_slice(&bx(b"ctts", &ctts.buf));
        }
        // stss only when some samples are not sync samples.
        if t.samples.iter().any(|s| !s.sync) {
            let syncs: Vec<u32> = t
                .samples
                .iter()
                .enumerate()
                .filter(|(_, s)| s.sync)
                .map(|(i, _)| i as u32 + 1)
                .collect();
            let mut stss = W::new();
            stss.u32(0);
            stss.u32(syncs.len() as u32);
            for n in &syncs {
                stss.u32(*n);
            }
            stbl_payload.extend_from_slice(&bx(b"stss", &stss.buf));
        }
        // stsc: one chunk holding every sample.
        let mut stsc = W::new();
        stsc.u32(0);
        stsc.u32(1);
        stsc.u32(1);
        stsc.u32(sample_count);
        stsc.u32(1);
        stbl_payload.extend_from_slice(&bx(b"stsc", &stsc.buf));
        // stsz
        let mut stsz = W::new();
        stsz.u32(0);
        stsz.u32(0);
        stsz.u32(sample_count);
        for s in &t.samples {
            stsz.u32(s.data.len() as u32);
        }
        stbl_payload.extend_from_slice(&bx(b"stsz", &stsz.buf));
        // stco
        let mut stco = W::new();
        stco.u32(0);
        stco.u32(1);
        stco.u32(chunk_offsets[idx]);
        stbl_payload.extend_from_slice(&bx(b"stco", &stco.buf));

        let stbl_box = bx(b"stbl", &stbl_payload);

        // dinf > dref > url
        let url_box = bx(b"url ", &[0, 0, 0, 1]);
        let mut dref = W::new();
        dref.u32(0);
        dref.u32(1);
        dref.bytes(&url_box);
        let dref_box = bx(b"dref", &dref.buf);
        let dinf_box = bx(b"dinf", &dref_box);

        let mut minf_payload = Vec::new();
        minf_payload.extend_from_slice(&minf_header);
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
        traks.push(bx(b"trak", &trak_payload));
    }

    // mvhd
    let mut mvhd = W::new();
    mvhd.u32(0);
    mvhd.u32(0);
    mvhd.u32(0);
    mvhd.u32(movie_timescale);
    mvhd.u32(movie_duration.min(u32::MAX as u64) as u32);
    mvhd.u32(0x0001_0000);
    mvhd.u16(0x0100);
    mvhd.u16(0);
    mvhd.zeros(8);
    for v in identity_matrix() {
        mvhd.u32(v);
    }
    mvhd.zeros(24);
    mvhd.u32(tracks.len() as u32 + 1);
    let mvhd_box = bx(b"mvhd", &mvhd.buf);

    let mut moov_payload = Vec::new();
    moov_payload.extend_from_slice(&mvhd_box);
    for trak in &traks {
        moov_payload.extend_from_slice(trak);
    }
    let moov_box = bx(b"moov", &moov_payload);

    // Assemble: ftyp + mdat header + mdat payload + moov.
    let mut out = Vec::with_capacity(
        ftyp_box.len() + 8 + mdat_payload_len as usize + moov_box.len(),
    );
    out.extend_from_slice(&ftyp_box);
    out.extend_from_slice(&((mdat_payload_len + 8) as u32).to_be_bytes());
    out.extend_from_slice(b"mdat");
    for t in tracks {
        for s in &t.samples {
            out.extend_from_slice(&s.data);
        }
    }
    out.extend_from_slice(&moov_box);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hvc1_entry() -> Vec<u8> {
        // Minimal fake hvc1 entry carrying an hvcC child box.
        let hvcc = [0x01u8, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x78, 0, 0xfc, 0xfd, 0xf8, 0xf8, 0, 0, 0x0f, 0];
        let mut payload = Vec::new();
        payload.extend_from_slice(&[0u8; 6]);
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&[0u8; 16]);
        payload.extend_from_slice(&128u16.to_be_bytes());
        payload.extend_from_slice(&64u16.to_be_bytes());
        payload.extend_from_slice(&[0u8; 50]);
        payload.extend_from_slice(&bx(b"hvcC", &hvcc));
        bx(b"hvc1", &payload)
    }

    #[test]
    fn multi_track_round_trips_through_demuxer() {
        let entry = hvc1_entry();
        let tracks = vec![
            MuxTrack {
                handler: *b"vide",
                timescale: 1000,
                sample_entry: entry.clone(),
                width: 128,
                height: 64,
                volume: 0,
                matrix: rotation_matrix(90),
                samples: vec![
                    MuxSample {
                        duration: 100,
                        composition_offset: 0,
                        sync: true,
                        data: vec![1, 2, 3, 4],
                    },
                    MuxSample {
                        duration: 100,
                        composition_offset: 50,
                        sync: false,
                        data: vec![5, 6, 7],
                    },
                ],
            },
            MuxTrack {
                handler: *b"soun",
                timescale: 48000,
                sample_entry: bx(b"mp4a", &[0u8; 28]),
                width: 0,
                height: 0,
                volume: 0x0100,
                matrix: identity_matrix(),
                samples: vec![MuxSample {
                    duration: 1024,
                    composition_offset: 0,
                    sync: true,
                    data: vec![9, 9, 9, 9, 9],
                }],
            },
        ];
        let bytes = write_multi_track_mp4(&tracks).unwrap();
        let movie = crate::parse(&bytes).unwrap();
        assert_eq!(movie.tracks.len(), 2);
        let video = movie.video_track().unwrap();
        assert_eq!(video.width, 128);
        assert_eq!(video.height, 64);
        assert_eq!(video.rotation, 90);
        assert_eq!(video.stsz, vec![4, 3]);
        assert_eq!(video.stts, vec![(2, 100)]);
        assert_eq!(video.ctts, vec![(1, 0), (1, 50)]);
        assert_eq!(video.stss, vec![1]);
        assert_eq!(video.sample_table(), vec![(36, 4), (40, 3)]);
        let audio = movie.audio_track().unwrap();
        assert_eq!(audio.timescale, 48000);
        assert_eq!(audio.stsz, vec![5]);
        assert_eq!(audio.sample_table(), vec![(43, 5)]);
        assert_eq!(audio.edit_list.len(), 0);
        let movie_duration = movie.duration;
        assert_eq!(movie.timescale, 1000);
        // Audio (1024/48000 s ~= 21 ms) is shorter than video (200 ms).
        assert_eq!(movie_duration, 200);
    }
}
