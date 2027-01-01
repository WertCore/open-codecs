//! Minimal Matroska writer.
//!
//! Serialises tracks and timestamped samples into a valid
//! `.mkv` file: EBML header, one unknown-size Segment holding
//! Info (1 µs TimestampScale), Tracks, one Cluster per sample
//! (SimpleBlock, no lacing) and a Cues index with one entry per
//! keyframe.  Timestamps are rounded down to whole microseconds.
//! The output is readable by FFmpeg and by this crate's demuxer;
//! it is not a general-purpose muxer (no SeekHead, attachments or
//! chapters, no unknown-size cluster optimisation).

use crate::TrackKind;

/// A track to write.
#[derive(Clone, Debug)]
pub struct MuxTrack<'a> {
    pub number: u64,
    pub kind: TrackKind,
    pub codec_id: &'a str,
    pub codec_private: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub sample_rate: f64,
    pub channels: u32,
    pub bit_depth: u32,
    pub default_duration_ns: u64,
}

/// One sample to write, in file order.
#[derive(Clone, Copy, Debug)]
pub struct MuxSample<'a> {
    pub track_number: u64,
    pub pts_ns: i64,
    pub data: &'a [u8],
    pub keyframe: bool,
}

fn write_id(out: &mut Vec<u8>, id: u32) {
    let bytes = id.to_be_bytes();
    let first = bytes.iter().position(|&b| b != 0).unwrap_or(3);
    out.extend_from_slice(&bytes[first..]);
}

fn write_size(out: &mut Vec<u8>, size: u64) {
    // Shortest vint that fits without hitting the all-ones
    // "unknown size" pattern.
    let mut len = 1usize;
    while size >= (1u64 << (7 * len)) - 1 {
        len += 1;
    }
    let v = size | (1u64 << (7 * len));
    out.extend_from_slice(&v.to_be_bytes()[8 - len..]);
}

fn write_elem(out: &mut Vec<u8>, id: u32, payload: &[u8]) {
    write_id(out, id);
    write_size(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn write_uint(out: &mut Vec<u8>, id: u32, v: u64) {
    let n = if v == 0 {
        1
    } else {
        (64 - v.leading_zeros() as usize + 7) / 8
    };
    let mut payload = Vec::with_capacity(n);
    payload.extend_from_slice(&v.to_be_bytes()[8 - n..]);
    write_elem(out, id, &payload);
}

fn write_str(out: &mut Vec<u8>, id: u32, s: &str) {
    write_elem(out, id, s.as_bytes());
}

fn master(id: u32, build: impl Fn(&mut Vec<u8>)) -> Vec<u8> {
    let mut payload = Vec::new();
    build(&mut payload);
    let mut out = Vec::with_capacity(payload.len() + 6);
    write_elem(&mut out, id, &payload);
    out
}

/// Unsigned vint for block track numbers (marker bit + value).
/// Saturates at the 8-byte EBML maximum (2^56 - 1) instead of
/// shifting past 64 bits for absurd track numbers.
fn write_track_vint(out: &mut Vec<u8>, v: u64) {
    let v = v.min((1u64 << 56) - 1);
    let mut len = 1usize;
    while len < 8 && v >= (1u64 << (7 * len)) {
        len += 1;
    }
    let value = v | (1u64 << (7 * len));
    out.extend_from_slice(&value.to_be_bytes()[8 - len..]);
}

/// Serialises tracks and samples into a complete `.mkv` file.
/// Sample timestamps are rounded down to whole microseconds;
/// negative presentation times clamp to a zero cluster timestamp
/// with a negative relative block timecode (saturating at the
/// i16 range, about ±32.7 ms at this scale).
pub fn mux(tracks: &[MuxTrack<'_>], samples: &[MuxSample<'_>]) -> Vec<u8> {
    // EBML header.
    let mut out = master(0x1A45_DFA3, |h| {
        write_uint(h, 0x4286, 1); // EBMLVersion
        write_uint(h, 0x42F7, 1); // EBMLReadVersion
        write_uint(h, 0x42F2, 4); // EBMLMaxIDLength
        write_uint(h, 0x42F3, 8); // EBMLMaxSizeLength
        write_str(h, 0x4282, "matroska"); // DocType
        write_uint(h, 0x4287, 4); // DocTypeVersion
        write_uint(h, 0x4285, 2); // DocTypeReadVersion
    });

    // Segment payload built separately so CueClusterPositions can be
    // recorded as offsets from the Segment element start.
    let mut seg = Vec::new();
    // Info: TimestampScale = 1000 (microseconds).
    seg.extend(master(0x1549_A966, |info| {
        write_uint(info, 0x2AD7_B1, 1000);
        write_str(info, 0x4D80, "oc-mkv");
        write_str(info, 0x5741, "oc-mkv");
    }));
    // Tracks.
    seg.extend(master(0x1654_AE6B, |tracks_out| {
        for t in tracks {
            tracks_out.extend(master(0xAE, |e| {
                write_uint(e, 0xD7, t.number);
                // UID must be unique and non-zero: number+1 keeps
                // tracks 0 and 1 distinct (u64::MAX wraps to 1).
                let uid = match t.number.checked_add(1) {
                    Some(v) if v != 0 => v,
                    _ => u64::MAX,
                };
                write_uint(e, 0x73C5, uid);
                let kind = match t.kind {
                    TrackKind::Video => 1,
                    TrackKind::Audio => 2,
                    TrackKind::Subtitle => 17,
                    TrackKind::Other(n) => n,
                };
                write_uint(e, 0x83, kind);
                write_str(e, 0x86, t.codec_id);
                if !t.codec_private.is_empty() {
                    write_elem(e, 0x63A2, t.codec_private);
                }
                write_str(e, 0x22B59C, "eng");
                if t.default_duration_ns > 0 {
                    write_uint(e, 0x23E383, t.default_duration_ns);
                }
                if t.kind == TrackKind::Video && (t.width > 0 || t.height > 0) {
                    let video = master(0xE0, |v| {
                        write_uint(v, 0xB0, t.width as u64);
                        write_uint(v, 0xBA, t.height as u64);
                    });
                    e.extend_from_slice(&video);
                }
                if t.kind == TrackKind::Audio {
                    let audio = master(0xE1, |a| {
                        write_elem(a, 0xB5, &(t.sample_rate as f32).to_be_bytes());
                        if t.channels > 0 {
                            write_uint(a, 0x9F, t.channels as u64);
                        }
                        if t.bit_depth > 0 {
                            write_uint(a, 0x6264, t.bit_depth as u64);
                        }
                    });
                    e.extend_from_slice(&audio);
                }
            }));
        }
    }));

    // Segment header: ID + unknown size (0xFF), 5 bytes total.
    write_id(&mut out, 0x1853_8067);
    out.push(0xFF);

    // Clusters (one per sample) and Cues.
    let mut cue_points: Vec<(u64, u64, u64)> = Vec::new(); // (units, track, cluster rel offset)
    let mut samples_out: Vec<u8> = Vec::new();
    for s in samples {
        let units = s.pts_ns.div_euclid(1000);
        let cluster_ts = units.max(0);
        let rel_tc = (units - cluster_ts).clamp(-32768, 32767) as i16;
        let mut block = Vec::with_capacity(s.data.len() + 8);
        write_track_vint(&mut block, s.track_number);
        block.extend_from_slice(&rel_tc.to_be_bytes());
        block.push(if s.keyframe { 0x80 } else { 0x00 });
        block.extend_from_slice(s.data);
        let cluster_rel = (seg.len() + samples_out.len()) as u64 + 5;
        let cluster = master(0x1F43_B675, |c| {
            write_uint(c, 0xE7, cluster_ts as u64);
            write_elem(c, 0xA3, &block);
        });
        if s.keyframe {
            cue_points.push((units.max(0) as u64, s.track_number, cluster_rel));
        }
        samples_out.extend_from_slice(&cluster);
    }
    seg.extend_from_slice(&samples_out);

    if !cue_points.is_empty() {
        seg.extend(master(0x1C53_BB6B, |cues| {
            for (units, track_number, cluster_rel) in &cue_points {
                cues.extend(master(0xBB, |cp| {
                    write_uint(cp, 0xB3, *units);
                    cp.extend(master(0xB7, |tp| {
                        write_uint(tp, 0xF7, *track_number);
                        write_uint(tp, 0xF1, *cluster_rel);
                    }));
                }));
            }
        }));
    }
    out.extend_from_slice(&seg);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Movie;

    #[test]
    fn mux_round_trips_through_demuxer() {
        let tracks = [
            MuxTrack {
                number: 1,
                kind: TrackKind::Video,
                codec_id: "V_VP9",
                codec_private: &[],
                width: 64,
                height: 64,
                sample_rate: 0.0,
                channels: 0,
                bit_depth: 0,
                default_duration_ns: 40_000_000,
            },
            MuxTrack {
                number: 2,
                kind: TrackKind::Audio,
                codec_id: "A_AAC",
                codec_private: &[0x12, 0x10],
                width: 0,
                height: 0,
                sample_rate: 48000.0,
                channels: 2,
                bit_depth: 0,
                default_duration_ns: 21_000_000,
            },
        ];
        let samples = [
            MuxSample { track_number: 1, pts_ns: 0, data: b"FRAME-A", keyframe: true },
            MuxSample { track_number: 2, pts_ns: 0, data: b"AUDIO1", keyframe: true },
            MuxSample { track_number: 1, pts_ns: 40_000_000, data: b"FRAME-B", keyframe: false },
            MuxSample { track_number: 2, pts_ns: 21_000_000, data: b"AUDIO2", keyframe: true },
        ];
        let bytes = mux(&tracks, &samples);
        let m = Movie::open(&bytes).unwrap();
        assert_eq!(m.timestamp_scale_ns, 1000);
        assert_eq!(m.tracks.len(), 2);
        assert_eq!(m.tracks[0].codec_id, "V_VP9");
        assert_eq!((m.tracks[0].width, m.tracks[0].height), (64, 64));
        assert_eq!(m.tracks[1].codec_id, "A_AAC");
        assert_eq!(m.tracks[1].codec_private[..], [0x12, 0x10]);
        assert_eq!(m.tracks[1].sample_rate, 48000.0);
        assert_eq!(m.samples.len(), 4);
        assert_eq!(m.samples[0].stored, b"FRAME-A");
        assert!(m.samples[0].keyframe);
        assert_eq!(m.samples[1].stored, b"AUDIO1");
        assert_eq!(m.samples[2].stored, b"FRAME-B");
        assert_eq!(m.samples[2].pts_ns, 40_000_000);
        assert!(!m.samples[2].keyframe);
        assert_eq!(m.samples[3].pts_ns, 21_000_000);
        // One cue per keyframe sample.
        assert_eq!(m.cues.len(), 3);
        assert_eq!(m.cues[0].time_ns, 0);
        assert_eq!(m.cues[1].time_ns, 0);
        assert_eq!(m.cues[1].track_number, 2);
        // The first cue points exactly at the first Cluster element.
        let first_cluster = bytes
            .windows(4)
            .position(|w| w == [0x1F, 0x43, 0xB6, 0x75])
            .unwrap() as u64;
        assert_eq!(m.cues[0].cluster_offset, first_cluster);
    }
}
