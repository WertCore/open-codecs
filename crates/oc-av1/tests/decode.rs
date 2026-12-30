//! Whole-stream decoding.
//!
//! The clips in `tests/data` were encoded with libaom from synthetic sources,
//! and are small enough to commit. Their expected output is FFmpeg's (which
//! decodes with dav1d); aomdec produces the same bytes for each of them.
//! Streams no encoder here produces are spliced together from those clips.

use oc_av1::frame::parse_uncompressed_header;
use oc_av1::obu::parse_obus;
use oc_av1::sequence::parse_sequence_header;
use oc_av1::{Decoder, Error, ObuType, Shown};

macro_rules! clip {
    ($name:literal) => {
        &include_bytes!(concat!("data/", $name, ".obu"))[..]
    };
}

/// Decodes a stream to the bytes FFmpeg's rawvideo output has.
fn decode(stream: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
    let mut decoder = Decoder::new();
    let mut frames = Vec::new();
    for obu in parse_obus(stream)? {
        frames.extend(decoder.decode_obu(&obu)?.as_ref().map(raw));
    }
    frames.extend(decoder.flush().as_ref().map(raw));
    Ok(frames)
}

fn raw(shown: &Shown) -> Vec<u8> {
    let planes = shown.picture.planes[..shown.color.num_planes]
        .iter()
        .flatten();
    if shown.color.bit_depth == 8 {
        planes.map(|&v| v as u8).collect()
    } else {
        planes.flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// 64-bit FNV-1a.
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn clips_match_the_reference_decoders() {
    let clips: [(&str, &[u8], usize, u64); 14] = [
        ("kf64", clip!("kf64"), 6144, 0xfda5420e7a3fc5e8),
        // Quantiser and loop filter deltas per superblock, and segments.
        (
            "delta_q_lf",
            clip!("delta_q_lf"),
            126750,
            0x035ab85fb5c16cb2,
        ),
        (
            "grain_422_10bit",
            clip!("grain_422_10bit"),
            103488,
            0xe90a6958b415cbf0,
        ),
        (
            "inter_444_10bit",
            clip!("inter_444_10bit"),
            155232,
            0x3eccb9ca683ddbdd,
        ),
        ("lossless", clip!("lossless"), 9966, 0x3fe14f8ee33735be),
        (
            "low_delay_444",
            clip!("low_delay_444"),
            19800,
            0xf52f54d74c35e87d,
        ),
        (
            "low_delay_a",
            clip!("low_delay_a"),
            9900,
            0x8f7ddb163ba3f01e,
        ),
        (
            "low_delay_b",
            clip!("low_delay_b"),
            9900,
            0x611804a37142ee26,
        ),
        ("mono", clip!("mono"), 84500, 0x5b3f2a1771b2ab71),
        // 67x49 in 128x128 superblocks: every block passes the frame edge.
        (
            "odd_size_128sb",
            clip!("odd_size_128sb"),
            24915,
            0xab4e1a5c1bcd6728,
        ),
        // A key frame of 130x130, then smaller frames that refer to it.
        ("resize", clip!("resize"), 71114, 0xa7c100ce07cc0c7e),
        (
            "screen_block_copy",
            clip!("screen_block_copy"),
            122880,
            0x4247b613fa0b1f82,
        ),
        ("superres", clip!("superres"), 126750, 0x53a7dd6e20ee04e9),
        // Frame headers and tile groups in OBUs of their own.
        (
            "tile_groups",
            clip!("tile_groups"),
            150930,
            0x7556f0cc28ca2fea,
        ),
    ];
    for (name, stream, size, expected) in clips {
        let output = decode(stream)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .concat();
        assert_eq!(output.len(), size, "{name}");
        assert_eq!(hash(&output), expected, "{name}");
    }
}

/// Bits of a syntax structure, for rewriting headers.
struct Bits(Vec<bool>);

impl Bits {
    fn of(bytes: &[u8], range: std::ops::Range<usize>) -> Bits {
        Bits(
            range
                .map(|i| bytes[i / 8] >> (7 - i % 8) & 1 != 0)
                .collect(),
        )
    }

    fn put(&mut self, value: u32, n: u32) {
        self.0.extend((0..n).rev().map(|i| value >> i & 1 != 0));
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![0; self.0.len().div_ceil(8)];
        for (i, _) in self.0.iter().enumerate().filter(|(_, &bit)| bit) {
            out[i / 8] |= 0x80 >> (i % 8);
        }
        out
    }
}

const SEQUENCE_HEADER: u8 = 1;
const TEMPORAL_DELIMITER: u8 = 2;
const FRAME_HEADER: u8 = 3;
const FRAME: u8 = 6;

/// An OBU, with the layer extension when `layer` gives a spatial id.
fn obu(obu_type: u8, layer: Option<u8>, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![obu_type << 3 | (layer.is_some() as u8) << 2 | 2];
    out.extend(layer.map(|id| id << 3));
    let mut size = payload.len();
    while size >= 0x80 {
        out.push(size as u8 | 0x80);
        size >>= 7;
    }
    out.push(size as u8);
    out.extend_from_slice(payload);
    out
}

/// The sequence header and the frames of a clip.
fn parts(stream: &[u8]) -> (&[u8], Vec<&[u8]>) {
    let obus = parse_obus(stream).unwrap();
    let of = |wanted| {
        obus.iter()
            .filter(move |o| o.obu_type == wanted)
            .map(|o| o.payload)
    };
    let sequence = of(ObuType::SequenceHeader).next().unwrap();
    let frames = of(ObuType::Frame).collect();
    (sequence, frames)
}

/// Rewrites a shown key frame as a hidden one that is stored in `slot` only.
fn hide_key_frame(sequence: &[u8], frame: &[u8], slot: u32) -> Vec<u8> {
    let seq = parse_sequence_header(sequence).unwrap();
    let hdr = parse_uncompressed_header(&seq, frame, 0, 0).unwrap();
    // disable_cdf_update, allow_screen_content_tools, force_integer_mv,
    // frame_size_override_flag and order_hint follow the four bits rewritten
    // here; refresh_frame_flags is only coded for a hidden key frame.
    let fixed = 4 + 3 + hdr.allow_screen_content_tools as usize + seq.order_hint_bits as usize;
    let mut bits = Bits(Vec::new());
    bits.put(0b0_00_0_1_0, 6);
    bits.0.extend(Bits::of(frame, 4..fixed).0);
    bits.put(1 << slot, 8);
    bits.0.extend(Bits::of(frame, fixed..hdr.header_bits).0);
    let mut out = bits.bytes();
    out.extend_from_slice(&frame[hdr.header_bits.div_ceil(8)..]);
    out
}

#[test]
fn showing_a_hidden_key_frame_restarts_prediction_from_it() {
    let (sequence, a) = parts(clip!("low_delay_a"));
    let (same, b) = parts(clip!("low_delay_b"));
    assert_eq!(sequence, same);
    // The last frame predicts from slot 0. That holds the key frame of `a`
    // until the hidden one, stored in slot 1, is shown (section 7.21).
    let delimiter = obu(TEMPORAL_DELIMITER, None, &[]);
    let stream = [
        delimiter.clone(),
        obu(SEQUENCE_HEADER, None, sequence),
        obu(FRAME, None, a[0]),
        delimiter.clone(),
        obu(FRAME, None, &hide_key_frame(sequence, b[0], 1)),
        obu(FRAME_HEADER, None, &[0b1_001_1_000]),
        delimiter,
        obu(FRAME, None, b[1]),
    ]
    .concat();
    let expected = [
        decode(clip!("low_delay_a")).unwrap()[..1].to_vec(),
        decode(clip!("low_delay_b")).unwrap(),
    ]
    .concat();
    assert_eq!(decode(&stream).unwrap(), expected);
}

#[test]
fn a_new_sample_format_drops_the_old_references() {
    let (_, i420) = parts(clip!("low_delay_a"));
    let (_, i444) = parts(clip!("low_delay_444"));
    let sequences = [
        parts(clip!("low_delay_a")).0,
        parts(clip!("low_delay_444")).0,
    ];
    for (before, after, frames) in [(0, 1, [i420[0], i444[1]]), (1, 0, [i444[0], i420[1]])] {
        // An inter frame that would predict from planes of another size.
        let stream = [
            obu(SEQUENCE_HEADER, None, sequences[before]),
            obu(FRAME, None, frames[0]),
            obu(SEQUENCE_HEADER, None, sequences[after]),
            obu(FRAME, None, frames[1]),
        ]
        .concat();
        assert!(matches!(decode(&stream), Err(Error::Invalid(_))));

        // The same through the single-frame interface, whose caller owns
        // the state and may not know that it has to be cleared.
        let mut state = oc_av1::DecoderState::new();
        let old = parse_sequence_header(sequences[before]).unwrap();
        let new = parse_sequence_header(sequences[after]).unwrap();
        let key = parse_uncompressed_header(&old, frames[0], 0, 0).unwrap();
        oc_av1::decode_frame_with_state(&old, &key, frames[0], &mut state).unwrap();
        let inter = oc_av1::frame::parse_uncompressed_header_with_refs(
            &new,
            frames[1],
            0,
            0,
            &state.ref_context(),
        )
        .unwrap();
        let result = oc_av1::decode_frame_with_state(&new, &inter, frames[1], &mut state);
        assert!(matches!(result, Err(Error::Invalid(_))));
    }
}

#[test]
fn an_inter_frame_needs_its_references() {
    let (sequence, frames) = parts(clip!("low_delay_a"));
    let stream = [
        obu(SEQUENCE_HEADER, None, sequence),
        obu(FRAME, None, frames[1]),
    ]
    .concat();
    assert_eq!(
        decode(&stream),
        Err(Error::Invalid("reference to a frame that was not decoded"))
    );
}

#[test]
fn only_the_top_layer_of_the_operating_point_is_output() {
    let (sequence, frames) = parts(clip!("low_delay_a"));
    // operating_point_idc follows 12 bits of a header without timing info:
    // temporal layer 0, spatial layers 0 and 1.
    let mut bits = Bits::of(sequence, 0..sequence.len() * 8);
    for (i, bit) in bits.0[12..24].iter_mut().enumerate() {
        *bit = 0x301 >> (11 - i) & 1 != 0;
    }
    let sequence = obu(SEQUENCE_HEADER, None, &bits.bytes());
    let all = decode(clip!("low_delay_a")).unwrap();
    let delimiter = obu(TEMPORAL_DELIMITER, None, &[]);
    let (base, top) = (
        obu(FRAME, Some(0), frames[0]),
        obu(FRAME, Some(1), frames[1]),
    );

    let both = [&delimiter[..], &sequence, &base, &top].concat();
    assert_eq!(decode(&both).unwrap(), all[1..]);
    // Without the top layer, the unit still yields the best it has.
    for end in [&delimiter[..], &[]] {
        let base_only = [&delimiter[..], &sequence, &base, end].concat();
        assert_eq!(decode(&base_only).unwrap(), all[..1]);
    }
    // Spatial layer 2 is not in the operating point.
    let dropped = obu(FRAME, Some(2), frames[1]);
    let extra = [&delimiter[..], &sequence, &base, &dropped].concat();
    assert_eq!(decode(&extra).unwrap(), all[..1]);
}

#[test]
fn damaged_tile_groups_are_errors() {
    let stream = clip!("tile_groups");
    let obus = parse_obus(stream).unwrap();
    let groups: Vec<usize> = (0..obus.len())
        .filter(|&i| obus[i].obu_type == ObuType::TileGroup)
        .collect();
    let feed = |order: &[usize]| {
        let mut decoder = Decoder::new();
        order
            .iter()
            .try_for_each(|&i| decoder.decode_obu(&obus[i]).map(drop))
    };
    let first = groups[0];
    // The second group before the first, a group twice, and one on its own.
    let mut swapped: Vec<usize> = (0..=first + 1).collect();
    swapped.swap(first, first + 1);
    assert!(feed(&swapped).is_err());
    let mut twice: Vec<usize> = (0..=first).collect();
    twice.push(first);
    assert!(feed(&twice).is_err());
    let headless: Vec<usize> = (0..=first)
        .filter(|&i| obus[i].obu_type != ObuType::FrameHeader)
        .collect();
    assert!(feed(&headless).is_err());
}

#[test]
fn corrupt_streams_neither_panic_nor_hang() {
    let clips = [
        clip!("odd_size_128sb"),
        clip!("low_delay_444"),
        clip!("superres"),
        clip!("tile_groups"),
        clip!("screen_block_copy"),
    ];
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move |below: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize % below
    };
    for round in 0..60 {
        let mut stream = clips[round % clips.len()].to_vec();
        for _ in 0..1 + random(4) {
            let at = random(stream.len());
            stream[at] = random(256) as u8;
        }
        let Ok(obus) = parse_obus(&stream) else {
            continue;
        };
        let mut decoder = Decoder::new();
        for obu in &obus {
            // An error must leave the decoder usable for what follows.
            if let Ok(Some(shown)) = decoder.decode_obu(obu) {
                let luma = shown.picture.width * shown.picture.height;
                assert_eq!(shown.picture.planes[0].len(), luma);
            }
        }
    }
}

/// Everything a decoder with some threads reports for a stream, in order.
fn events(stream: &[u8], threads: usize) -> Vec<Result<Vec<u8>, Error>> {
    let Ok(obus) = parse_obus(stream) else {
        return Vec::new();
    };
    let mut decoder = Decoder::with_threads(threads);
    let mut events: Vec<_> = obus
        .iter()
        .filter_map(|obu| decoder.decode_obu(obu).transpose())
        .collect();
    events.extend(
        std::iter::from_fn(|| decoder.finish().transpose()).map(|r| r.map(|o| o.to_shown())),
    );
    events
        .into_iter()
        .map(|event| event.map(|shown| raw(&shown)))
        .collect()
}

/// Pictures, errors and their order do not depend on the number of threads,
/// on whole streams or damaged ones.
#[test]
fn threads_change_nothing() {
    let clips = [
        clip!("low_delay_a"),
        clip!("low_delay_444"),
        clip!("inter_444_10bit"),
        clip!("resize"),
        clip!("superres"),
        clip!("grain_422_10bit"),
        clip!("tile_groups"),
        clip!("screen_block_copy"),
    ];
    let mut seed = 99u64;
    let mut random = move |below: usize| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % below
    };
    for round in 0..6 * clips.len() {
        let mut stream = clips[round % clips.len()].to_vec();
        if round >= clips.len() {
            // Damage past the first headers, where some frames survive.
            let at = stream.len() / 3 + random(stream.len() * 2 / 3);
            stream[at] ^= 1 << random(8);
        }
        let expected = events(&stream, 1);
        assert!(!expected.is_empty());
        for threads in [2, 5] {
            assert!(
                events(&stream, threads) == expected,
                "round {round}, {threads} threads"
            );
        }
    }
}

/// A frame that refers to one that failed fails too, instead of waiting for
/// it or using what there is of it.
#[test]
fn a_failed_frame_fails_those_that_refer_to_it() {
    let (sequence, frames) = parts(clip!("low_delay_a"));
    // Tile data that ends in ones is not a complete tile.
    let mut damaged = frames[0].to_vec();
    let half = damaged.len() / 2;
    damaged[half..].fill(0xff);
    let stream = [
        obu(SEQUENCE_HEADER, None, sequence),
        obu(FRAME, None, &damaged),
        obu(FRAME, None, frames[1]),
        obu(FRAME, None, frames[0]),
        obu(FRAME, None, frames[1]),
    ]
    .concat();
    let good = decode(clip!("low_delay_a")).unwrap();
    for threads in [1, 4] {
        let events = events(&stream, threads);
        assert_eq!(events.len(), 4, "{threads} threads");
        assert!(events[0].is_err());
        assert_eq!(
            events[1],
            Err(Error::Invalid("reference frame was not decoded"))
        );
        // The next key frame starts over.
        assert!(events[2].as_ref() == Ok(&good[0]) && events[3].as_ref() == Ok(&good[1]));
    }
}

/// A decoder can be dropped while its threads are at work, and pictures that
/// were not asked for do not get lost before the end.
#[test]
fn threads_end_with_the_decoder() {
    let stream = clip!("low_delay_a");
    let obus = parse_obus(stream).unwrap();
    for count in 0..=obus.len() {
        let mut decoder = Decoder::with_threads(3);
        for obu in &obus[..count] {
            decoder.decode_obu(obu).unwrap();
        }
    }
    let mut decoder = Decoder::with_threads(3);
    let early = obus
        .iter()
        .filter(|obu| decoder.decode_obu(obu).unwrap().is_some())
        .count();
    let late = std::iter::from_fn(|| decoder.flush()).count();
    assert_eq!(early + late, decode(stream).unwrap().len());
}
