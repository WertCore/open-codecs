//! Small streams for what the text of RFC 6386 leaves open or says in passing.

use crate::common::{Frame, Random, SegmentData, Segments, REFRESH};

const SIZE: (u32, u32) = (64, 48);
const OTHER: (u32, u32) = (48, 80);

fn segments(map: bool, absolute: bool, quantizer: [i32; 4]) -> Option<Segments> {
    Some(Segments {
        map: map.then_some([128; 3]),
        data: Some(SegmentData {
            absolute,
            quantizer,
            filter: [0; 4],
        }),
    })
}

/// A frame whose segments differ a lot, with a new map or the one there is.
fn segmented(key: bool, size: (u32, u32), map: bool) -> Frame {
    Frame {
        segments: segments(map, true, [0, 40, 80, 127]),
        ..Frame::new(key, size)
    }
}

/// An interframe that predicts nearly all from golden or from altref.
fn from(golden: bool) -> Frame {
    Frame {
        ref_probs: [1, 1, if golden { 255 } else { 1 }],
        refresh_last: false,
        ..Frame::new(false, SIZE)
    }
}

/// Last, golden and altref are three different frames, and then one with these
/// copies, before frames that predict from golden and altref.
fn copies(golden: u32, altref: u32) -> Vec<Frame> {
    let only = |golden, altref| Frame {
        golden,
        altref,
        refresh_last: false,
        index: 60,
        ref_probs: [200, 128, 128],
        ..Frame::new(false, SIZE)
    };
    vec![
        Frame::new(true, SIZE),
        only(REFRESH, 0),
        only(0, REFRESH),
        only(golden, altref),
        from(true),
        from(false),
    ]
}

/// Every case by its name, with its packets.
pub fn cases() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let off = |key| Frame::new(key, SIZE);
    let (key, inter) = (true, false);
    let map = |key| segmented(key, SIZE, true);
    let keep = |key| segmented(key, SIZE, false);
    let quantizer = |index, absolute, quantizer, delta: i32| {
        [key, inter].map(|key| Frame {
            index,
            index_deltas: [delta, -delta, delta, -delta, delta],
            segments: segments(true, absolute, quantizer),
            ..Frame::new(key, SIZE)
        })
    };
    let filter = |absolute, filter, delta: i32| {
        [key, inter].map(|key| Frame {
            level: 30,
            index: 60,
            deltas: Some(Some([delta; 8])),
            segments: Some(Segments {
                map: Some([128; 3]),
                data: Some(SegmentData {
                    absolute,
                    quantizer: [if absolute { 60 } else { 0 }; 4],
                    filter,
                }),
            }),
            ..Frame::new(key, SIZE)
        })
    };
    let frames: Vec<(&'static str, Vec<Frame>)> = vec![
        (
            "no clamping needed",
            vec![Frame { color: 1, ..off(key) }, off(inter)],
        ),
        (
            "quantiser below the range",
            quantizer(10, false, [-60, -11, -10, -1], 15).into(),
        ),
        (
            "quantiser above the range",
            quantizer(120, false, [60, 8, 7, 1], -15).into(),
        ),
        (
            "negative absolute quantiser",
            quantizer(50, true, [-40, -1, 0, 127], 15).into(),
        ),
        (
            "filter level out of the range",
            filter(false, [-60, 60, 33, -31], 20).into(),
        ),
        (
            "filter level out of the range, negative delta",
            filter(false, [-60, 60, 33, -31], -20).into(),
        ),
        (
            "negative absolute filter level",
            filter(true, [-60, -1, 0, 63], 20).into(),
        ),
        (
            "only some filter deltas updated",
            [[9, -9, 20, 5, 7, -12, 15, 30], [0, 0, -30, 0, 0, 25, 0, 0]]
                .into_iter()
                .enumerate()
                .map(|(i, deltas)| Frame {
                    level: 30,
                    index: 60,
                    deltas: Some(Some(deltas)),
                    ..Frame::new(i == 0, SIZE)
                })
                .collect(),
        ),
        ("golden and altref swapped", copies(2, 2)),
        ("last to golden to altref", copies(1, 2)),
        ("last to altref to golden", copies(2, 1)),
        ("last to both", copies(1, 1)),
        (
            "map, interframe without segments, same map",
            vec![map(key), off(inter), keep(inter)],
        ),
        (
            "map, key frame without segments, same map",
            vec![map(key), off(key), keep(inter)],
        ),
        (
            "map, key and interframe without segments, same map",
            vec![map(key), off(key), off(inter), keep(inter)],
        ),
        (
            "map, key frame without a map, same map",
            vec![map(key), keep(key), keep(inter)],
        ),
        (
            "map of an interframe, key frame without segments, same map",
            vec![off(key), map(inter), off(key), keep(inter)],
        ),
        (
            "map, key frame without segments, key frame without a map",
            vec![map(key), off(key), keep(key), keep(inter)],
        ),
        (
            "no map at all",
            vec![off(key), keep(inter), keep(inter)],
        ),
        (
            "map, other size without segments, same map",
            vec![
                map(key),
                Frame::new(key, OTHER),
                segmented(inter, OTHER, false),
                off(key),
                keep(inter),
            ],
        ),
        (
            "map, other size without a map, same map",
            vec![
                map(key),
                segmented(key, OTHER, false),
                segmented(inter, OTHER, false),
                keep(key),
                keep(inter),
            ],
        ),
    ];
    // Found among the random streams.
    let only_zeros = crate::common::stream(&mut Random(481), true);
    let mut cases = vec![("blocks with tokens for zeros only", only_zeros)];
    let written = frames
        .into_iter()
        .enumerate()
        .map(|(seed, (name, frames))| {
            let random = &mut Random(seed as u64 + 1);
            (name, frames.iter().map(|frame| frame.write(random)).collect())
        });
    cases.extend(written);
    cases
}
