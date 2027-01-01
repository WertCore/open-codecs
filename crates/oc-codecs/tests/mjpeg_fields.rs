//! Interlaced Motion JPEG through the registry.

#![cfg(feature = "mjpeg")]

#[path = "../../oc-mjpeg/tests/support/mod.rs"]
mod support;

use oc_media::{Codec, Frame};
use support::{encode, pattern};

fn field(width: u16, height: u16, sampling: &[(u8, u8)], polarity: u8) -> Vec<u8> {
    let mut spec = pattern(width, height, sampling, polarity.into());
    spec.avi1 = Some((polarity, None));
    encode(&spec)
}

fn decode(sample: &[u8], threads: usize) -> Result<Frame, String> {
    let mut decoder = oc_codecs::mjpeg::MJPEG.create_with_threads(threads);
    let mut shown = decoder.decode(sample).transpose().into_iter().chain(decoder.flush());
    let first = shown.next().expect("a result for the sample");
    assert!(shown.next().is_none());
    first
}

#[test]
fn two_fields_are_a_frame_of_twice_the_height() {
    for sampling in [&[(1, 1)][..], &[(2, 2), (1, 1), (1, 1)], &[(2, 1), (1, 1), (1, 1)], &[(1, 1); 3]] {
        let sample = [field(33, 17, sampling, 1), field(33, 17, sampling, 2)].concat();
        for threads in [1, 3] {
            let frame = decode(&sample, threads).unwrap();
            assert_eq!((frame.info.width, frame.info.height), (33, 34));
            let (across, down) = frame.info.chroma.subsampling();
            for plane in frame.u.iter().chain(&frame.v) {
                assert_eq!((plane.width(), plane.height()), (33usize.div_ceil(across), 34usize.div_ceil(down)));
            }
        }
    }
}

#[test]
fn fields_that_do_not_fit_are_an_error() {
    let plain: &[(u8, u8)] = &[(2, 1), (1, 1), (1, 1)];
    // The first component of both has two samples in a line, and the others
    // eight and five.
    let coarse: &[(u8, u8)] = &[(1, 1), (4, 1), (4, 1)];
    for (first, second) in [
        (field(8, 16, coarse, 1), field(5, 16, coarse, 2)),
        (field(32, 16, plain, 1), field(24, 16, plain, 2)),
        (field(32, 16, plain, 1), field(32, 24, plain, 2)),
        (field(32, 16, plain, 1), field(32, 16, &[(1, 1); 3], 2)),
        (field(32, 16, plain, 1), field(32, 16, &[(1, 1)], 2)),
    ] {
        for threads in [1, 3] {
            assert_eq!(
                decode(&[&first[..], &second].concat(), threads).unwrap_err(),
                "malformed JPEG: fields of different sizes"
            );
        }
    }
}
