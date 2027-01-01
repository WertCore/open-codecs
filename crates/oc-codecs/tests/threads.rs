//! What an application sees must not depend on the number of threads.

#![cfg(all(feature = "av1", feature = "avc", feature = "hevc", feature = "mjpeg"))]

use oc_media::{Codec, Frame, FrameInfo};

/// Every stream committed with four of the decoders that use threads. That of
/// VP8 has tests/random_streams.rs in its own crate.
fn streams() -> Vec<(&'static dyn Codec, String, Vec<u8>)> {
    let mut out = Vec::new();
    for id in ["av1", "avc", "hevc", "mjpeg"] {
        let codec = oc_codecs::find(id).unwrap();
        let dir = format!("{}/../oc-{id}/tests/data", env!("CARGO_MANIFEST_DIR"));
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        files.sort();
        assert!(files.len() > 5, "{dir}");
        for path in files {
            let data = std::fs::read(&path).unwrap();
            out.push((codec, path.display().to_string(), data));
        }
    }
    out
}

fn decode(codec: &dyn Codec, data: &[u8], threads: Option<usize>) -> Vec<Result<Frame, String>> {
    let mut decoder = match threads {
        Some(threads) => codec.create_with_threads(threads),
        None => codec.create(),
    };
    let mut out = Vec::new();
    for unit in codec.split(data, 0).unwrap() {
        out.extend(decoder.decode(unit).transpose());
    }
    out.extend(decoder.flush());
    out
}

fn contents(frame: &Frame) -> (FrameInfo, Vec<u8>) {
    let mut out = Vec::new();
    frame.write_planar(&mut out);
    let (sub_w, sub_h) = frame.info.chroma.subsampling();
    let (width, height) = (frame.info.width, frame.info.height);
    assert_eq!((frame.y.width(), frame.y.height()), (width, height));
    for plane in [&frame.u, &frame.v].into_iter().flatten() {
        let size = (width.div_ceil(sub_w), height.div_ceil(sub_h));
        assert_eq!((plane.width(), plane.height()), size);
    }
    (frame.info, out)
}

#[test]
fn frames_are_the_same_with_any_number_of_threads() {
    for (codec, name, data) in streams() {
        let one = decode(codec, &data, Some(1));
        assert!(!one.is_empty(), "{name}");
        // Compared only now, when the decoder is gone and all buffers that it
        // wanted back have been used again.
        let one: Vec<_> = one
            .iter()
            .map(|f| contents(f.as_ref().expect(&name)))
            .collect();
        for threads in [Some(2), Some(5), None] {
            let frames = decode(codec, &data, threads);
            let frames: Vec<_> = frames
                .iter()
                .map(|f| contents(f.as_ref().expect(&name)))
                .collect();
            assert!(frames == one, "{name} with {threads:?} threads");
        }
    }
}

#[test]
fn damage_costs_the_same_pictures_with_any_number_of_threads() {
    let mut failed = 0;
    for (codec, name, mut data) in streams() {
        // Past the headers, in the middle of some picture.
        let at = data.len() * 2 / 3;
        for byte in &mut data[at..at + 12] {
            *byte ^= 0x5a;
        }
        if codec.split(&data, 0).is_none() {
            continue;
        }
        let split = |results: Vec<Result<Frame, String>>| {
            let (good, bad): (Vec<_>, Vec<_>) = results.into_iter().partition(Result::is_ok);
            let good: Vec<_> = good.iter().flatten().map(contents).collect();
            (good, bad.len())
        };
        let one = split(decode(codec, &data, Some(1)));
        for threads in [3, 8] {
            let more = split(decode(codec, &data, Some(threads)));
            // HEVC reports a damaged picture once, or with one thread once for
            // each of its slices.
            assert_eq!(
                more.1 > 0,
                one.1 > 0,
                "errors of {name} with {threads} threads"
            );
            assert!(more.0 == one.0, "{name} with {threads} threads");
        }
        failed += one.1.min(1);
    }
    assert!(failed > 5, "only {failed} streams reported their damage");
}
