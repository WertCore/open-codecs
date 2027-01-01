//! The VP8 test vectors of the WebM project, by the MD5 sum of every frame.
//!
//! They are not in this repository. To run the test, clone
//! <https://github.com/webmproject/vp8-test-vectors> and name the directory:
//! `OC_VP8_VECTORS=<directory> cargo test -p oc-cli --test vp8_vectors -- --ignored`

use std::path::{Path, PathBuf};

use oc_cli::picture_hash::md5;
use oc_media::{Codec, Frame};

/// The packets of an IVF file.
fn packets(ivf: &[u8]) -> Vec<&[u8]> {
    assert_eq!(&ivf[..4], b"DKIF");
    let mut rest = &ivf[32..];
    let mut out = Vec::new();
    while rest.len() >= 12 {
        let size = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        out.push(&rest[12..12 + size]);
        rest = &rest[12 + size..];
    }
    out
}

fn sums(ivf: &[u8], threads: usize) -> Vec<String> {
    let mut decoder = oc_codecs::vp8::VP8.create_with_threads(threads);
    let mut samples = Vec::new();
    let mut out = Vec::new();
    let mut add = |frame: Frame| {
        samples.clear();
        frame.write_planar(&mut samples);
        out.push(md5(&samples).iter().map(|b| format!("{b:02x}")).collect());
    };
    for packet in packets(ivf) {
        decoder
            .decode(packet)
            .unwrap()
            .into_iter()
            .for_each(&mut add);
    }
    decoder
        .flush()
        .into_iter()
        .map(Result::unwrap)
        .for_each(&mut add);
    out
}

fn vectors(directory: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(directory).unwrap();
    let mut out: Vec<PathBuf> = entries.map(|entry| entry.unwrap().path()).collect();
    out.retain(|path| path.extension().is_some_and(|e| e == "ivf"));
    out.sort();
    out
}

#[test]
#[ignore = "needs the test vectors"]
fn every_frame_has_its_sum() {
    let directory = std::env::var("OC_VP8_VECTORS").expect("OC_VP8_VECTORS names a directory");
    let list = vectors(Path::new(&directory));
    assert!(!list.is_empty());
    let (mut frames, mut wrong) = (0, Vec::new());
    for path in &list {
        let sums_path = format!("{}.md5", path.display());
        let want = std::fs::read_to_string(sums_path).unwrap();
        let want: Vec<&str> = want
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .collect();
        let ivf = std::fs::read(path).unwrap();
        for threads in [1, 2, 8] {
            let got = sums(&ivf, threads);
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            if first.is_some() || got.len() != want.len() {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                wrong.push((name, threads, first, got.len(), want.len()));
            }
        }
        frames += want.len();
    }
    println!("{} files, {frames} frames", list.len());
    assert!(
        wrong.is_empty(),
        "file, threads, first wrong frame, frames, expected: {wrong:#?}"
    );
}
