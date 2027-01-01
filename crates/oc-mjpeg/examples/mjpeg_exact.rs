//! Holds the inverse DCT of oc-mjpeg to the sum of T.81 A.3.3, written out
//! without any factorisation, on real frames.
//!
//! ```text
//! cargo run --release -p oc-mjpeg --example mjpeg_exact -- frame.jpg [frame.mjpeg ...]
//! ```
//!
//! Every frame is decoded once more with a transform that keeps the
//! coefficients of every data unit, and each unit is then reconstructed
//! again from the written sum. The two agree on every sample but those
//! where the written sum in double precision lies within 1e-6 of a half:
//! there the rounding is decided exactly by the crate instead (see the
//! tests of `idct`), and those are counted. The exit status is 1 when any
//! other sample differs.

use std::env;
use std::fs;
use std::process::ExitCode;

#[path = "../tests/support/mod.rs"]
mod support;

fn main() -> ExitCode {
    let paths: Vec<String> = env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: mjpeg_exact <frame.jpg>...");
        return ExitCode::from(2);
    }
    let (mut frames, mut checked, mut undecided, mut failed) = (0usize, 0usize, 0usize, 0usize);
    for path in &paths {
        let data = match fs::read(path) {
            Ok(data) => data,
            Err(error) => {
                eprintln!("mjpeg_exact: {path}: {error}");
                return ExitCode::FAILURE;
            }
        };
        let mut mismatched = 0usize;
        for frame in oc_mjpeg::split_frames(&data) {
            match support::against_written_sum(frame) {
                Ok((good, undecided_here, bad)) => {
                    checked += good;
                    undecided += undecided_here;
                    mismatched += bad;
                }
                // Nothing to check: a segment of tables without a frame,
                // or a frame the decoder refuses by name.
                Err(error) => eprintln!("mjpeg_exact: {path}: a frame is not decoded: {error}"),
            }
            frames += 1;
        }
        if mismatched != 0 {
            failed += 1;
        }
        println!("{path}: {mismatched} samples differ from the written sum");
    }
    println!("{frames} frames: {checked} samples agree with the written sum, {undecided} lie too close to a half for it");
    if failed != 0 {
        eprintln!("mjpeg_exact: {failed} file(s) differ from the written sum");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
