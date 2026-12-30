//! In-process decoder benchmark for performance regression checks.
//!
//! Usage: `cargo run --release -p oc-av1 --example bench -- <file.obu> <iterations>`

use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: bench <file.obu> <iterations>");
    let iters: usize = args.next().expect("iterations").parse().expect("number");
    let data = std::fs::read(&path).expect("read input");
    let obus = oc_av1::obu::parse_obus(&data).expect("parse OBUs");

    let run = || -> usize {
        let mut decoder = oc_av1::Decoder::new();
        let shown = obus
            .iter()
            .filter_map(|obu| decoder.decode_obu(obu).expect("decode"))
            .map(std::hint::black_box)
            .count();
        shown + decoder.flush().is_some() as usize
    };

    let frames = run();
    let start = Instant::now();
    for _ in 0..iters {
        run();
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    println!("{frames} frames, {ms:.1} ms per run, {:.2} ms per frame", ms / frames.max(1) as f64);
}
