//! `ochevcenc <input.yuv> <output.265> <W>x<H> [--frames N] [--qp N]`
//!
//! Reads raw 4:2:0 8-bit frames and writes an Annex B HEVC stream.
//! At this stage coding units are prediction-only (`cbf_* = 0`); the
//! input samples select the geometry and frame count but are not yet
//! coded into residuals.

use oc_hevc_enc::{encode_picture, Config};
use std::io::{Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: ochevcenc <input.yuv> <output.265> <W>x<H> [--frames N] [--qp N]");
        std::process::exit(2);
    }
    let (input, output, size) = (&args[0], &args[1], &args[2]);
    let (width, height) = match size.split_once('x') {
        Some((w, h)) => match (w.parse::<u32>(), h.parse::<u32>()) {
            (Ok(w), Ok(h)) => (w, h),
            _ => {
                eprintln!("invalid size {size}");
                std::process::exit(2);
            }
        },
        None => {
            eprintln!("invalid size {size}");
            std::process::exit(2);
        }
    };
    let mut frames: Option<usize> = None;
    let mut qp = 30i32;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" if i + 1 < args.len() => {
                frames = args[i + 1].parse().ok();
                i += 2;
            }
            "--qp" if i + 1 < args.len() => {
                qp = args[i + 1].parse().unwrap_or(30);
                i += 2;
            }
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(2);
            }
        }
    }
    let mut data = Vec::new();
    if let Err(e) = std::fs::File::open(input)
        .and_then(|mut f| f.read_to_end(&mut data))
    {
        eprintln!("{input}: {e}");
        std::process::exit(1);
    }
    let cfg = Config {
        width,
        height,
        qp,
    };
    let frame_bytes = (width as usize) * (height as usize) * 3 / 2;
    let count = frames.unwrap_or_else(|| data.len() / frame_bytes.max(1));
    let mut out = Vec::new();
    for f in 0..count {
        let start = f * frame_bytes;
        if start + frame_bytes > data.len() {
            eprintln!("input ended after {f} frame(s)");
            break;
        }
        match encode_picture(&cfg, &data[start..start + frame_bytes]) {
            Ok(bytes) => out.extend_from_slice(&bytes),
            Err(e) => {
                eprintln!("encode failed: {e}");
                std::process::exit(1);
            }
        }
    }
    if let Err(e) = std::fs::File::create(output).and_then(|mut f| f.write_all(&out)) {
        eprintln!("{output}: {e}");
        std::process::exit(1);
    }
    eprintln!("wrote {count} frame(s) ({} bytes) -> {output}", out.len());
    eprintln!("note: prediction-only skeleton; samples are not coded yet");
}
