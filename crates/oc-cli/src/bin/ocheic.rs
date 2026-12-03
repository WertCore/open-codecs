//! ocheic: decode a HEIF/HEIC still image to PNG, PPM or raw RGB.
//!
//! The output format is chosen from the output file extension: `.png` (the
//! default), `.ppm` (binary P6) or `.rgb` (tightly packed RGB24).  Decoding is
//! pure Rust with no external codec libraries.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use oc_heif::Image;

fn usage() -> ExitCode {
    eprintln!("usage: ocheic <input.heic> <output.png|output.ppm|output.rgb>");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let image = match oc_heif::decode_file(Path::new(&args[0])) {
        Ok(image) => image,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    eprintln!("{}: {}x{}", args[0], image.width, image.height);

    let bytes = encode(&image, &args[1]);
    if let Err(error) = fs::write(&args[1], &bytes) {
        eprintln!("{}: {error}", args[1]);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn encode(image: &Image, path: &str) -> Vec<u8> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".ppm") {
        let mut out = Vec::with_capacity(image.rgb.len() + 32);
        out.extend_from_slice(format!("P6\n{} {}\n255\n", image.width, image.height).as_bytes());
        out.extend_from_slice(&image.rgb);
        out
    } else if lower.ends_with(".rgb") {
        image.rgb.clone()
    } else {
        image.to_png()
    }
}