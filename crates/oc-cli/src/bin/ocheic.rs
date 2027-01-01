//! ocheic: decode a HEIF/HEIC still image to PNG, PPM or raw RGB.
//!
//! The output format is chosen from the output file extension: `.png` (the
//! default), `.ppm` (binary P6) or `.rgb` (tightly packed RGB24).  Decoding is
//! pure Rust with no external codec libraries.

use std::env;
use std::path::Path;
use std::process::ExitCode;

use oc_cli::new_file;
use oc_heif::Image;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocheic [--sequence] <input.heic> <output.png|output.ppm|output.rgb>\n\
         \n\
         With --sequence an msf1 image sequence is decoded frame by frame;\n\
         numbered outputs (<stem>-1.png, <stem>-2.png, ...) are written."
    );
    ExitCode::from(2)
}

fn numbered_path(path: &str, index: usize) -> String {
    let p = Path::new(path);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let name = match p.extension().and_then(|s| s.to_str()) {
        Some(ext) => format!("{stem}-{index}.{ext}"),
        None => format!("{stem}-{index}"),
    };
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            parent.join(name).to_string_lossy().into_owned()
        }
        _ => name,
    }
}

fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let sequence = args.iter().any(|a| a == "--sequence");
    args.retain(|a| a != "--sequence");
    if args.len() < 2 {
        return usage();
    }
    if sequence {
        let frames = match oc_heif::decode_sequence_file(Path::new(&args[0])) {
            Ok(frames) => frames,
            Err(error) => {
                eprintln!("{}: {error}", args[0]);
                return ExitCode::FAILURE;
            }
        };
        if frames.is_empty() {
            eprintln!("{}: image sequence has no frames", args[0]);
            return ExitCode::FAILURE;
        }
        let total = frames.len();
        for (i, image) in frames.iter().enumerate() {
            let out = numbered_path(&args[1], i + 1);
            eprintln!("{}: {}x{} frame {}/{}", args[0], image.width, image.height, i + 1, total);
            let bytes = encode(image, &out);
            if let Err(error) = new_file::check_paths(&args[0], &out) {
                eprintln!("{}: {error}", args[0]);
                return ExitCode::FAILURE;
            }
            if let Err(error) = new_file::write(&out, &bytes) {
                eprintln!("{}: {error}", out);
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }
    if let Err(error) = new_file::check_paths(&args[0], &args[1]) {
        eprintln!("{}: {error}", args[0]);
        return ExitCode::FAILURE;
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
    if let Err(error) = new_file::write(&args[1], &bytes) {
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