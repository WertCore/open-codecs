//! Tiny CLI used by tests/image.ps1: decode an image to raw RGBA, or
//! encode raw RGBA to PNG/JPEG.
//!
//! Usage:
//!   decode <input> <output.rgba>            decode any supported image
//!   png <w> <h> <rgba-in> <out.png>         encode RGBA as PNG
//!   jpeg <w> <h> <quality> <rgba-in> <out.jpg>  encode RGBA as JPEG

use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("decode") => {
            let data = fs::read(&args[2]).expect("read input");
            match oc_image::decode(&data) {
                Ok(img) => {
                    let mut out = Vec::with_capacity(8 + img.rgba.len());
                    out.extend_from_slice(&(img.width as u32).to_le_bytes());
                    out.extend_from_slice(&(img.height as u32).to_le_bytes());
                    out.extend_from_slice(&img.rgba);
                    fs::write(&args[3], out).expect("write output");
                    eprintln!("ok {}x{} alpha={}", img.width, img.height, img.has_alpha);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            }
        }
        Some("zlib") => {
            let data = fs::read(&args[2]).expect("read input");
            match oc_image::inflate::zlib_decode(&data) {
                Ok(out) => fs::write(&args[3], &out).expect("write output"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(2);
                }
            }
        }
        Some("png") => {
            let w: usize = args[2].parse().unwrap();
            let h: usize = args[3].parse().unwrap();
            let rgba = fs::read(&args[4]).expect("read rgba");
            fs::write(&args[5], oc_image::encode_png_rgba(w, h, &rgba)).expect("write png");
        }
        Some("jpeg") => {
            let w: usize = args[2].parse().unwrap();
            let h: usize = args[3].parse().unwrap();
            let q: u8 = args[4].parse().unwrap();
            let rgba = fs::read(&args[5]).expect("read rgba");
            fs::write(&args[6], oc_image::encode_jpeg_rgba(w, h, &rgba, q)).expect("write jpeg");
        }
        _ => {
            eprintln!("usage: decode <in> <out> | png <w> <h> <rgba> <out> | jpeg <w> <h> <q> <rgba> <out>");
            std::process::exit(1);
        }
    }
}
