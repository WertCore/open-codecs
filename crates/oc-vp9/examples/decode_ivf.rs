//! Decode an IVF file to raw YUV (shown frames in display order).
//!
//! Usage: `cargo run -p oc-vp9 --example decode_ivf -- <in.ivf> <out.yuv>`

use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: decode_ivf <in.ivf> <out.yuv>");
    let out_path = args.next().expect("usage: decode_ivf <in.ivf> <out.yuv>");
    let data = std::fs::read(&path).expect("read input");
    if data.len() < 32 || &data[0..4] != b"DKIF" {
        eprintln!("{path}: not an IVF file");
        std::process::exit(2);
    }
    let mut state = oc_vp9::DecoderState::new();
    let mut out: Vec<u8> = Vec::new();
    let mut pos = 32usize;
    let mut index = 0usize;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
        pos += 12;
        if pos + size > data.len() {
            eprintln!("frame {index}: truncated");
            std::process::exit(1);
        }
        let frame = &data[pos..pos + size];
        match state.decode_frame(frame) {
            Ok(Some(img)) => {
                emit(&mut out, &img);
                println!(
                    "frame{index}: decoded {}x{}",
                    img.width, img.height
                );
            }
            Ok(None) => println!("frame{index}: hidden reference frame"),
            Err(e) => {
                eprintln!("frame{index}: decode error: {e}");
                std::process::exit(1);
            }
        }
        pos += size;
        index += 1;
    }
    std::fs::write(&out_path, &out).expect("write output");
    let _ = std::io::stdout().flush();
    println!("wrote {} bytes -> {}", out.len(), out_path);
}

fn emit(buf: &mut Vec<u8>, img: &oc_vp9::Decoded) {
    let subx = usize::from(img.subsampling_x);
    let suby = usize::from(img.subsampling_y);
    let dims = [
        (img.width as usize, img.height as usize),
        (
            (img.width as usize + (1 << subx) - 1) >> subx,
            (img.height as usize + (1 << suby) - 1) >> suby,
        ),
        (
            (img.width as usize + (1 << subx) - 1) >> subx,
            (img.height as usize + (1 << suby) - 1) >> suby,
        ),
    ];
    for (plane, data) in img.planes.iter().enumerate() {
        let (pw, ph) = dims[plane];
        if img.bit_depth <= 8 {
            buf.extend(data[..pw * ph].iter().map(|&v| v as u8));
        } else {
            for &v in &data[..pw * ph] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}
