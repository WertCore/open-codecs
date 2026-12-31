//! Decode an IVF file to raw YUV (shown frames in display order).
//!
//! Usage: `cargo run --release -p oc-vp8 --example decode_ivf --
//! <in.ivf> [<out.yuv>] [--threads N] [--scalar]`
//!
//! Without an output it only decodes, for timing. A packet with an error is
//! reported and left out.

use std::io::{BufWriter, Write};

use oc_vp8::{DecoderState, Picture};

fn main() {
    let mut files = Vec::new();
    let (mut threads, mut scalar) = (1, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => threads = args.next().and_then(|n| n.parse().ok()).expect("a number"),
            "--scalar" => scalar = true,
            _ => files.push(arg),
        }
    }
    let data = std::fs::read(files.first().expect("an IVF file")).expect("read input");
    assert!(data.len() >= 32 && data.starts_with(b"DKIF"), "not an IVF file");
    let mut out = files
        .get(1)
        .map(|path| BufWriter::new(std::fs::File::create(path).expect("create output")));
    let mut state = DecoderState::with_threads(threads);
    if scalar {
        state.set_scalar();
    }
    let (mut pictures, mut errors) = (0, 0);
    let mut take = |result: oc_vp8::Result<Picture>| match result {
        Ok(picture) => {
            pictures += 1;
            if let Some(out) = &mut out {
                write(out, &picture).expect("write output");
            }
        }
        Err(error) => {
            errors += 1;
            eprintln!("decode error: {error}");
        }
    };
    let mut rest = &data[32..];
    while rest.len() >= 12 {
        let size = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
        let packet = &rest[12..];
        let packet = &packet[..size.min(packet.len())];
        rest = &rest[12 + packet.len()..];
        if let Some(result) = state.decode_packet(packet).transpose() {
            take(result);
        }
    }
    state.flush().into_iter().for_each(&mut take);
    println!("{pictures} pictures, {errors} errors");
}

fn write(out: &mut impl Write, picture: &Picture) -> std::io::Result<()> {
    for plane in 0..3 {
        let (width, height) = picture.plane_size(plane);
        for row in picture.samples(plane).chunks(picture.stride(plane)).take(height) {
            out.write_all(&row[..width])?;
        }
    }
    Ok(())
}
