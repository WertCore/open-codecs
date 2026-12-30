//! Decode a low-overhead AV1 stream to a raw YUV file (all shown frames).
//!
//! Usage: `cargo run -p oc-av1 --example decode -- <file.obu> <out.yuv>`

use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(path), Some(out)) = (args.next(), args.next()) else {
        eprintln!("usage: decode <file.obu> <out.yuv>");
        std::process::exit(2);
    };
    if let Err(error) = run(&path, &out) {
        eprintln!("{path}: {error}");
        std::process::exit(1);
    }
}

fn run(path: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut decoder = oc_av1::Decoder::new();
    let mut frames = 0;
    for obu in oc_av1::obu::parse_obus(&data)? {
        if let Some(shown) = decoder.decode_obu(&obu)? {
            write(&mut out, &shown)?;
            frames += 1;
        }
    }
    if let Some(shown) = decoder.flush() {
        write(&mut out, &shown)?;
        frames += 1;
    }
    out.flush()?;
    println!("{frames} frame(s)");
    Ok(())
}

/// Planar output: bytes for 8-bit video, little-endian words above that.
fn write(out: &mut impl Write, shown: &oc_av1::Shown) -> std::io::Result<()> {
    for plane in &shown.picture.planes[..shown.color.num_planes] {
        let bytes: Vec<u8> = if shown.color.bit_depth == 8 {
            plane.iter().map(|&v| v as u8).collect()
        } else {
            plane.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        out.write_all(&bytes)?;
    }
    Ok(())
}
