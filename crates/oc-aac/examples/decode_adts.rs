use std::env;
use std::fs;

use oc_aac::{AdtsReader, Decoder};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: decode_adts <input.aac> <output.f32>");
        std::process::exit(2);
    }
    let data = fs::read(&args[1]).expect("read input");
    let mut reader = AdtsReader::new(&data);
    let mut decoder: Option<Decoder> = None;
    let mut pcm: Vec<f32> = Vec::new();
    let mut frames = 0usize;
    while let Some(frame) = reader.next_frame() {
        let (payload, header) = frame.expect("frame");
        let dec = decoder.get_or_insert_with(|| Decoder::new(header.config).expect("decoder"));
        dec.decode_frame(payload, &mut pcm).expect("decode");
        frames += 1;
    }
    let mut out = Vec::with_capacity(pcm.len() * 4);
    for s in &pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(&args[2], out).expect("write output");
    eprintln!("frames={frames} samples={}", pcm.len());
}
