//! Times the decoder alone: `opus_speed <testvector.bit|file.opus>... `, each in a
//! number of rounds, of which the fastest counts.

use std::time::Instant;

use oc_opus::{is_head, StreamDecoder};

fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut all = Vec::new();
    let mut rest = data;
    if data.starts_with(b"OggS") {
        let mut open = Vec::new();
        while rest.len() >= 27 {
            let (segments, mut body) = rest[27..].split_at(usize::from(rest[26]));
            for &size in segments {
                let (part, next) = body.split_at(usize::from(size));
                open.extend_from_slice(part);
                body = next;
                if size < 255 {
                    all.push(std::mem::take(&mut open));
                }
            }
            rest = body;
        }
        return all.split_off(2 * all.first().is_some_and(|first| is_head(first)) as usize);
    }
    while rest.len() >= 8 {
        let size = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
        all.push(rest[8..8 + size].to_vec());
        rest = &rest[8 + size..];
    }
    all
}

fn main() {
    for path in std::env::args().skip(1) {
        let packets = packets(&std::fs::read(&path).expect("a file"));
        let mut fastest = f64::INFINITY;
        let mut samples = 0;
        for _ in 0..15 {
            let mut decoder = StreamDecoder::new(2);
            let mut out = Vec::with_capacity(2 * oc_opus::MOST_SAMPLES);
            samples = 0;
            let start = Instant::now();
            for packet in &packets {
                out.clear();
                samples += decoder.decode(packet, &mut out).unwrap_or(0);
            }
            fastest = fastest.min(start.elapsed().as_secs_f64());
        }
        let length = samples as f64 / 48_000.0;
        println!(
            "{path}: {length:.1} s of sound in {:.1} ms, {:.0} times as fast",
            fastest * 1e3,
            length / fastest
        );
    }
}
