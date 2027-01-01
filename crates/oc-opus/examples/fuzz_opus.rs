//! Decodes damaged packets, headers and Ogg files, to see that nothing panics, goes
//! on for ever or takes more memory than it should.
//!
//! `fuzz_opus <file.opus|testvector.bit>... [--rounds N] [--seed N]`

use std::time::Instant;

use oc_opus::{is_head, samples, AccessUnit, Decoder, Head, Packet, StreamDecoder};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit.max(1) as u64) as usize
    }
}

/// The packets of an Ogg file or a test vector.
fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut all = Vec::new();
    if data.starts_with(b"OggS") {
        let mut rest = data;
        let mut open = Vec::new();
        while rest.len() > 27 {
            let (head, after) = rest.split_at(27);
            let (segments, mut body) = after.split_at(usize::from(head[26]).min(after.len()));
            for &size in segments {
                let (part, next) = body.split_at(usize::from(size).min(body.len()));
                open.extend_from_slice(part);
                body = next;
                if size < 255 {
                    all.push(std::mem::take(&mut open));
                }
            }
            rest = body;
        }
        return all;
    }
    let mut rest = data;
    while rest.len() > 8 {
        let size = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
        let end = (8 + size).min(rest.len());
        all.push(rest[8..end].to_vec());
        rest = &rest[end..];
    }
    all
}

fn damage(random: &mut Random, data: &mut Vec<u8>) {
    for _ in 0..random.below(4) {
        if data.is_empty() {
            return;
        }
        let at = random.below(data.len());
        match random.below(7) {
            0 => data[at] = random.next() as u8,
            1 => data[at] ^= 1 << random.below(8),
            2 => data.truncate(at),
            3 => data.extend((0..random.below(40)).map(|n| n as u8)),
            4 => drop(data.remove(at)),
            5 => data[at..].fill(0xFF),
            // Another mode, and the same bytes.
            _ => data[0] = random.next() as u8,
        }
    }
}

fn check(out: &[f32]) {
    // Loud numbers are damage too, but never ones that are none.
    assert!(out.iter().all(|sample| sample.is_finite()));
}

fn main() {
    let (mut files, mut rounds, mut seed) = (Vec::new(), 200_000, 1);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || args.next().and_then(|n| n.parse().ok()).expect("a number");
        match &arg[..] {
            "--rounds" => rounds = number(),
            "--seed" => seed = number(),
            _ => files.push(std::fs::read(arg).expect("a file")),
        }
    }
    let corpus: Vec<Vec<u8>> = files.iter().flat_map(|file| packets(file)).collect();
    assert!(!corpus.is_empty(), "no packets");
    let heads: Vec<&Vec<u8>> = corpus.iter().filter(|packet| is_head(packet)).collect();
    let mut random = Random(seed.max(1));
    let mut decoders = [StreamDecoder::new(1), StreamDecoder::new(2)];
    let mut many: Option<Decoder> = None;
    let (mut out, mut decoded, mut slowest) = (Vec::new(), 0u64, 0.0f64);
    let mut at = 0;
    for round in 0..rounds {
        if random.below(30) == 0 {
            at = random.below(corpus.len());
        }
        at = (at + 1) % corpus.len();
        let mut packet = corpus[at].clone();
        damage(&mut random, &mut packet);

        let start = Instant::now();
        out.clear();
        let decoder = &mut decoders[random.below(2)];
        let channels = decoder.channels();
        match random.below(20) {
            0 => decoder.conceal(random.below(6000), &mut out),
            1 => decoder.recover(random.below(6000), &packet, &mut out),
            2 => decoder.reset(),
            3 => decoder.set_phase_inversion(random.below(2) == 0),
            _ => {
                let found = Packet::parse(&packet).map(|packet| packet.samples());
                let result = decoder.decode(&packet, &mut out);
                assert_eq!(result, found);
                if let Ok(count) = result {
                    assert_eq!(out.len(), count * channels);
                    assert_eq!(samples(&packet), Some(count));
                    decoded += 1;
                }
            }
        }
        check(&out);

        if let (0, false) = (random.below(300), heads.is_empty()) {
            let mut head = heads[random.below(heads.len())].clone();
            damage(&mut random, &mut head);
            // Any mapping, mostly of few streams.
            if random.below(2) == 0 && head.len() >= 19 {
                head.truncate(19);
                head[18] = [1, 2, 3, 255][random.below(4)];
                head[9] = 1 + random.below(9) as u8;
                head.extend((0..60).map(|_| random.below(5) as u8));
            }
            let _ = Head::parse_box(&head);
            let _ = Head::parse_descriptors(&head);
            if let Ok(head) = Head::parse(&head) {
                many = Some(Decoder::new(head));
            }
        }
        if let Some(many) = &mut many {
            out.clear();
            let count = match random.below(10) {
                0 => many.recover(random.below(9000), &packet, &mut out),
                _ => many.decode(&packet, &mut out).unwrap_or(0),
            };
            assert_eq!(out.len(), count * many.head().channels);
            check(&out);
        }
        let mut rest = &packet[..];
        while let (false, Ok((unit, after))) = (rest.is_empty(), AccessUnit::parse(rest)) {
            assert!(after.len() < rest.len() && unit.packet.len() <= rest.len());
            rest = after;
        }
        slowest = slowest.max(start.elapsed().as_secs_f64());
        if round % 100_000 == 99_999 {
            println!("{} rounds", round + 1);
        }
    }
    println!(
        "{rounds} rounds, {decoded} packets decoded, slowest {:.1} ms",
        slowest * 1e3
    );
}
