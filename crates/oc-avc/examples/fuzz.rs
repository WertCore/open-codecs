//! Feeds the decoder streams with crafted damage, and checks that it never
//! panics or hangs and that the result does not depend on the thread count.
//!
//! Usage: `cargo run --release -p oc-avc --example fuzz -- [seconds] [seed]
//! [stream...]`, by default 20 seconds, seed 1 and the streams in `tests/data`.
//! To find arithmetic that overflows, set `CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS`
//! to `true`. Streams that fail are written to the current directory.
//!
//! Damage goes mostly to parameter sets and slice headers: long Exp-Golomb
//! codes in place of a few bits, single bits, and single bytes.

use std::panic::{catch_unwind, set_hook};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use oc_avc::bitreader::ebsp_to_rbsp;
use oc_avc::nal::split_annex_b;
use oc_avc::{Decoder, Picture};

/// Only a few NAL units of each stream, for more streams per second.
const UNITS: usize = 40;
const HANG: Duration = Duration::from_secs(60);

type Stream = Vec<Vec<u8>>;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// Puts emulation prevention bytes back (7.4.1).
fn escape(rbsp: &[u8]) -> Vec<u8> {
    let (mut out, mut zeros) = (Vec::with_capacity(rbsp.len()), 0);
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

/// Replaces up to eleven bits near the start of a unit by an Exp-Golomb code
/// with many leading zeros.
fn splice(unit: &[u8], random: &mut Random) -> Vec<u8> {
    let rbsp = ebsp_to_rbsp(&unit[1..]);
    let mut bits: Vec<u8> = rbsp
        .iter()
        .flat_map(|byte| (0..8).rev().map(move |i| byte >> i & 1))
        .collect();
    let at = random.below(bits.len().clamp(1, 160));
    let zeros = random.pick(&[31, 30, 16, 15, 12, 9, 8, 5]);
    let mut code = vec![0; zeros];
    code.push(1);
    code.extend((0..zeros).map(|_| (random.below(4) != 0) as u8));
    let end = (at + random.below(12)).min(bits.len());
    bits.splice(at..end, code);
    let byte = |bits: &[u8]| {
        let bit = |(i, bit): (usize, &u8)| bit << (7 - i);
        bits.iter().enumerate().map(bit).sum::<u8>()
    };
    let rbsp: Vec<u8> = bits.chunks(8).map(byte).collect();
    let mut out = vec![unit[0]];
    out.extend(escape(&rbsp));
    out
}

fn damage(stream: &mut Stream, random: &mut Random) {
    let kind = |unit: &Vec<u8>| unit[0] & 31;
    for _ in 0..1 + random.below(3) {
        let units: Vec<usize> = (0..stream.len())
            .filter(|&i| stream[i].len() > 3 && matches!(kind(&stream[i]), 1 | 5 | 7 | 8))
            .collect();
        let sets: Vec<usize> = units
            .iter()
            .copied()
            .filter(|&i| kind(&stream[i]) >= 7)
            .collect();
        if units.is_empty() {
            return;
        }
        let unit = if random.below(2) == 0 && !sets.is_empty() {
            random.pick(&sets)
        } else {
            random.pick(&units)
        };
        let unit = &mut stream[unit];
        let last = unit.len() - 1;
        match random.below(4) {
            0 | 1 => *unit = splice(unit, random),
            2 => unit[1 + random.below(last)] ^= 1 << random.below(8),
            _ => unit[1 + random.below(last.min(24))] = random.below(256) as u8,
        }
    }
}

/// Hashes of the pictures in order, and the errors. Those of headers come at
/// once and those of pictures with their picture, so their order may differ.
fn decode(stream: &Stream, threads: usize) -> (Vec<u64>, Vec<String>) {
    let mut decoder = Decoder::with_threads(threads);
    let (mut pictures, mut errors) = (Vec::new(), Vec::new());
    let mut take = |result: oc_avc::Result<Picture>| match result {
        Ok(picture) => {
            let mut hash = picture.poc as u64;
            for plane in [&picture.y, &picture.u, &picture.v] {
                for &sample in plane.data.iter() {
                    hash = (hash ^ sample as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
            pictures.push(hash);
        }
        Err(error) => errors.push(error.to_string()),
    };
    for unit in stream {
        if let Some(result) = decoder.decode_nal(unit).transpose() {
            take(result);
        }
    }
    decoder.flush().into_iter().for_each(&mut take);
    errors.sort();
    (pictures, errors)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut number = |default| {
        args.next()
            .map_or(default, |arg| arg.parse().expect("a number"))
    };
    let (seconds, seed) = (number(20), number(1));
    let mut files: Vec<_> = args.map(std::path::PathBuf::from).collect();
    if files.is_empty() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
        let entries = std::fs::read_dir(data).expect("the test streams");
        files = entries.map(|entry| entry.expect("a file").path()).collect();
        files.sort();
    }
    let streams: Vec<Stream> = files
        .iter()
        .map(|file| {
            let data = std::fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            let units = split_annex_b(&data);
            units.iter().take(UNITS).map(|unit| unit.to_vec()).collect()
        })
        .collect();

    // The decoder reports a panic of its threads as an error, so count them.
    let (panicked, panics) = mpsc::channel();
    set_hook(Box::new(move |info| {
        eprintln!("{info}");
        let _ = panicked.send(());
    }));
    // Ends the program when a stream takes too long.
    let (alive, beats) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let mut done = 0u64;
        while beats.recv_timeout(HANG).is_ok() {
            done += 1;
        }
        eprintln!("stream {done} of seed {seed} took more than {HANG:?}");
        std::process::exit(1);
    });

    let mut random = Random(seed << 1 | 1);
    let (mut runs, mut pictures, mut errors, mut failures) = (0u64, 0, 0, 0);
    let start = Instant::now();
    while start.elapsed().as_secs() < seconds {
        let mut stream = streams[random.below(streams.len())].clone();
        damage(&mut stream, &mut random);
        let threads = random.pick(&[2, 3, 8]);
        let save = |name: String| {
            let data: Vec<u8> = stream
                .iter()
                .flat_map(|unit| [&[0, 0, 0, 1], &unit[..]].concat())
                .collect();
            std::fs::write(name, data).expect("write the stream");
        };
        let one = catch_unwind(|| decode(&stream, 1));
        let more = catch_unwind(|| decode(&stream, threads));
        let panicked = panics.try_iter().count() > 0;
        let same = matches!((&one, &more), (Ok(one), Ok(more)) if one == more);
        if panicked || !same {
            let what = if panicked { "panic" } else { "differs" };
            eprintln!("{what} with 1 or {threads} threads: fuzz_{seed}_{runs}.264");
            save(format!("fuzz_{seed}_{runs}.264"));
            failures += 1;
        }
        if let Ok(one) = &one {
            pictures += one.0.len();
            errors += one.1.len();
        }
        runs += 1;
        let _ = alive.send(());
    }
    println!("{runs} streams, {pictures} pictures, {errors} errors, {failures} failures");
    std::process::exit((failures > 0) as i32);
}
