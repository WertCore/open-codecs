//! Feeds a decoder streams with crafted damage, and checks that it never
//! panics or hangs and that the result does not depend on the thread count.
//!
//! Only the `fuzz` examples of the codecs use this:
//! `cargo run --release -p oc-hevc --example fuzz_hevc -- [seconds] [seed]
//! [stream...]`, by default 20 seconds, seed 1 and the streams in `tests/data`.
//! To find arithmetic that overflows, set `CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS`
//! to `true`. Streams that fail are written to the current directory.

use std::panic::{catch_unwind, set_hook, RefUnwindSafe};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub mod nal;

const HANG: Duration = Duration::from_secs(60);

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Random {
        Random(seed << 1 | 1)
    }

    pub fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// Changes one bit of the first `within` bytes, or one byte. There is
    /// nothing to change in an empty stream.
    pub fn hit(&mut self, data: &mut [u8], within: usize) {
        if data.is_empty() || within == 0 {
            return;
        }
        let at = self.below(data.len().min(within));
        match self.below(2) {
            0 => data[at] ^= 1 << self.below(8),
            _ => data[at] = self.below(256) as u8,
        }
    }
}

/// What a decoder makes of a stream. Two of these have to be equal whatever
/// the number of threads.
#[derive(Default, PartialEq)]
pub struct Outcome {
    /// Hashes of the pictures in order.
    pub pictures: Vec<u64>,
    pub errors: Vec<String>,
}

/// Mixes samples into the hash of a picture.
pub fn hash(hash: u64, samples: impl IntoIterator<Item = u16>) -> u64 {
    let mix = |hash: u64, sample| (hash ^ sample as u64).wrapping_mul(0x100_0000_01b3);
    samples.into_iter().fold(hash, mix)
}

/// The `main` of an example. `krate` is the directory of the codec's crate and
/// `extension` that of the files to write, `damage` changes a stream, and
/// `decode` takes a stream and the number of threads.
pub fn run(
    krate: &str,
    extension: &str,
    damage: impl Fn(&[u8], &mut Random) -> Vec<u8>,
    decode: impl Fn(&[u8], usize) -> Outcome + RefUnwindSafe,
) {
    let mut args = std::env::args().skip(1);
    let mut number = |default| {
        args.next()
            .map_or(default, |arg| arg.parse().expect("a number"))
    };
    let (seconds, seed) = (number(20), number(1));
    let mut files: Vec<_> = args.map(PathBuf::from).collect();
    if files.is_empty() {
        let entries = std::fs::read_dir(format!("{krate}/tests/data")).expect("the test streams");
        files = entries.map(|entry| entry.expect("a file").path()).collect();
        files.sort();
    }
    let read = |file: &PathBuf| {
        std::fs::read(file).unwrap_or_else(|error| panic!("{}: {error}", file.display()))
    };
    let streams: Vec<Vec<u8>> = files.iter().map(read).collect();

    // Decoders report a panic of their threads as an error, so count them.
    let (panicked, panics) = mpsc::channel();
    set_hook(Box::new(move |info| {
        eprintln!("{info}");
        let _ = panicked.send(());
    }));
    // Ends the program when a stream takes too long, and leaves the stream.
    let (alive, beats) = mpsc::channel::<Vec<u8>>();
    let hung = format!("fuzz_{seed}_hang.{extension}");
    std::thread::spawn(move || {
        let mut stream = Vec::new();
        loop {
            match beats.recv_timeout(HANG) {
                Ok(next) => stream = next,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
                Err(mpsc::RecvTimeoutError::Timeout) => break,
            }
        }
        eprintln!("a stream took more than {HANG:?}: {hung}");
        std::fs::write(hung, stream).expect("write the stream");
        std::process::exit(1);
    });

    let mut random = Random::new(seed);
    let (mut runs, mut pictures, mut errors, mut failures) = (0u64, 0, 0, 0);
    let start = Instant::now();
    while start.elapsed().as_secs() < seconds {
        let stream = damage(&streams[random.below(streams.len())], &mut random);
        let threads = random.pick(&[2, 3, 8]);
        let _ = alive.send(stream.clone());
        let one = catch_unwind(|| decode(&stream, 1));
        let more = catch_unwind(|| decode(&stream, threads));
        let panicked = panics.try_iter().count() > 0;
        let same = matches!((&one, &more), (Ok(one), Ok(more)) if one == more);
        if panicked || !same {
            let what = if panicked { "panic" } else { "differs" };
            let name = format!("fuzz_{seed}_{runs}.{extension}");
            eprintln!("{what} with 1 or {threads} threads: {name}");
            std::fs::write(name, &stream).expect("write the stream");
            failures += 1;
        }
        if let Ok(one) = &one {
            pictures += one.pictures.len();
            errors += one.errors.len();
        }
        runs += 1;
    }
    println!("{runs} streams, {pictures} pictures, {errors} errors, {failures} failures");
    std::process::exit((failures > 0) as i32);
}
