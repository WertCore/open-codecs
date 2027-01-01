//! Damages files with sound, in every container that `ocaudio` reads packet by
//! packet, and plays them; see `oc-fuzz` for the options. Files of Apple Lossless
//! in CAF are the default, others are arguments.
//!
//! In place of the number of threads, the second run reads the file in small
//! pieces. Both check that the output has the length that was said, and that
//! neither it nor the memory is out of proportion to the file.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hash::Hasher;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use oc_fuzz::{Outcome, Random};

struct Counted;
static NOW: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size(), Relaxed) + layout.size();
        MOST.fetch_max(now, Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), Relaxed);
        System.dealloc(at, layout)
    }
}

#[global_allocator]
static COUNTED: Counted = Counted;

/// The most memory and output for each byte of a file seen so far, in thousandths.
static MEMORY: AtomicUsize = AtomicUsize::new(0);
static OUTPUT: AtomicUsize = AtomicUsize::new(0);

/// The tables of the AAC decoder, which the first stream makes.
const TABLES: usize = 6 << 20;

/// Gives no more than some bytes at once.
struct Pieces(Cursor<Vec<u8>>, usize);

impl Read for Pieces {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let size = buffer.len().min(self.1);
        self.0.read(&mut buffer[..size])
    }
}

impl Seek for Pieces {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.0.seek(to)
    }
}

fn damage(file: &[u8], random: &mut Random) -> Vec<u8> {
    let mut file = file.to_vec();
    for _ in 0..random.below(5) {
        // Headers are at the start, at the end, and after a name.
        let len = file.len();
        let at = match random.below(4) {
            0 => random.below(len.min(1000)),
            1 => len - 1 - random.below(len.min(4000)),
            2 => {
                let from = random.below(len);
                let name = file[from..]
                    .windows(4)
                    .position(|name| name.iter().all(u8::is_ascii_lowercase));
                from + name.unwrap_or(0)
            }
            _ => random.below(len),
        };
        match random.below(6) {
            0 | 1 => random.hit(&mut file[at..], 24),
            2 => {
                let value = random.pick(&[0, 1, 2, 8, 0x7FFF_FFFF, 0x8000_0000, u32::MAX, 1 << 20]);
                let end = len.min(at + 4);
                file[at..end].copy_from_slice(&u32::to_be_bytes(value)[..end - at]);
            }
            3 => {
                let end = len.min(at + random.below(2000));
                file.drain(at..end);
            }
            4 => {
                let end = len.min(at + random.below(2000));
                let again = file[at..end].to_vec();
                let to = random.below(len);
                file.splice(to..to, again);
            }
            _ => file.truncate(at),
        }
        if file.is_empty() {
            break;
        }
    }
    file
}

fn decode(file: &[u8], threads: usize) -> Outcome {
    let mut outcome = Outcome::default();
    let piece = if threads == 1 {
        usize::MAX
    } else {
        7 * threads
    };
    let source = Pieces(Cursor::new(file.to_vec()), piece);
    let path = std::env::temp_dir().join(format!("fuzz_sound_{}.wav", std::process::id()));
    let before = NOW.load(Relaxed);
    MOST.store(before, Relaxed);
    let result = match oc_cli::sound::open(Box::new(source)) {
        Ok(None) => Err("nothing for this reader".to_string()),
        Ok(Some(mut track)) => {
            // Some are not played from the start.
            if file.len() % 3 == 0 {
                track.cut(file.len() as u64 * 7 % 20_000, None);
            }
            track.write(&path, false).map(|played| (played, track))
        }
        Err(error) => Err(error),
    };
    let memory = MOST.load(Relaxed) - before;
    MEMORY.fetch_max(memory * 1000 / (file.len() + 100_000), Relaxed);
    assert!(memory <= 100 * file.len() + TABLES, "{memory} bytes");
    match result {
        Ok((played, track)) => {
            let output = std::fs::read(&path).expect("the output");
            std::fs::remove_file(&path).expect("remove the output");
            OUTPUT.fetch_max(output.len() * 1000 / (file.len() + 10_000), Relaxed);
            let frames = |output: &[u8]| {
                let wave = oc_wav::Index::open(&mut Cursor::new(output)).expect("a WAVE file");
                let frame = wave.format.bytes() * wave.channels as usize;
                // FLAC frames can have others than the container says.
                let same = wave.channels as usize == track.channels;
                assert!(same || track.codec.name().starts_with("FLAC"));
                assert_eq!(wave.data.1 % frame as u64, 0);
                wave.data.1 / frame as u64
            };
            let mut all = frames(&output);
            // Other formats have files of their own.
            for number in 2..=played.parts {
                let part = oc_cli::sound::part_path(&path, number);
                all += frames(&std::fs::read(&part).expect("a part of the output"));
                std::fs::remove_file(&part).expect("remove a part of the output");
            }
            assert_eq!(all, played.frames);
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            hasher.write(&output);
            outcome.pictures.push(hasher.finish());
            outcome.errors.extend(played.first_error.clone());
            outcome.errors.push(format!("{played:?}"));
        }
        Err(error) => {
            // Other formats have files of their own.
            for number in 2.. {
                let part = oc_cli::sound::part_path(&path, number);
                if std::fs::remove_file(part).is_err() {
                    break;
                }
            }
            // There is a file if there was sound before the error, and it is whole.
            if let Ok(output) = std::fs::read(&path) {
                std::fs::remove_file(&path).expect("remove the output");
                let wave = oc_wav::Index::open(&mut Cursor::new(&output)).expect("a WAVE file");
                assert!(wave.data.1 > 0 && !wave.cut, "{error}");
            }
            outcome.errors.push(error);
        }
    }
    outcome
}

fn main() {
    std::thread::spawn(|| loop {
        std::thread::sleep(std::time::Duration::from_secs(10));
        let per_byte = |most: &AtomicUsize| most.load(Relaxed) as f64 / 1000.0;
        eprintln!(
            "most for each byte: memory {}, output {}",
            per_byte(&MEMORY),
            per_byte(&OUTPUT)
        );
    });
    let krate = concat!(env!("CARGO_MANIFEST_DIR"), "/../oc-alac");
    oc_fuzz::run(krate, "sound", damage, decode);
}
