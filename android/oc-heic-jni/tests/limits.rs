//! Damaged files must not take much memory or time, whatever sizes they claim.
//!
//! This is a test program of its own, as it counts the memory of all threads. It
//! makes `OC_DAMAGED_FILES` files (200 by default) from each example.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Cursor, Write};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use oc_heic_jni::export::{export_video, keeps_sound};
use oc_heic_jni::video_edit::RenderConfig;
use oc_heic_jni::{decode_heif_capped, decode_heif_hdr, decode_image_hdr, motion, playback::PlaybackHandle};

/// Eight bytes for each pixel of the largest picture.
const BUDGET: usize = 8 * oc_media::MAX_PICTURE_PIXELS;
const TIME: Duration = Duration::from_secs(15);

struct Counting;

#[global_allocator]
static ALLOCATOR: Counting = Counting;
static USED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// Number of the file at work, for the message.
static FILE: AtomicUsize = AtomicUsize::new(0);

fn count(size: usize) {
    let used = USED.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(used, Relaxed);
    if used > BUDGET {
        // Nothing may be allocated here, not even for a message.
        let mut digits = *b"file 000000 takes too much memory\n";
        let mut number = FILE.load(Relaxed);
        for digit in digits[5..11].iter_mut().rev() {
            *digit = b'0' + (number % 10) as u8;
            number /= 10;
        }
        let _ = std::io::stderr().write_all(&digits);
        std::process::abort();
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        System.alloc_zeroed(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size);
        USED.fetch_sub(layout.size(), Relaxed);
        System.realloc(ptr, layout, size)
    }
}

/// Tests take turns, as each counts the memory of all.
static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % limit.max(1)
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// Where the structure of a file is: after the names of boxes and chunks, and
/// after JPEG markers.
fn structure(file: &[u8]) -> Vec<usize> {
    let name = |w: &[u8]| w.iter().all(|b| b.is_ascii_alphanumeric() || *b == b' ');
    let marker = |w: &[u8]| w[0] == 0xFF && !matches!(w[1], 0 | 0xD0..=0xD7 | 0xFF);
    (0..file.len().saturating_sub(4)).filter(|&at| name(&file[at..at + 4]) || marker(&file[at..at + 4])).collect()
}

/// One to four changes, mostly of numbers near the names of parts.
fn damage(good: &[u8], places: &[usize], random: &mut Random) -> Vec<u8> {
    const NUMBERS: [u64; 14] =
        [0, 1, 2, 7, 64, 255, 1024, 16384, 0x7FFF, 0xFFFF, 1 << 20, 1 << 28, 0x7FFF_FFFF, 0xFFFF_FFFF];
    let mut file = good.to_vec();
    for _ in 0..1 + random.below(4) {
        if file.len() < 16 {
            break;
        }
        let at = match random.below(4) {
            0 => random.below(file.len()),
            1 => random.below(file.len().min(64)),
            _ if places.is_empty() => random.below(file.len()),
            // The size is in front of a name, and the fields follow it.
            _ => (random.pick(places) + random.below(40)).saturating_sub(4),
        }
        .min(file.len() - 9);
        match random.below(10) {
            0 => file[at] = random.below(256) as u8,
            1 => file[at] ^= 1 << random.below(8),
            2 | 3 => file[at..at + 2].copy_from_slice(&(random.pick(&NUMBERS) as u16).to_be_bytes()),
            4 | 5 => file[at..at + 4].copy_from_slice(&(random.pick(&NUMBERS) as u32).to_be_bytes()),
            6 => file[at..at + 2].copy_from_slice(&(random.pick(&NUMBERS) as u16).to_le_bytes()),
            7 => file[at..at + 4].copy_from_slice(&(random.pick(&NUMBERS) as u32).to_le_bytes()),
            8 => {
                let end = (at + random.below(64)).min(file.len());
                let part = file[at..end].to_vec();
                match random.below(3) {
                    0 => drop(file.splice(at..at, part.repeat(1 + random.below(20)))),
                    1 => drop(file.drain(at..end)),
                    _ => {
                        let to = random.below(file.len() - part.len());
                        file[to..to + part.len()].copy_from_slice(&part);
                    }
                }
            }
            _ => file.truncate(at.max(16)),
        }
    }
    file
}

/// PNG files with a wrong checksum would not get far.
fn repair_png(file: &mut [u8]) {
    let crc = |data: &[u8]| {
        !data.iter().fold(!0u32, |crc, &b| (0..8).fold(crc ^ b as u32, |c, _| c >> 1 ^ (0xEDB8_8320 & (c & 1).wrapping_neg())))
    };
    let mut at = 8;
    while let Some(size) = file.get(at..at + 4).map(|b| u32::from_be_bytes(b.try_into().unwrap()) as usize) {
        let Some(end) = (at + 8).checked_add(size).filter(|&end| end + 4 <= file.len()) else { break };
        let sum = crc(&file[at + 4..end]);
        file[end..end + 4].copy_from_slice(&sum.to_be_bytes());
        at = end + 4;
    }
}

fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    [&(payload.len() as u32 + 8).to_be_bytes()[..], kind, payload].concat()
}

/// A HEIF file with an uncompressed RGB image of 16 x 8, alone or as the two tiles
/// of a grid, and maybe with the samples in a zlib stream.
fn uncompressed(grid: bool, zlib: bool) -> Vec<u8> {
    let samples: Vec<u8> = (0..16 * 8 * 3).map(|v| v as u8).collect();
    let data = match zlib {
        false => samples,
        true => {
            let size = samples.len() as u16;
            [&[0x78, 1, 1][..], &size.to_le_bytes(), &(!size).to_le_bytes(), &samples, &[0; 4]].concat()
        }
    };
    let layout = [0, 0, 0, 1, 0, 32, 0, 8];
    let build = |start: u32| {
        let entry = |id: u8, kind: &[u8; 4]| boxed(b"infe", &[&[2, 0, 0, 0, 0, id, 0, 0][..], kind, &[0]].concat());
        let place = |id: u8, at: u32, size: usize| {
            [&[0, id, 0, 0, 0, 1][..], &at.to_be_bytes(), &(size as u32).to_be_bytes()].concat()
        };
        let count = if grid { 2 } else { 1 };
        let mut entries = vec![0, 0, 0, 0, 0, count];
        entries.extend(entry(1, b"unci"));
        let mut places = vec![0, 0, 0, 0, 0x44, 0, 0, count];
        places.extend(place(1, start, data.len()));
        if grid {
            entries.extend(entry(2, b"grid"));
            places.extend(place(2, start + data.len() as u32, layout.len()));
        }
        let mut config = vec![0; 8];
        config.extend(3u32.to_be_bytes());
        for index in 0..3 {
            config.extend([0, index, 7, 0, 0]);
        }
        config.extend([0, 1, 0, 0]);
        config.extend([0; 20]);
        let size = |w: u32| boxed(b"ispe", &[&[0; 4][..], &w.to_be_bytes(), &8u32.to_be_bytes()].concat());
        let names = boxed(b"cmpd", &[0, 0, 0, 3, 0, 4, 0, 5, 0, 6]);
        let compression = boxed(b"cmpC", b"\0\0\0\0zlib\0");
        let properties = boxed(b"ipco", &[boxed(b"uncC", &config), size(16), names, compression, size(32)].concat());
        let mut uses = vec![0, 0, 0, 0, 0, 0, 0, count, 0, 1, if zlib { 4 } else { 3 }, 1, 2, 3];
        if zlib {
            uses.push(4);
        }
        if grid {
            uses.extend([0, 2, 1, 5]);
        }
        let mut meta = vec![0; 4];
        meta.extend(boxed(b"hdlr", b"\0\0\0\0\0\0\0\0pict\0\0\0\0\0\0\0\0\0\0\0\0\0"));
        meta.extend(boxed(b"pitm", &[0, 0, 0, 0, 0, count]));
        meta.extend(boxed(b"iloc", &places));
        meta.extend(boxed(b"iinf", &entries));
        if grid {
            let tiles = boxed(b"dimg", &[0, 2, 0, 2, 0, 1, 0, 1]);
            meta.extend(boxed(b"iref", &[&[0; 4][..], &tiles].concat()));
        }
        meta.extend(boxed(b"iprp", &[properties, boxed(b"ipma", &uses)].concat()));
        [boxed(b"ftyp", b"mif1\0\0\0\0mif1"), boxed(b"meta", &meta)].concat()
    };
    let start = build(0).len() as u32 + 8;
    let mut file = build(start);
    file.extend(boxed(b"mdat", &[&data[..], &layout].concat()));
    file
}

/// Stripes in two colours, 13 x 3, with a palette (VP8L).
fn webp(animated: bool) -> Vec<u8> {
    let mut bits: Vec<bool> = Vec::new();
    let mut put = |value: u32, len: u32| bits.extend((0..len).map(|bit| value >> bit & 1 == 1));
    put(0x2f, 8);
    put(12, 14);
    put(2, 14);
    put(0, 4);
    for (value, len) in [(1, 1), (3, 2), (1, 8), (0, 1)] {
        put(value, len);
    }
    for (index, symbol) in [20, 10, 30, 255, 0, 0b1010_1010, 0, 0, 0, 0].into_iter().enumerate() {
        if index == 5 {
            put(0, 3);
        }
        put(0b101, 3);
        put(symbol, 8);
    }
    let picture: Vec<u8> = bits.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit as u8)).collect();
    let chunk = |kind: &[u8], body: &[u8]| {
        let pad = vec![0; body.len() % 2];
        [kind, &(body.len() as u32).to_le_bytes(), body, &pad].concat()
    };
    let body = match animated {
        false => chunk(b"VP8L", &picture),
        true => {
            let frame = [&[0; 6][..], &[12, 0, 0, 2, 0, 0, 0, 0, 0, 0], &chunk(b"VP8L", &picture)].concat();
            [chunk(b"ANIM", &[0; 6]), chunk(b"ANMF", &frame)].concat()
        }
    };
    [b"RIFF\0\0\0\0WEBP", &body[..]].concat()
}

/// A JPEG file with a video behind it, and a directory of its parts.
fn motion_photo() -> Vec<u8> {
    let jpeg: &[u8] = include_bytes!("fixtures/gain.jpg");
    let video: &[u8] = include_bytes!("fixtures/av.mp4");
    let xmp = format!(
        "http://ns.adobe.com/xap/1.0/\0<rdf:Description GCamera:MotionPhoto='1'><Container:Directory><rdf:Seq>\
         <rdf:li><Container:Item Item:Semantic='Primary' Item:Mime='image/jpeg'/></rdf:li>\
         <rdf:li><Container:Item Item:Semantic='MotionPhoto' Item:Mime='video/mp4' Item:Length='{}'/></rdf:li>\
         </rdf:Seq></Container:Directory></rdf:Description>",
        video.len()
    );
    let size = (xmp.len() as u16 + 2).to_be_bytes();
    [&jpeg[..2], &[0xFF, 0xE1], &size, xmp.as_bytes(), &jpeg[2..], video].concat()
}

/// The start of a JPEG file whose components come in scans of their own.
fn jpeg_in_scans(sof: u8, size: u16, components: u8) -> Vec<u8> {
    let mut file = vec![0xFF, 0xD8, 0xFF, sof, 0, 8 + 3 * components, 8];
    file.extend(size.to_be_bytes());
    file.extend(size.to_be_bytes());
    file.push(components);
    (1..=components).for_each(|id| file.extend([id, 0x11, 0]));
    file.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, if sof == 0xC2 { 0 } else { 63 }, 0]);
    file.extend([0; 100]);
    file.extend([0xFF, 0xD9]);
    file
}

/// What the app does with a photo or video: a thumbnail, and all of it.
fn open(file: &[u8]) -> bool {
    let clip = motion::find(&mut Cursor::new(file)).unwrap();
    let _ = motion::live_photo_id(&mut Cursor::new(file));
    if let Some(clip) = clip {
        let part = &file[clip.offset as usize..(clip.offset + clip.len) as usize];
        let _ = play(part);
    }
    if file.get(4..8) != Some(b"ftyp") {
        return decode_image_hdr(file, 384).is_ok() | decode_image_hdr(file, 4096).is_ok();
    }
    if file.windows(4).any(|w| w == b"moov") {
        return play(file).is_ok();
    }
    decode_heif_capped(file, 384).is_ok() | decode_heif_hdr(file, 4096).is_ok()
}

fn play(file: &[u8]) -> Result<(), String> {
    let handle = PlaybackHandle::open_bytes(file.to_vec())?;
    handle.next_video_packed(0, 384)?;
    let _ = handle.next_audio_packed(1024);
    handle.seek(1_000_000_000)?;
    handle.next_video_packed(0, 384).map(drop)
}

/// Cuts a video somewhere in a second that has no keyframe at its ends.
fn cut(file: &[u8]) -> bool {
    let path = |name: &str| std::env::temp_dir().join(format!("oc-limits-{}-{name}", std::process::id()));
    let (source, out) = (path("in.mp4"), path("out.mp4"));
    std::fs::write(&source, file).unwrap();
    let begin = Instant::now();
    let cfg = RenderConfig { trim_start_ns: 300_000_000, trim_end_ns: 900_000_000, ..Default::default() };
    let (from, to) = (source.to_str().unwrap(), out.to_str().unwrap());
    let _ = keeps_sound(from);
    // A damaged time can make a video as long as it wants, and then the user
    // cancels it.
    let done = export_video(from, to, &cfg, &|_| {}, &|| begin.elapsed() > TIME / 3).is_ok();
    let _ = std::fs::remove_file(source);
    let _ = std::fs::remove_file(out);
    done
}

/// Files whose tables claim as much as they can.
#[test]
fn tables_of_nothing_take_little() {
    let _turn = TURN.lock();
    let words = |words: &[u32]| words.iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();
    let track = |handler: &[u8; 4], entry: &[u8], size: u32| {
        let tables = [
            boxed(b"stsd", &[&words(&[0, 1])[..], entry].concat()),
            boxed(b"stts", &words(&[0, 1, u32::MAX, 1])),
            boxed(b"stsc", &words(&[0, 1, 1, u32::MAX, 1])),
            boxed(b"stsz", &words(&[0, size, u32::MAX])),
            boxed(b"stco", &words(&[0, 1, 48])),
        ];
        let header = boxed(b"mdhd", &words(&[0, 0, 0, 1000, 1000, 0]));
        let kind = boxed(b"hdlr", &[&words(&[0, 0])[..], handler, &[0; 13]].concat());
        let media = boxed(b"minf", &boxed(b"stbl", &tables.concat()));
        boxed(b"trak", &boxed(b"mdia", &[header, kind, media].concat()))
    };
    let sound = |kind: &[u8; 4]| boxed(kind, &[&[0; 7][..], &[1], &[0; 8], &[0, 2, 0, 16, 0, 0, 0, 0, 0xBB, 0x80, 0, 0]].concat());
    let good = include_bytes!("fixtures/av.mp4");
    // The entry of the video in this file, with its configuration.
    let at = good.windows(4).rposition(|w| w == b"avc1").unwrap() - 4;
    let size = u32::from_be_bytes(good[at..at + 4].try_into().unwrap()) as usize;
    let video = &good[at..at + size];
    let begin = Instant::now();
    for (name, tracks) in [
        ("video", vec![track(b"vide", video, 1)]),
        ("sound", vec![track(b"soun", &sound(b"sowt"), 1)]),
        ("both", vec![track(b"vide", video, 100), track(b"soun", &sound(b"mp4a"), 1)]),
        ("many", vec![track(b"vide", video, 1); 1000]),
    ] {
        let movie = boxed(b"moov", &[boxed(b"mvhd", &words(&[0, 0, 0, 1000, 100_000_000])), tracks.concat()].concat());
        let file = [boxed(b"ftyp", b"isom\0\0\0\0isom"), boxed(b"mdat", &vec![1; 12 << 20]), movie].concat();
        PEAK.store(USED.load(Relaxed), Relaxed);
        let _ = play(&file);
        let playing = PEAK.load(Relaxed);
        PEAK.store(USED.load(Relaxed), Relaxed);
        cut(&file);
        let cutting = PEAK.load(Relaxed);
        println!("{name}: {} MB to play, {} MB to cut", playing >> 20, cutting >> 20);
        assert!(playing.max(cutting) < 300 << 20 && begin.elapsed() < TIME, "{name}");
    }
}

#[test]
fn damaged_files_take_little_memory_and_time() {
    let _turn = TURN.lock();
    let examples: Vec<(&str, Vec<u8>)> = vec![
        ("gif", include_bytes!("fixtures/x.gif").to_vec()),
        ("png", include_bytes!("fixtures/x.png").to_vec()),
        ("bmp", include_bytes!("fixtures/x.bmp").to_vec()),
        ("jpeg", include_bytes!("../../../crates/oc-image/tests/data/restart.jpg").to_vec()),
        ("progressive jpeg", include_bytes!("../../../crates/oc-image/tests/data/progressive.jpg").to_vec()),
        ("jpeg with a gain map", include_bytes!("fixtures/gain.jpg").to_vec()),
        ("motion photo", motion_photo()),
        ("webp", webp(false)),
        ("animated webp", webp(true)),
        ("heic", include_bytes!("fixtures/tiny.heic").to_vec()),
        ("heic with a thumbnail", include_bytes!("../../../crates/oc-heif/tests/data/thumbnail.heic").to_vec()),
        ("heic grid with alpha", include_bytes!("../../../crates/oc-heif/tests/data/alpha_grid.heic").to_vec()),
        ("heic with a gain map", include_bytes!("../../../crates/oc-heif/tests/data/gain_map.heic").to_vec()),
        ("hdr heic", include_bytes!("../../../crates/oc-heif/tests/data/pq.heic").to_vec()),
        ("hdr avif", include_bytes!("fixtures/pq.avif").to_vec()),
        ("uncompressed", uncompressed(false, false)),
        ("uncompressed grid", uncompressed(true, false)),
        ("uncompressed zlib", uncompressed(false, true)),
        ("uncompressed zlib grid", uncompressed(true, true)),
        ("mp4", include_bytes!("fixtures/av.mp4").to_vec()),
        ("cut of h264", include_bytes!("fixtures/gop.mp4").to_vec()),
        ("cut of hevc", include_bytes!("fixtures/pq.mp4").to_vec()),
    ];
    // Just more coefficients than are allowed, in small files.
    for sof in [0xC0, 0xC2] {
        for (size, components) in [(13_400, 3), (11_600, 4), (16_384, 4)] {
            PEAK.store(USED.load(Relaxed), Relaxed);
            assert!(!open(&jpeg_in_scans(sof, size, components)));
            assert!(PEAK.load(Relaxed) < 10 << 20);
        }
    }
    let count = std::env::var("OC_DAMAGED_FILES").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let only = std::env::var("OC_ONLY").unwrap_or_default();
    std::panic::set_hook(Box::new(|info| eprintln!("file {}: {info}", FILE.load(Relaxed))));
    for (name, good) in examples.iter().filter(|(name, _)| only.is_empty() || *name == only) {
        FILE.store(0, Relaxed);
        let open = if name.starts_with("cut") { cut } else { open };
        assert!(open(good), "{name}: the example itself does not open");
        let places = structure(good);
        let mut random = Random(good.len() as u64);
        let (mut opened, mut slowest, mut largest) = (0, Duration::ZERO, 0);
        for number in 1..=count {
            FILE.store(number, Relaxed);
            let mut file = damage(good, &places, &mut random);
            if *name == "png" {
                repair_png(&mut file);
            }
            PEAK.store(USED.load(Relaxed), Relaxed);
            let begin = Instant::now();
            opened += open(&file) as usize;
            let time = begin.elapsed();
            assert!(time < TIME, "{name} {number}: {time:?}");
            slowest = slowest.max(time);
            largest = largest.max(PEAK.load(Relaxed));
        }
        println!("{name}: {count} files, {opened} open, {} MB and {slowest:?} at most", largest >> 20);
    }
}
