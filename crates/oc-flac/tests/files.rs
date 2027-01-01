//! Whole files: the examples of RFC 9639, damage, and seeking.

mod support;

use std::io::Cursor;

use oc_flac::{Error, Frame, Item, Md5, Reader};
use support::{block, seek_table, stream_info, Coding, Rng};

type Opened<'a> = Reader<Cursor<&'a [u8]>>;

fn open(file: &[u8]) -> Opened<'_> {
    Reader::open(Cursor::new(file))
        .unwrap()
        .expect("a FLAC file")
}

/// Offset, error, and lost samples.
type Damage = (u64, Error, u64);

/// All frames and samples, and what was damaged.
fn read(reader: &mut Opened) -> (Vec<Frame>, Vec<i32>, Vec<Damage>) {
    let (mut frames, mut samples, mut damage) = (Vec::new(), Vec::new(), Vec::new());
    while let Some(item) = reader.next(&mut samples).unwrap() {
        match item {
            Item::Frame(frame) => frames.push(frame),
            Item::Damage {
                offset,
                error,
                lost,
            } => damage.push((offset, error, lost)),
            Item::Stream => panic!("there is one stream"),
        }
    }
    assert!(reader.next(&mut samples).unwrap().is_none());
    (frames, samples, damage)
}

/// The files of appendix D, whose samples the text lists or has the MD5 of.
#[test]
fn examples_of_the_rfc() {
    let files: [&[u8]; 3] = [
        include_bytes!("data/rfc9639_example_1.flac"),
        include_bytes!("data/rfc9639_example_2.flac"),
        include_bytes!("data/rfc9639_example_3.flac"),
    ];
    for (file, count) in files.into_iter().zip([2, 38, 24]) {
        let mut reader = open(file);
        let (_, samples, damage) = read(&mut reader);
        assert!(samples.len() == count && damage.is_empty());
        let info = reader.info().unwrap();
        let mut md5 = Md5::new();
        md5.samples(&samples, info.bit_depth);
        assert_eq!(Some(md5.finish()), info.md5);
        if count == 2 {
            assert_eq!(samples, [25588, 10416]);
        }
    }
}

const BLOCK: usize = 64;
const FRAMES: usize = 40;

struct File {
    samples: Vec<i32>,
    /// Where each frame starts, from the first one.
    offsets: Vec<usize>,
    sound: Vec<u8>,
}

/// Frames of `BLOCK` samples, or with `variable` of half of that and more.
fn frames(variable: bool) -> File {
    let mut rng = Rng(77);
    let (mut samples, mut offsets, mut sound) = (Vec::new(), Vec::new(), Vec::new());
    for number in 0..FRAMES {
        let size = match variable {
            true => BLOCK / 2 + 8 * (number % 5),
            false if number == FRAMES - 1 => BLOCK / 4,
            false => BLOCK,
        };
        let start = samples.len();
        samples.extend((0..size).map(|_| rng.signed(9) as i32));
        let mut frame = support::Frame::new(16, 1);
        frame.variable = variable;
        frame.number = if variable { start } else { number } as u64;
        frame.codings = vec![Coding::Fixed(number % 3)];
        offsets.push(sound.len());
        sound.extend(frame.write(&samples[start..]));
    }
    File {
        samples,
        offsets,
        sound,
    }
}

impl File {
    /// The file with these blocks behind STREAMINFO.
    fn with(&self, blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut md5 = Md5::new();
        md5.samples(&self.samples, 16);
        let total = self.samples.len() as u64;
        let size = BLOCK as u16;
        let info = stream_info((size, size), 44100, 1, 16, total, md5.finish());
        let info = block(0, blocks.is_empty(), &info);
        [&b"fLaC"[..], &info, &blocks.concat(), &self.sound].concat()
    }

    fn sound_at(&self, file: &[u8]) -> usize {
        file.len() - self.sound.len()
    }
}

#[test]
fn tags_around_the_sound_are_no_damage() {
    let file = frames(false);
    let plain = file.with(&[]);
    let id3 = [&b"ID3\x04\0\0\0\0\x01\x05"[..], &[0xff; 133]].concat();
    for (before, after) in [
        (id3.clone(), vec![]),
        ([&id3[..], &id3].concat(), b"TAG\xff\xf8".to_vec()),
        (vec![], [&b"APETAGEX"[..], &[9; 50]].concat()),
        // Behind the last sample anything can be.
        (vec![], vec![0; 9]),
    ] {
        let tagged = [&before[..], &plain, &after].concat();
        let (_, samples, damage) = read(&mut open(&tagged));
        assert!(samples == file.samples && damage.is_empty());
    }
}

#[test]
fn a_damaged_frame_is_passed_over() {
    for variable in [false, true] {
        let file = frames(variable);
        let plain = file.with(&[]);
        let first = file.sound_at(&plain);
        for number in [0, 1, 7, FRAMES - 1] {
            let mut bytes = plain.clone();
            let at = first + file.offsets[number];
            bytes[at + 9] ^= 0x10;
            let (frames, samples, damage) = read(&mut open(&bytes));
            assert_eq!(frames.len(), FRAMES - 1);
            let starts = |n: usize| match variable {
                true => (0..n).map(|n| BLOCK / 2 + 8 * (n % 5)).sum(),
                false => (n * BLOCK).min(file.samples.len()),
            };
            let (from, to) = (starts(number), starts(number + 1));
            let want = [&file.samples[..from], &file.samples[to..]].concat();
            assert!(samples == want, "frame {number}");
            assert_eq!(damage.len(), 1);
            assert_eq!((damage[0].0, damage[0].2), (at as u64, (to - from) as u64));
        }
        // Without the end, whole frames are left.
        let cut = first + file.offsets[9] + 20;
        let (frames, _, damage) = read(&mut open(&plain[..cut]));
        let held: u32 = frames.iter().map(|frame| frame.header.block_size).sum();
        let lost = file.samples.len() as u64 - u64::from(held);
        assert_eq!(frames.len(), 9);
        assert_eq!(damage, [(cut as u64 - 20, Error::EndsEarly, lost)]);
    }
}

/// Junk between two frames is damage, but no samples are lost by it.
#[test]
fn junk_between_frames_has_no_length() {
    let file = frames(false);
    let plain = file.with(&[]);
    let at = file.sound_at(&plain) + file.offsets[5];
    let junk = [0xff, 0xf8, 0x69, 0x08, 1, 2, 3, 0xff];
    let bytes = [&plain[..at], &junk, &plain[at..]].concat();
    let (_, samples, damage) = read(&mut open(&bytes));
    assert!(samples == file.samples && damage.len() == 1 && damage[0].2 == 0);
}

#[test]
fn a_stream_can_start_anywhere() {
    for variable in [false, true] {
        let file = frames(variable);
        let from = file.offsets[3] + 5;
        let (frames, samples, damage) = read(&mut open(&file.sound[from..]));
        assert!(damage.is_empty() && file.samples.ends_with(&samples));
        assert_eq!(frames.len(), FRAMES - 4);
        let before = (file.samples.len() - samples.len()) as u64;
        assert_eq!(frames[0].sample, before);
    }
    for other in [
        &b""[..],
        b"fLa",
        b"RIFF",
        &[0xff; 3000],
        b"ID3\x04\0\0\x7f\x7f\x7f\x7f",
    ] {
        assert!(Reader::open(Cursor::new(other)).unwrap().is_none());
    }
}

/// The blocks say where the sound starts. If that is wrong, it is looked for.
#[test]
fn damaged_metadata_does_not_hide_the_sound() {
    let file = frames(false);
    let padding = block(1, true, &[0; 30]);
    let plain = file.with(&[padding]);
    for (at, value) in [
        (45, 200),
        (45, 10),
        (43, 0x80),
        (42, 0xff),
        (42, 1),
        (7, 20),
    ] {
        let mut bytes = plain.clone();
        bytes[at] = value;
        let mut reader = open(&bytes);
        let (_, samples, damage) = read(&mut reader);
        assert!(samples == file.samples && damage.is_empty(), "{at} {value}");
        assert!(reader.metadata_error().is_some(), "{at} {value}");
    }
    let only = file.with(&[]);
    for length in [4, 20, 42] {
        assert!(read(&mut open(&only[..length])).1.is_empty());
    }
}

/// Every sample is found, whatever the seek table says.
#[test]
fn seeking_finds_the_frame_of_a_sample() {
    const PLACEHOLDER: (u64, u64) = (u64::MAX, 0);
    for variable in [false, true] {
        let file = frames(variable);
        let starts: Vec<u64> = read(&mut open(&file.with(&[])))
            .0
            .iter()
            .map(|frame| frame.sample)
            .collect();
        let point = |n: usize| (starts[n], file.offsets[n] as u64);
        let (p, q, r) = (point(4), point(11), point(30));
        let tables: [&[(u64, u64)]; 14] = [
            &[],
            &[point(0), p, q, r, PLACEHOLDER],
            // Offsets and samples that cannot be.
            &[(q.0, u64::MAX), r],
            &[(q.0, u64::MAX - 1), (q.0 + 1, u64::MAX - 42), r],
            &[p, (q.0, u64::MAX)],
            &[p, (q.0, 1 << 40), r],
            &[p, (q.0, file.sound.len() as u64)],
            &[p, (u64::MAX - 1, r.1)],
            // Out of order, or equal.
            &[r, q, p],
            &[p, (q.0, 3), r],
            &[q, q, q],
            &[(p.0, q.1), (q.0, q.1), (q.0, r.1)],
            // Not where the frame is.
            &[(p.0, p.1 + 1), (q.0 + 1, q.1)],
            &[(0, r.1), (r.0, r.1 + 1)],
        ];
        for table in tables {
            let bytes = file.with(&[block(3, true, &seek_table(table))]);
            let mut reader = open(&bytes);
            let mut out = Vec::new();
            for target in (0..file.samples.len() as u64).step_by(7).chain([0]) {
                let start = reader.seek(target).unwrap().unwrap();
                let expected = starts.iter().rev().find(|&&start| start <= target);
                assert_eq!(Some(&start), expected, "{table:?} {target}");
                out.clear();
                let item = reader.next(&mut out).unwrap();
                assert!(matches!(item, Some(Item::Frame(frame)) if frame.sample == start));
                assert!(file.samples[start as usize..].starts_with(&out));
            }
            let end = file.samples.len() as u64;
            for beyond in [end, end + 1, u64::MAX] {
                assert_eq!(reader.seek(beyond).unwrap(), None);
                assert!(reader.next(&mut out).unwrap().is_none());
            }
        }
    }
}

/// A file too long to look at every frame.
#[test]
fn seeking_by_search() {
    let mut rng = Rng(5);
    let (mut sound, mut starts) = (Vec::new(), Vec::new());
    let mut all = Vec::new();
    for number in 0..300u64 {
        let samples: Vec<i32> = (0..4096).map(|_| rng.signed(16) as i32).collect();
        let mut frame = support::Frame::new(16, 1);
        frame.number = number;
        frame.codings = vec![Coding::Verbatim];
        starts.push(sound.len());
        sound.extend(frame.write(&samples));
        all.extend(samples);
    }
    let info = stream_info((4096, 4096), 44100, 1, 16, all.len() as u64, [0; 16]);
    let file = [&b"fLaC"[..], &block(0, true, &info), &sound].concat();
    for damaged in [false, true] {
        let mut file = file.clone();
        if damaged {
            file[42 + starts[150] + 100] ^= 1;
        }
        let mut reader = open(&file);
        for _ in 0..40 {
            let target = u64::from(rng.below(all.len() as u32));
            let mut number = target / 4096;
            if damaged && number == 150 {
                number += 1;
            }
            assert_eq!(reader.seek(target).unwrap(), Some(4096 * number));
            let mut out = Vec::new();
            reader.next(&mut out).unwrap();
            assert!(out == all[4096 * number as usize..][..4096]);
        }
    }
}

/// Before 2007 frames of several sizes were numbered by samples without saying so.
#[test]
fn old_files_number_samples() {
    let mut rng = Rng(9);
    let (mut sound, mut samples) = (Vec::new(), Vec::<i32>::new());
    for n in 0..20 {
        let start = samples.len();
        samples.extend((0..32 + 16 * (n % 3)).map(|_| rng.signed(8) as i32));
        let mut frame = support::Frame::new(16, 1);
        frame.number = start as u64;
        sound.extend(frame.write(&samples[start..]));
    }
    let info = stream_info((32, 64), 44100, 1, 16, samples.len() as u64, [0; 16]);
    for private in [[&b"fLaC"[..], &block(0, true, &info)].concat(), vec![]] {
        let file = [private, sound.clone()].concat();
        let (frames, got, damage) = read(&mut open(&file));
        assert!(got == samples && damage.is_empty());
        let mut at = 0;
        for frame in frames {
            assert_eq!(frame.sample, at);
            at += u64::from(frame.header.block_size);
        }
        assert_eq!(open(&file).seek(100).unwrap(), Some(80));
    }
}

/// Whole frames that are gone leave no damage, only numbers.
#[test]
fn frames_that_were_cut_out() {
    for variable in [false, true] {
        let file = frames(variable);
        let plain = file.with(&[]);
        let first = file.sound_at(&plain);
        let (from, to) = (first + file.offsets[10], first + file.offsets[13]);
        let cut = [&plain[..from], &plain[to..]].concat();
        let (frames, _, damage) = read(&mut open(&cut));
        let held: u32 = frames.iter().map(|frame| frame.header.block_size).sum();
        let lost = file.samples.len() as u64 - u64::from(held);
        assert_eq!(frames.len(), FRAMES - 3);
        let missing = Error::Malformed("frames are missing");
        assert_eq!(damage, [(from as u64, missing, lost)]);
    }
}

/// Files one after the other, the first one whole, damaged at its end, and cut.
#[test]
fn a_file_behind_a_file() {
    let (one, other) = (frames(false), frames(true));
    let plain = one.with(&[]);
    let mut damaged = plain.clone();
    let at = one.sound_at(&plain) + one.offsets[FRAMES - 1];
    damaged[at + 9] ^= 0x10;
    let id3 = b"ID3\x04\0\0\0\0\0\x03abc";
    for (first, between, lost) in [
        (&plain[..], &b""[..], 0),
        (&plain, id3, 0),
        (&damaged, b"", 16),
        (&plain[..at], b"", 16),
        (&plain[..at + 15], b"", 16),
    ] {
        let both = [first, between, &other.with(&[])].concat();
        let mut reader = open(&both);
        let (mut samples, mut streams, mut missing) = (Vec::new(), 1, 0);
        while let Some(item) = reader.next(&mut samples).unwrap() {
            match item {
                Item::Frame(_) => {}
                Item::Damage { lost, .. } => missing += lost,
                Item::Stream => {
                    streams += 1;
                    assert_eq!(samples.len(), one.samples.len() - missing as usize);
                }
            }
        }
        assert_eq!((streams, missing), (2, lost));
        assert!(samples.ends_with(&other.samples));
        // The reader is in the second one now.
        assert_eq!(reader.seek(0).unwrap(), Some(0));
        let mut reader = open(&both);
        assert_eq!(reader.seek(1 << 20).unwrap(), None);
        assert_eq!(reader.seek(64).unwrap(), Some(64));
    }
}

/// Numbers that do not go up are of no use for a search.
#[test]
fn seeking_without_numbers() {
    let mut file = frames(true);
    let (mut rng, mut sound) = (Rng(4), Vec::new());
    file.samples.clear();
    for number in 0..300u64 {
        let samples: Vec<i32> = (0..1024).map(|_| rng.signed(16) as i32).collect();
        let mut frame = support::Frame::new(16, 1);
        frame.variable = true;
        frame.number = [1024 * number, 0][(number % 2) as usize];
        frame.codings = vec![Coding::Verbatim];
        sound.extend(frame.write(&samples));
        file.samples.extend(samples);
    }
    file.sound = sound;
    let bytes = file.with(&[]);
    for number in [0, 2, 100, 298] {
        assert_eq!(
            open(&bytes).seek(1024 * number).unwrap(),
            Some(1024 * number)
        );
    }
}

#[test]
fn frames_in_a_part_of_a_file() {
    let file = frames(false);
    let bytes = [&[0xff, 0xf8, 0x69][..], &file.sound, &file.sound].concat();
    let end = 3 + file.sound.len() as u64;
    let (_, samples, damage) = read(&mut Reader::of_frames(
        Cursor::new(&bytes[..]),
        3,
        end,
        None,
    ));
    assert!(samples == file.samples && damage.is_empty());
}

/// Counts what is read.
struct Counted<'a>(Cursor<&'a [u8]>, u64);

impl std::io::Read for Counted<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.0.read(buffer)?;
        self.1 += count as u64;
        Ok(count)
    }
}

impl std::io::Seek for Counted<'_> {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.0.seek(to)
    }
}

/// However many files and frames seem to start, all is read a few times at most.
#[test]
fn what_is_read_is_in_proportion_to_the_file() {
    let size = 1 << 20;
    let info = |last| block(0, last, &stream_info((16, 16), 44100, 1, 16, 9, [0; 16]));
    let bad = block(0, true, &[0; 34]);
    let file = frames(false);
    let plain = file.with(&[]);
    let header = support::Frame::new(16, 1).header(65536);
    let parts: [Vec<u8>; 9] = [
        b"fLaC".to_vec(),
        [&b"fLaC"[..], &info(true)].concat(),
        // The next signature is a block that goes past the end, or not.
        [&b"fLaC"[..], &info(false)].concat(),
        [&b"fLaC"[..], &info(false), &[1, 0x10, 0, 0]].concat(),
        [&b"fLaC"[..], &info(false), &[4, 0x01, 0, 0]].concat(),
        [&b"fLaC"[..], &info(false), &[0; 400]].concat(),
        [&b"fLaC"[..], &bad].concat(),
        b"ID3\x04\0\0\0\x20\0\0".to_vec(),
        header,
    ];
    for (n, part) in parts.iter().enumerate() {
        let junk = part.repeat(size / part.len());
        for start in [&b""[..], b"fLaC", &plain, &plain[..plain.len() - 9]] {
            let bytes = [start, &junk, &[0; 1000]].concat();
            for (seeks, most) in [(false, 4), (true, 16)] {
                let mut source = Counted(Cursor::new(&bytes), 0);
                let Some(mut reader) = Reader::open(&mut source).unwrap() else {
                    continue;
                };
                let mut out = Vec::new();
                if seeks {
                    reader.seek(1000).unwrap();
                }
                while !seeks && reader.next(&mut out).unwrap().is_some() {
                    out.clear();
                }
                drop(reader);
                let times = source.1 / bytes.len() as u64;
                assert!(times < most, "part {n}, {times} times the file");
            }
        }
    }
}
