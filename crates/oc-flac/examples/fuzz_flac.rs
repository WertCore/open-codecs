//! Damages FLAC files, decodes them and seeks in them; see `oc-fuzz` for the
//! options. In place of more threads, the second run uses no vector code for the
//! frames and another order of seeks.

use std::io::Cursor;

use oc_flac::{metadata, Config, Decoder, FrameHeader, Item, Reader};
use oc_fuzz::{hash, Outcome, Random};

/// Where the metadata blocks are, and the sound.
fn blocks(file: &[u8]) -> (Vec<(u8, usize, usize)>, usize) {
    let (mut found, mut at) = (Vec::new(), 4);
    while let Some(header) = file.get(at..at + 4) {
        let length = u32::from_be_bytes([0, header[1], header[2], header[3]]) as usize;
        found.push((header[0] & 0x7f, at + 4, length));
        at += 4 + length;
        if header[0] & 0x80 != 0 {
            break;
        }
    }
    (found, at.min(file.len()))
}

fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ u16::from(byte) << 8, |crc, _| {
            crc << 1 ^ if crc & 0x8000 != 0 { 0x8005 } else { 0 }
        })
    })
}

fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ byte, |crc, _| {
            crc << 1 ^ if crc & 0x80 != 0 { 7 } else { 0 }
        })
    })
}

/// Changes a frame, and makes its checksums right again, as they would hide
/// everything behind them.
fn damage_frame(file: &mut [u8], sound: usize, random: &mut Random) {
    let sound = sound.min(file.len());
    let info = Config::parse(file).ok().map(|config| config.info);
    let from = sound + random.below((file.len() - sound).max(1));
    let find = |from: usize| {
        let starts = from..file.len().saturating_sub(1);
        let mut frames = starts.filter(|&at| file[at] == 0xff && file[at + 1] & 0xfe == 0xf8);
        frames.find_map(|at| Some((at, FrameHeader::parse(&file[at..], info.as_ref()).ok()?)))
    };
    let Some((at, header)) = find(from).or_else(|| find(sound)) else {
        return;
    };
    let Ok((_, length)) = Decoder::new(info).decode(&file[at..], &mut Vec::new()) else {
        return;
    };
    let frame = &mut file[at..at + length];
    let body = header.length;
    if random.below(4) == 0 {
        random.hit(&mut frame[2..body - 1], 14);
    }
    for _ in 0..random.below(4) {
        // Most of the syntax is at the start.
        let within = random.pick(&[4, 20, 100, usize::MAX]);
        random.hit(&mut frame[body..length - 2], within);
    }
    frame[body - 1] = crc8(&frame[..body - 1]);
    let sum = crc16(&frame[..length - 2]);
    frame[length - 2..].copy_from_slice(&sum.to_be_bytes());
}

fn damage(file: &[u8], random: &mut Random) -> Vec<u8> {
    let mut file = file.to_vec();
    let (found, sound) = blocks(&file);
    for _ in 0..random.below(4) {
        match random.below(8) {
            0..=3 => damage_frame(&mut file, sound, random),
            4 => {
                let (_, at, length) = random.pick(&found);
                random.hit(&mut file[at - 4..], length + 4);
            }
            5 => {
                // Numbers in the seek table, and in STREAMINFO.
                let table = found.iter().find(|block| block.0 == 3 && block.2 >= 18);
                let (_, at, length) = *table.unwrap_or(&found[0]);
                let at = at + 2 * random.below(length / 2);
                let value = random.pick(&[0, 1, 1 << 63, u64::MAX, u64::MAX - 1, 4096, 1 << 36]);
                let end = file.len().min(at + 8);
                file[at..end].copy_from_slice(&value.to_be_bytes()[..end - at]);
            }
            6 => random.hit(&mut file, usize::MAX),
            _ => {
                // Parts that are not there, or there again.
                let at = random.below(file.len());
                let end = file.len().min(at + random.below(3000));
                let part: Vec<u8> = file.drain(at..end).collect();
                if random.below(2) == 0 {
                    let to = random.below(file.len() + 1);
                    file.splice(to..to, part.iter().chain(&part).copied());
                }
            }
        }
        if file.len() < sound + 2 {
            break;
        }
    }
    if random.below(8) == 0 {
        file.truncate(random.below(file.len().max(1)));
    }
    file
}

fn decode(file: &[u8], threads: usize) -> Outcome {
    let mut outcome = Outcome::default();
    let Some(mut reader) = Reader::open(Cursor::new(file)).expect("no reading fails") else {
        return outcome;
    };
    let (mut fast, mut slow) = (Vec::new(), Vec::new());
    let new = |info| match threads {
        1 => Decoder::new(info),
        _ => Decoder::scalar(info),
    };
    let mut decoder = new(reader.info().copied());
    let mut frames = Vec::new();
    loop {
        let at = reader.offset() as usize;
        fast.clear();
        match reader.next(&mut fast).expect("no reading fails") {
            Some(Item::Frame(frame)) => {
                slow.clear();
                decoder
                    .decode(&file[at..], &mut slow)
                    .expect("the reader could");
                assert!(fast == slow);
                let halves = fast.iter().flat_map(|&s| [s as u16, (s >> 16) as u16]);
                outcome.pictures.push(hash(frame.sample, halves));
                frames.push(frame);
            }
            Some(Item::Damage { error, lost, .. }) => {
                outcome.errors.push(format!("{error}, {lost} lost"));
            }
            Some(Item::Stream) => {
                decoder = new(reader.info().copied());
                frames.clear();
            }
            None => break,
        }
    }
    for block in reader.blocks().to_vec() {
        let contents = reader.read_block(&block).expect("no reading fails");
        if let Ok(comments) = metadata::Comments::parse(&contents) {
            comments.fields().count();
            comments.channel_mask();
        }
        let _ = metadata::Picture::parse(&contents);
        let _ = metadata::CueSheet::parse(&contents);
    }
    // Seeks end, and where they end a frame is.
    let last = frames.last().map_or(0, |frame| frame.sample);
    let mut targets = vec![0, 1, last / 3, last / 2, last, last + 70_000, u64::MAX];
    targets.extend(reader.info().and_then(|info| info.total));
    if threads > 1 {
        targets.reverse();
    }
    for target in targets {
        if let Some(sample) = reader.seek(target).expect("no reading fails") {
            fast.clear();
            let item = reader.next(&mut fast).expect("no reading fails");
            let Some(Item::Frame(frame)) = item else {
                panic!("no frame after a seek to {target}");
            };
            assert_eq!(frame.sample, sample);
            assert!(sample + u64::from(frame.header.block_size) > target);
        }
    }
    outcome
}

fn main() {
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "flac", damage, decode);
}
