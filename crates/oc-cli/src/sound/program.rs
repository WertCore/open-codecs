//! The sound of an MPEG program stream (ISO/IEC 13818-1 clause 2.5), which DVDs and HD
//! DVDs have: AC-3 and DTS are private streams with a number of their own.

use std::io::{self, BufReader, Read, Seek};
use std::ops::RangeInclusive;

use super::packets::{Form, Source};

const PACK: u8 = 0xBA;
const PRIVATE: u8 = 0xBD;
const END: u8 = 0xB9;
/// MPEG audio, by number.
const AUDIO: RangeInclusive<u8> = 0xC0..=0xDF;

/// The most packets of sound: each has a place in memory, whatever its size.
const MAX_PLACES: usize = 1 << 24;

/// What a stream has that can be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sound {
    Units(Form),
    Mpeg,
}

/// The first sound, in parts.
pub struct Found {
    pub sound: Sound,
    pub places: Vec<(u64, u32)>,
    /// Whether something that is no packet was passed over, or the file ends in one.
    pub damaged: bool,
}

pub fn is_program_stream(head: &[u8]) -> bool {
    head.starts_with(&[0, 0, 1, PACK])
}

/// Goes through the headers of all packets.
pub fn find_sound(source: &mut Box<dyn Source>) -> io::Result<Option<Found>> {
    source.rewind()?;
    let mut source = BufReader::with_capacity(64 << 10, source);
    let (mut at, mut found, mut damaged) = (0, None, false);
    let skip = |source: &mut BufReader<_>, at: &mut u64, size: u64| {
        *at += size;
        source.seek_relative(size as i64)
    };
    loop {
        // A packet has fewer bytes than this only at the end.
        let mut start = [0; 4];
        let read = read_up_to(&mut source, &mut start)?;
        at += read as u64;
        if read < 4 {
            damaged |= read > 0;
            break;
        }
        let [0, 0, 1, id @ PACK.. | id @ END] = start else {
            damaged |= start != [0; 4];
            at -= 3;
            source.seek_relative(-3)?;
            continue;
        };
        if id == END {
            continue;
        }
        if id == PACK {
            // 13 more bytes end with the number of those that fill up; MPEG-1 has 8.
            let mut rest = [0; 10];
            at += read_up_to(&mut source, &mut rest[..8])? as u64;
            if rest[0] >> 6 == 1 {
                at += read_up_to(&mut source, &mut rest[8..])? as u64;
                skip(&mut source, &mut at, u64::from(rest[9] & 7))?;
            }
            continue;
        }
        let mut size = [0; 2];
        at += read_up_to(&mut source, &mut size)? as u64;
        let size = u64::from(u16::from_be_bytes(size));
        if id != PRIVATE && !AUDIO.contains(&id) {
            skip(&mut source, &mut at, size)?;
            continue;
        }
        let mut head = Vec::new();
        (&mut source).take(size.min(300)).read_to_end(&mut head)?;
        let from = at;
        at += head.len() as u64;
        let missing = size - head.len() as u64;
        skip(&mut source, &mut at, missing)?;
        let Some(mut payload) = payload_start(&head).filter(|&start| start < head.len()) else {
            continue;
        };
        let (number, sound) = if id == PRIVATE {
            // The number, how many units start here, and where the first one does.
            let number = head[payload];
            payload += 4;
            let form = match number {
                0x80..=0x87 | 0xC0..=0xCF => Form::Ac3,
                0x88..=0x8F => Form::Dts,
                _ => continue,
            };
            (u16::from(number), Sound::Units(form))
        } else {
            (u16::from(id) << 8, Sound::Mpeg)
        };
        if payload as u64 >= size {
            continue;
        }
        let (first, found) = found.get_or_insert((
            number,
            Found {
                sound,
                places: Vec::new(),
                damaged: false,
            },
        ));
        if *first == number {
            if found.places.len() == MAX_PLACES {
                damaged = true;
                break;
            }
            let payload = payload as u64;
            found.places.push((from + payload, (size - payload) as u32));
        }
    }
    let length = source.get_mut().seek(io::SeekFrom::End(0))?;
    Ok(found.map(|(_, mut found)| {
        // The last packet can go on after the end.
        for place in &mut found.places {
            let left = length.saturating_sub(place.0);
            damaged |= left < u64::from(place.1);
            place.1 = left.min(place.1.into()) as u32;
        }
        found.places.retain(|place| place.1 > 0);
        found.damaged = damaged;
        found
    }))
}

fn read_up_to(source: &mut impl Read, out: &mut [u8]) -> io::Result<usize> {
    let mut read = 0;
    while read < out.len() {
        match source.read(&mut out[read..]) {
            Ok(0) => break,
            Ok(count) => read += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(read)
}

/// Where the payload starts in what follows the length of a PES packet.
fn payload_start(head: &[u8]) -> Option<usize> {
    if head.first()? >> 6 == 2 {
        return Some(3 + usize::from(*head.get(2)?));
    }
    // ISO/IEC 11172-1: bytes that fill up, the size of a buffer, and times.
    let mut at = head.iter().position(|&byte| byte != 0xFF)?;
    if head[at] >> 6 == 1 {
        at += 2;
    }
    match head.get(at)? >> 4 {
        2 => Some(at + 5),
        3 => Some(at + 10),
        _ => Some(at + 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A pack with a packet of `number`, of MPEG-1 or MPEG-2.
    fn pack(mpeg1: bool, number: u8, payload: &[u8]) -> Vec<u8> {
        let mut pack = vec![0, 0, 1, PACK];
        let header = if mpeg1 {
            pack.extend([0x21, 0, 1, 0, 1, 0x80, 1, 1]);
            vec![0xff, 0xff, 0x60, 0x20, 0x21, 0, 1, 0, 1]
        } else {
            pack.extend([0x44, 0, 4, 0, 4, 1, 1, 1, 1, 0xf8 | 2, 0xff, 0xff]);
            vec![0x81, 0x80, 7, 0x21, 0, 1, 0, 1, 0xff, 0xff]
        };
        pack.extend([0, 0, 1, 0xe0, 0, 3, 7, 7, 7]);
        pack.extend([
            0,
            0,
            1,
            PRIVATE,
            0,
            (header.len() + 4 + payload.len()) as u8,
        ]);
        pack.extend(header);
        pack.extend([number, 1, 0, 1]);
        pack.extend(payload);
        pack
    }

    fn find(file: &[u8]) -> Option<(Sound, Vec<u8>, bool)> {
        let mut source: Box<dyn Source> = Box::new(Cursor::new(file.to_vec()));
        let sound = find_sound(&mut source).unwrap()?;
        let parts = sound
            .places
            .iter()
            .map(|&(at, size)| &file[at as usize..][..size as usize]);
        Some((
            sound.sound,
            parts.collect::<Vec<_>>().concat(),
            sound.damaged,
        ))
    }

    const AC3: Sound = Sound::Units(Form::Ac3);

    #[test]
    fn joins_the_packets_of_one_number() {
        for mpeg1 in [false, true] {
            let mut file = pack(mpeg1, 0x20, b"a subtitle");
            file.extend(pack(mpeg1, 0x81, b"some "));
            file.extend(pack(mpeg1, 0x88, b"other"));
            file.extend(pack(mpeg1, 0x81, b"sound"));
            file.extend([0, 0, 1, END]);
            assert!(is_program_stream(&file));
            assert_eq!(
                find(&file),
                Some((AC3, b"some sound".to_vec(), false))
            );
            let damaged = [&file[..], &[1; 9], &pack(mpeg1, 0x81, b"s")].concat();
            assert_eq!(
                find(&damaged),
                Some((AC3, b"some sounds".to_vec(), true))
            );
        }
        let dts = pack(false, 0x89, b"abc");
        assert_eq!(find(&dts), Some((Sound::Units(Form::Dts), b"abc".to_vec(), false)));
        assert_eq!(
            find(&dts[..dts.len() - 1]),
            Some((Sound::Units(Form::Dts), b"ab".to_vec(), true))
        );
        for length in 0..dts.len() {
            find(&dts[..length]);
        }
        assert_eq!(find(&pack(false, 0xa0, b"samples")), None);
        // MPEG audio has no number in front.
        let head = [0, 0, 1, PACK, 0x44, 0, 4, 0, 4, 1, 1, 1, 1, 0xf8];
        let packet = |id: u8| [&[0, 0, 1, id, 0, 6, 0x80, 0, 0][..], b"mp2"].concat();
        let file = [&head[..], &packet(0xc1), &dts, &packet(0xc0), &packet(0xc1)].concat();
        assert_eq!(find(&file), Some((Sound::Mpeg, b"mp2mp2".to_vec(), false)));
    }
}
