//! What an Opus packet says about itself, and its frames (RFC 6716, section 3 and
//! appendix B).

use crate::Error;

/// The layers that a frame uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Silk,
    Hybrid,
    Celt,
}

/// What sound a packet has room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bandwidth {
    /// 4 kHz.
    Narrow,
    /// 6 kHz.
    Medium,
    /// 8 kHz.
    Wide,
    /// 12 kHz.
    SuperWide,
    /// 20 kHz.
    Full,
}

/// The first byte of a packet (section 3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Toc {
    pub mode: Mode,
    pub bandwidth: Bandwidth,
    pub stereo: bool,
    /// Samples of 48 kHz per frame: 120 to 2880.
    pub frame_size: usize,
}

impl Toc {
    pub fn parse(byte: u8) -> Toc {
        let config = byte >> 3;
        let (mode, bandwidth) = match config {
            0..=3 => (Mode::Silk, Bandwidth::Narrow),
            4..=7 => (Mode::Silk, Bandwidth::Medium),
            8..=11 => (Mode::Silk, Bandwidth::Wide),
            12 | 13 => (Mode::Hybrid, Bandwidth::SuperWide),
            14 | 15 => (Mode::Hybrid, Bandwidth::Full),
            16..=19 => (Mode::Celt, Bandwidth::Narrow),
            20..=23 => (Mode::Celt, Bandwidth::Wide),
            24..=27 => (Mode::Celt, Bandwidth::SuperWide),
            _ => (Mode::Celt, Bandwidth::Full),
        };
        let frame_size = match mode {
            Mode::Silk => [480, 960, 1920, 2880][config as usize & 3],
            Mode::Hybrid => [480, 960][config as usize & 1],
            Mode::Celt => 120 << (config & 3),
        };
        Toc {
            mode,
            bandwidth,
            stereo: byte & 4 != 0,
            frame_size,
        }
    }
}

/// The longest packet: 120 ms at 48 kHz.
pub const MOST_SAMPLES: usize = 5760;
const MOST_FRAMES: usize = 48;
const MOST_BYTES: usize = 1275;

/// A packet, taken apart. A frame without bytes was not sent.
#[derive(Clone, Debug)]
pub struct Packet<'a> {
    pub toc: Toc,
    frames: [&'a [u8]; MOST_FRAMES],
    count: usize,
}

impl<'a> Packet<'a> {
    /// A packet that is all of `data`.
    pub fn parse(data: &'a [u8]) -> Result<Packet<'a>, Error> {
        Packet::read(data, false).map(|(packet, _)| packet)
    }

    /// A packet that says itself where it ends, and the bytes after it.
    pub fn parse_delimited(data: &'a [u8]) -> Result<(Packet<'a>, &'a [u8]), Error> {
        Packet::read(data, true)
    }

    pub fn frames(&self) -> &[&'a [u8]] {
        &self.frames[..self.count]
    }

    /// Samples per channel at 48 kHz.
    pub fn samples(&self) -> usize {
        self.count * self.toc.frame_size
    }

    fn read(data: &'a [u8], delimited: bool) -> Result<(Packet<'a>, &'a [u8]), Error> {
        let (&first, mut rest) = data.split_first().ok_or(Error::Malformed("empty packet"))?;
        let toc = Toc::parse(first);
        let mut sizes = [0; MOST_FRAMES];
        let mut padding = 0usize;
        // Whether all frames have the same size, and how many there are.
        let (mut count, mut constant) = match first & 3 {
            0 => (1, true),
            1 => (2, true),
            _ => (2, false),
        };
        if first & 3 == 3 {
            let byte = take(&mut rest)?;
            count = usize::from(byte & 63);
            constant = byte & 128 == 0;
            if count == 0 {
                return Err(Error::Malformed("packet without frames"));
            }
            if count * toc.frame_size > MOST_SAMPLES {
                return Err(Error::Malformed("packet of more than 120 ms"));
            }
            if byte & 64 != 0 {
                loop {
                    let more = take(&mut rest)?;
                    padding += usize::from(more.min(254));
                    if more != 255 {
                        break;
                    }
                }
            }
        }
        if !constant {
            for size in &mut sizes[..count - 1] {
                *size = take_size(&mut rest)?;
            }
        }
        let last = match delimited {
            true => Some(take_size(&mut rest)?),
            false => None,
        };
        let too_short = Error::Malformed("frames longer than their packet");
        let room = rest.len().checked_sub(padding).ok_or(too_short)?;
        if constant {
            let size = match last {
                Some(size) => size,
                None if room % count != 0 => {
                    return Err(Error::Malformed("frames of a part of a byte"));
                }
                None => room / count,
            };
            sizes[..count].fill(size);
        } else {
            let others: usize = sizes[..count - 1].iter().sum();
            let size = match last {
                Some(size) => size,
                None => room.checked_sub(others).ok_or(too_short)?,
            };
            sizes[count - 1] = size;
        }
        let sizes = &sizes[..count];
        if sizes.iter().any(|&size| size > MOST_BYTES) {
            return Err(Error::Malformed("frame of more than 1275 bytes"));
        }
        if sizes.iter().sum::<usize>() > room {
            return Err(too_short);
        }
        let mut frames = [&[][..]; MOST_FRAMES];
        for (frame, &size) in frames.iter_mut().zip(sizes) {
            (*frame, rest) = rest.split_at(size);
        }
        Ok((Packet { toc, frames, count }, &rest[padding..]))
    }
}

/// The samples per channel of a packet at 48 kHz, from its first bytes. `None` if
/// it is not a packet.
pub fn samples(data: &[u8]) -> Option<usize> {
    let toc = Toc::parse(*data.first()?);
    let count = match data[0] & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => usize::from(data.get(1)? & 63),
    };
    let samples = count * toc.frame_size;
    (1..=MOST_SAMPLES).contains(&samples).then_some(samples)
}

fn take(data: &mut &[u8]) -> Result<u8, Error> {
    let (&first, rest) = data
        .split_first()
        .ok_or(Error::Malformed("truncated packet"))?;
    *data = rest;
    Ok(first)
}

/// The size of a frame in one or two bytes (section 3.2.1).
fn take_size(data: &mut &[u8]) -> Result<usize, Error> {
    let first = usize::from(take(data)?);
    match first {
        0..=251 => Ok(first),
        _ => Ok(first + 4 * usize::from(take(data)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(data: &[u8]) -> Option<Vec<usize>> {
        let packet = Packet::parse(data).ok()?;
        Some(packet.frames().iter().map(|frame| frame.len()).collect())
    }

    #[test]
    fn all_codes() {
        let packet = |head: &[u8], body: usize| [head, &vec![7; body]].concat();
        assert_eq!(sizes(&packet(&[0], 9)), Some(vec![9]));
        assert_eq!(sizes(&packet(&[0], 0)), Some(vec![0]));
        assert_eq!(sizes(&packet(&[1], 8)), Some(vec![4, 4]));
        assert_eq!(sizes(&packet(&[2, 3], 8)), Some(vec![3, 5]));
        assert_eq!(sizes(&packet(&[2, 252, 1], 300)), Some(vec![256, 44]));
        assert_eq!(sizes(&packet(&[3, 3], 9)), Some(vec![3, 3, 3]));
        // With 2 bytes of padding, and with 254 and 1.
        assert_eq!(sizes(&packet(&[3, 64 | 3, 2], 11)), Some(vec![3, 3, 3]));
        assert_eq!(sizes(&packet(&[3, 64 | 1, 255, 1], 260)), Some(vec![5]));
        assert_eq!(sizes(&packet(&[3, 128 | 3, 0, 4], 9)), Some(vec![0, 4, 5]));
    }

    #[test]
    fn rules_of_section_3_4() {
        let packet = |head: &[u8], body: usize| [head, &vec![7; body]].concat();
        let broken = [
            packet(&[], 0),
            packet(&[0], 1276),
            packet(&[1], 3),
            packet(&[2], 0),
            packet(&[2, 252], 0),
            packet(&[2, 5], 4),
            packet(&[3], 0),
            packet(&[3, 0], 4),
            packet(&[3, 13], 13),
            packet(&[3, 3], 4),
            packet(&[3, 64 | 1, 9], 8),
            packet(&[3, 64 | 1, 255], 0),
            packet(&[3, 128 | 3, 1], 0),
            packet(&[3, 128 | 3, 5, 5], 9),
        ];
        for data in broken {
            assert_eq!(sizes(&data), None, "{data:?}");
        }
    }

    #[test]
    fn packets_that_say_where_they_end() {
        let data = [&[0, 3][..], &[1; 3], &[9; 5]].concat();
        let (packet, rest) = Packet::parse_delimited(&data).unwrap();
        assert_eq!(
            (packet.frames(), rest),
            (&[&[1u8; 3][..]][..], &[9u8; 5][..])
        );
        let data = [&[3, 128 | 64 | 2, 1, 2, 3][..], &[1; 5], &[0], &[9; 5]].concat();
        let (packet, rest) = Packet::parse_delimited(&data).unwrap();
        assert_eq!(packet.frames(), [&[1u8; 2][..], &[1; 3]]);
        assert_eq!(rest, [9; 5]);
        assert!(Packet::parse_delimited(&[0, 3, 1, 1]).is_err());
    }

    #[test]
    fn durations_without_the_frames() {
        assert_eq!(samples(&[0x08]), Some(960));
        assert_eq!(samples(&[0x81]), Some(240));
        assert_eq!(samples(&[0x83, 48]), Some(5760));
        assert_eq!(samples(&[0x83, 49]), None);
        assert_eq!(samples(&[0x83]), None);
        assert_eq!(samples(&[]), None);
    }
}
