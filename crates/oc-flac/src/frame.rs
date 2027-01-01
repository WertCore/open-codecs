//! Frame headers (RFC 9639, 9.1).

use crate::{crc, Error, Result, StreamInfo};

/// How the two channels of a stereo frame are stored (RFC 9639, 4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stereo {
    Independent,
    LeftSide,
    SideRight,
    MidSide,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    /// Samples per channel, up to 65536. So many are forbidden, as STREAMINFO has no
    /// room for the number, but there is no doubt what they mean.
    pub block_size: u32,
    pub sample_rate: u32,
    pub channels: usize,
    pub stereo: Stereo,
    pub bit_depth: u32,
    /// Whether `number` counts samples, and not frames.
    pub variable: bool,
    pub number: u64,
    /// Bytes of the header.
    pub length: usize,
}

/// The longest header: a number of 7 bytes, block size and sample rate of 2.
pub const MAX_LENGTH: usize = 4 + 7 + 2 + 2 + 1;

impl FrameHeader {
    /// Parses the header at the start of `data`. `info` has what the header leaves
    /// to STREAMINFO.
    pub fn parse(data: &[u8], info: Option<&StreamInfo>) -> Result<FrameHeader> {
        let byte = |at: usize| data.get(at).copied().ok_or(Error::EndsEarly);
        let fail = |what| Err(Error::Malformed(what));
        let (b0, b1) = (byte(0)?, byte(1)?);
        if b0 != 0xff || b1 & 0xfe != 0xf8 {
            return fail("no frame sync code");
        }
        let (b2, b3) = (byte(2)?, byte(3)?);
        if b3 & 1 != 0 {
            return fail("the reserved bit of a frame header is set");
        }

        let (number, mut at) = coded_number(data)?;
        let variable = b1 & 1 != 0;
        if !variable && number > 0x7fff_ffff {
            return fail("a frame number of more than 31 bits");
        }
        let mut more = |bytes: usize| -> Result<u32> {
            let value = (at..at + bytes).try_fold(0, |v, i| Ok(v << 8 | u32::from(byte(i)?)))?;
            at += bytes;
            Ok(value)
        };
        let block_size = match b2 >> 4 {
            0 => return fail("a reserved block size"),
            1 => 192,
            v @ 2..=5 => 144 << v,
            6 => more(1)? + 1,
            7 => more(2)? + 1,
            v => 1 << v,
        };
        let missing = Error::Malformed("the frame header needs a STREAMINFO that is not there");
        let sample_rate = match b2 & 15 {
            0 => info.ok_or(missing)?.sample_rate,
            1 => 88_200,
            2 => 176_400,
            3 => 192_000,
            4 => 8_000,
            5 => 16_000,
            6 => 22_050,
            7 => 24_000,
            8 => 32_000,
            9 => 44_100,
            10 => 48_000,
            11 => 96_000,
            12 => more(1)? * 1000,
            13 => more(2)?,
            14 => more(2)? * 10,
            _ => return fail("a forbidden sample rate"),
        };
        let (channels, stereo) = match b3 >> 4 {
            n @ 0..=7 => (usize::from(n) + 1, Stereo::Independent),
            8 => (2, Stereo::LeftSide),
            9 => (2, Stereo::SideRight),
            10 => (2, Stereo::MidSide),
            _ => return fail("reserved channels"),
        };
        let bit_depth = match b3 >> 1 & 7 {
            0 => info.ok_or(missing)?.bit_depth,
            1 => 8,
            2 => 12,
            3 => return fail("a reserved bit depth"),
            4 => 16,
            5 => 20,
            6 => 24,
            _ => 32,
        };
        if crc::crc8(&data[..at]) != byte(at)? {
            return fail("the checksum of a frame header is wrong");
        }
        Ok(FrameHeader {
            block_size,
            sample_rate,
            channels,
            stereo,
            bit_depth,
            variable,
            number,
            length: at + 1,
        })
    }
}

/// The number that starts at the fifth byte, and where it ends (RFC 9639, 9.1.5).
fn coded_number(data: &[u8]) -> Result<(u64, usize)> {
    let first = *data.get(4).ok_or(Error::EndsEarly)?;
    let ones = first.leading_ones() as usize;
    let more = match ones {
        0 => return Ok((first.into(), 5)),
        2..=7 => ones - 1,
        _ => return Err(Error::Malformed("no coded number in a frame header")),
    };
    let mut number = u64::from(first) & (0x7f >> ones);
    for at in 5..5 + more {
        let next = *data.get(at).ok_or(Error::EndsEarly)?;
        if next & 0xc0 != 0x80 {
            return Err(Error::Malformed("no coded number in a frame header"));
        }
        number = number << 6 | u64::from(next & 0x3f);
    }
    Ok((number, 5 + more))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example of RFC 9639, 9.1.5: 51 billion samples.
    #[test]
    fn a_number_of_seven_bytes() {
        let bytes = [0, 0, 0, 0, 0xfe, 0xaf, 0x9f, 0xb5, 0xa3, 0xb8, 0x80];
        assert_eq!(coded_number(&bytes), Ok((51_000_000_000, 11)));
        assert_eq!(coded_number(&bytes[..10]), Err(Error::EndsEarly));
        for (at, byte) in [(4, 0xff), (4, 0x80), (7, 0x35)] {
            let mut bytes = bytes;
            bytes[at] = byte;
            assert!(matches!(coded_number(&bytes), Err(Error::Malformed(_))));
        }
    }
}
