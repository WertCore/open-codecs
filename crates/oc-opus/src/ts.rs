//! Opus in MPEG-TS, after "Opus Interactive Audio Codec, Transport Multiplexing
//! Standard" (draft TS 0.1.3 of Xiph and ETSI): a descriptor for the channels, and
//! access units that say how long they are and what to trim.

use crate::head::{Head, Mapping};
use crate::packet::Packet;
use crate::Error;

const TRUNCATED: Error = Error::Malformed("truncated descriptor");

impl Head {
    /// From the descriptors of a stream with the registration "Opus" in the program
    /// map (sections 4.4 and 5.3). A stream without the one for Opus has two
    /// channels.
    pub fn parse_descriptors(mut descriptors: &[u8]) -> Result<Head, Error> {
        while let [tag, size, rest @ ..] = descriptors {
            let content = rest.get(..usize::from(*size)).ok_or(TRUNCATED)?;
            descriptors = &rest[content.len()..];
            // An extension descriptor of DVB. The draft leaves the number of the one
            // for Opus open; it can only be from the part for private use.
            if let (0x7F, [0x80..=0xFF, config @ ..]) = (tag, content) {
                return Head::parse_config(config);
            }
        }
        Head::parse_config(&[2])
    }

    fn parse_config(config: &[u8]) -> Result<Head, Error> {
        let (&code, explicit) = config.split_first().ok_or(TRUNCATED)?;
        // Table 4-3: channels, family, streams, coupled streams and the mapping.
        let (family, streams, coupled, mapping): (u8, usize, usize, Vec<u8>) = match code {
            0x00 => (255, 1, 1, vec![0, 1]),
            0x01 => (0, 1, 0, vec![0]),
            0x02 => (0, 1, 1, vec![0, 1]),
            0x03 => (1, 2, 1, vec![0, 2, 1]),
            0x04 => (1, 2, 2, vec![0, 1, 2, 3]),
            0x05 => (1, 3, 2, vec![0, 4, 1, 2, 3]),
            0x06 => (1, 4, 2, vec![0, 4, 1, 2, 3, 5]),
            0x07 => (1, 4, 3, vec![0, 4, 1, 2, 3, 5, 6]),
            0x08 => (1, 5, 3, vec![0, 6, 1, 2, 3, 4, 5, 7]),
            0x80 => (255, 2, 0, vec![0, 1]),
            0x81 => return explicit_config(explicit),
            0x82..=0x88 => (1, usize::from(code & 15), 0, (0..code & 15).collect()),
            _ => return Err(Error::Unsupported("channel_config_code")),
        };
        let mapping = mapping.into_iter().map(|index| Some(index.into()));
        Ok(head(family, streams, coupled, mapping.collect()))
    }
}

fn head(family: u8, streams: usize, coupled: usize, mapping: Vec<Option<usize>>) -> Head {
    Head {
        channels: mapping.len(),
        pre_skip: 0,
        input_rate: 0,
        gain: 0,
        family,
        streams,
        coupled,
        mapping: Mapping::Channels(mapping),
    }
}

/// The fields of a code of 0x81. They have as many bits as their largest value
/// needs.
fn explicit_config(config: &[u8]) -> Result<Head, Error> {
    let &[channels, family, ref rest @ ..] = config else {
        return Err(TRUNCATED);
    };
    if family == 0 {
        return Head::parse_config(match channels {
            1 | 2 => std::slice::from_ref(&config[0]),
            _ => return Err(Error::Malformed("more than 2 channels in mapping family 0")),
        });
    }
    let channels = usize::from(channels);
    if channels == 0 || (family == 1 && channels > 8) {
        return Err(Error::Malformed("number of channels"));
    }
    if !matches!(family, 1 | 2 | 255) {
        return Err(Error::Unsupported("channel mapping family"));
    }
    let mut at = 0;
    // ceil(log2(count)) bits.
    let mut take = |count: usize| {
        let bits = count.next_power_of_two().trailing_zeros();
        let mut value = 0;
        for _ in 0..bits {
            let byte = rest.get(at / 8).ok_or(TRUNCATED)?;
            value = value << 1 | usize::from(byte >> (7 - at % 8) & 1);
            at += 1;
        }
        Ok((value, (1 << bits) - 1))
    };
    let streams = take(channels)?.0 + 1;
    let coupled = take(streams + 1)?.0;
    if streams > channels || coupled > streams || streams + coupled > 255 {
        return Err(Error::Malformed("numbers of streams"));
    }
    let mapping = (0..channels).map(|_| {
        let (index, silence) = take(streams + coupled + 1)?;
        match index {
            _ if index < streams + coupled => Ok(Some(index)),
            _ if index == silence => Ok(None),
            _ => Err(Error::Malformed("channel of no stream")),
        }
    });
    let mapping = mapping.collect::<Result<_, _>>()?;
    Ok(head(family, streams, coupled, mapping))
}

/// A packet in a transport stream (section 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessUnit<'a> {
    /// For [`crate::Decoder::decode`].
    pub packet: &'a [u8],
    /// Samples per channel to drop at the start and at the end.
    pub start_trim: usize,
    pub end_trim: usize,
}

impl<'a> AccessUnit<'a> {
    /// The first access unit of a PES packet, and the bytes after it. One without a
    /// control header goes on to the end.
    pub fn parse(data: &'a [u8]) -> Result<(AccessUnit<'a>, &'a [u8]), Error> {
        const SHORT: Error = Error::Malformed("truncated control header");
        let &[first, flags, ref rest @ ..] = data else {
            return Packet::parse(data).map(|_| unit(data));
        };
        if first != 0x7F || flags & 0xE0 != 0xE0 {
            return Ok(unit(data));
        }
        let mut rest = rest;
        let mut take = || {
            let (&byte, after) = rest.split_first().ok_or(SHORT)?;
            rest = after;
            Ok(usize::from(byte))
        };
        let mut size = 0;
        loop {
            let byte = take()?;
            size += byte;
            if byte != 255 {
                break;
            }
        }
        let mut trim = |flag: u8| match flags & flag {
            0 => Ok(0),
            _ => Ok((take()? & 0x1F) << 8 | take()?),
        };
        let start_trim = trim(0x10)?;
        let end_trim = trim(0x08)?;
        if flags & 0x04 != 0 {
            for _ in 0..take()? {
                take()?;
            }
        }
        let packet = rest.get(..size).ok_or(SHORT)?;
        let unit = AccessUnit {
            packet,
            start_trim,
            end_trim,
        };
        Ok((unit, &rest[size..]))
    }
}

fn unit(packet: &[u8]) -> (AccessUnit<'_>, &[u8]) {
    let unit = AccessUnit {
        packet,
        start_trim: 0,
        end_trim: 0,
    };
    (unit, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_with_and_without_a_header() {
        let plain = [0xFC, 1, 2, 3];
        assert_eq!(AccessUnit::parse(&plain).unwrap(), unit(&plain));
        // Both trims, an extension of two bytes and 256 bytes of payload.
        let header = [0x7F, 0xFC, 255, 1, 0x01, 0x38, 0x02, 0x00, 2, 9, 9];
        let data = [&header[..], &[5; 256], &plain].concat();
        let (first, rest) = AccessUnit::parse(&data).unwrap();
        assert_eq!(
            (first.packet, first.start_trim, first.end_trim),
            (&[5; 256][..], 312, 512)
        );
        assert_eq!(rest, plain);
        for end in 1..header.len() + 256 {
            let result = AccessUnit::parse(&data[..end]);
            assert!(result.is_err() || end == 1, "{end}");
        }
    }

    #[test]
    fn channels_of_all_codes() {
        let parse = |config: &[u8]| {
            let size = config.len() as u8 + 1;
            let registration = [5, 4, b'O', b'p', b'u', b's', 0x7F, size, 0x80];
            Head::parse_descriptors(&[&registration[..], config].concat())
        };
        for code in (0..=8).chain(0x80..=0x88).filter(|&code| code != 0x81) {
            let channels = [2, code & 15][(code & 15 != 0) as usize];
            let head = parse(&[code]).unwrap();
            assert_eq!(head.channels, usize::from(channels));
            let Mapping::Channels(mut mapping) = head.mapping else {
                panic!("no channels");
            };
            mapping.sort();
            assert!(mapping.into_iter().eq((0..channels.into()).map(Some)));
        }
        assert!(matches!(parse(&[9]), Err(Error::Unsupported(_))));
        assert!(Head::parse_descriptors(&[0x7F, 9, 0x80]).is_err());
        assert_eq!(Head::parse_descriptors(&[]).unwrap().channels, 2);

        // 3 channels of 2 streams, one of them coupled: 01 01 00 10 11 and padding.
        let head = parse(&[0x81, 3, 255, 0b0101_0010, 0b1100_0000]).unwrap();
        assert_eq!((head.streams, head.coupled), (2, 1));
        assert_eq!(
            head.mapping,
            Mapping::Channels(vec![Some(0), Some(2), None])
        );
        assert_eq!(parse(&[0x81, 2, 0]), parse(&[2]));
        assert!(parse(&[0x81, 3, 255, 0b1101_0010, 0]).is_err());
        assert!(parse(&[0x81, 3, 255, 0b0101_0010]).is_err());
    }
}
