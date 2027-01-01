//! What containers say about a stream: the identification header of Ogg and
//! Matroska (RFC 7845, section 5.1, and RFC 8486) and the `dOps` box of MP4.

use crate::Error;

/// What is before the sound of a file, and how the streams in each packet become
/// its channels.
#[derive(Clone, Debug, PartialEq)]
pub struct Head {
    pub channels: usize,
    /// The samples per channel at 48 kHz that are only there for the decoder to get
    /// going, and not to be heard.
    pub pre_skip: u16,
    /// The rate in Hz that the sound had before it was encoded, or 0. It is decoded
    /// at 48 kHz in any case.
    pub input_rate: u32,
    /// What to change the volume by, in 256ths of a dB.
    pub gain: i16,
    /// What the channels mean: 0 and 1 for speakers, 2 and 3 for ambisonics, 255 for
    /// nothing.
    pub family: u8,
    /// The Opus streams in each packet.
    pub streams: usize,
    /// So many of them, the first ones, have two channels.
    pub coupled: usize,
    pub(crate) mapping: Mapping,
}

/// How the decoded channels become those of the file.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Mapping {
    /// The decoded channel that each one is, or none for silence.
    Channels(Vec<Option<usize>>),
    /// What each one has of each decoded channel, one after the other.
    Matrix(Vec<f32>),
}

/// Whether a packet is the identification header of Opus.
pub fn is_head(packet: &[u8]) -> bool {
    packet.starts_with(b"OpusHead")
}

impl Head {
    /// For a container that says no more than the number of channels, 1 or 2.
    pub fn plain(channels: usize) -> Result<Head, Error> {
        let channels = match channels {
            1 | 2 => channels as u8,
            _ => return Err(Error::Unsupported("more than 2 channels without a mapping")),
        };
        Head::read(&[channels, 0, 0, 0, 0, 0, 0, 0, 0, 0], |_| {})
    }

    /// The first packet of an Ogg stream, and the codec data of Matroska.
    pub fn parse(packet: &[u8]) -> Result<Head, Error> {
        let fields = packet.strip_prefix(b"OpusHead");
        let fields = fields.ok_or(Error::Malformed("no identification header"))?;
        let (&version, fields) = fields.split_first().ok_or(TRUNCATED)?;
        if version > 15 {
            return Err(Error::Unsupported("version of the identification header"));
        }
        Head::read(fields, |bytes| {
            bytes.reverse();
        })
    }

    /// The content of a `dOps` box, whose numbers have the most significant byte
    /// first.
    pub fn parse_box(content: &[u8]) -> Result<Head, Error> {
        let (&version, fields) = content.split_first().ok_or(TRUNCATED)?;
        if version != 0 {
            return Err(Error::Unsupported("version of the dOps box"));
        }
        Head::read(fields, |_| {})
    }

    /// The fields that both have. `order` puts the most significant byte first.
    fn read(fields: &[u8], order: fn(&mut [u8])) -> Result<Head, Error> {
        let (fixed, table) = match fields.len() {
            10.. => fields.split_at(10),
            _ => return Err(TRUNCATED),
        };
        let number = |at: usize, size: usize| {
            let mut bytes = [0; 4];
            bytes[..size].copy_from_slice(&fixed[at..at + size]);
            order(&mut bytes[..size]);
            bytes[..size]
                .iter()
                .fold(0, |sum, &byte| sum << 8 | u32::from(byte))
        };
        let channels = usize::from(fixed[0]);
        let family = fixed[9];
        if channels == 0 {
            return Err(Error::Malformed("no channels"));
        }
        let (streams, coupled, mapping) = match family {
            0 if channels > 2 => {
                return Err(Error::Malformed("more than 2 channels in mapping family 0"));
            }
            0 => (
                1,
                channels - 1,
                Mapping::Channels((0..channels).map(Some).collect()),
            ),
            1 if channels > 8 => {
                return Err(Error::Malformed("more than 8 channels in mapping family 1"));
            }
            2 | 3 if !is_ambisonic(channels) => {
                return Err(Error::Malformed("number of channels for ambisonics"));
            }
            1 | 2 | 3 | 255 => read_table(table, channels, family)?,
            _ => return Err(Error::Unsupported("channel mapping family")),
        };
        Ok(Head {
            channels,
            pre_skip: number(1, 2) as u16,
            input_rate: number(3, 4),
            gain: number(7, 2) as u16 as i16,
            family,
            streams,
            coupled,
            mapping,
        })
    }

    /// For each channel in the order of WAVE files, which one of these it is, and
    /// the speakers of a WAVE file. Without a mapping to speakers, the order stays
    /// and there are none.
    pub fn wave_order(&self) -> (Vec<usize>, u32) {
        let (order, mask): (&[usize], u32) = match (self.family, self.channels) {
            (0 | 1, 1) => (&[0], 0x4),
            (0 | 1, 2) => (&[0, 1], 0x3),
            (1, 3) => (&[0, 2, 1], 0x7),
            (1, 4) => (&[0, 1, 2, 3], 0x33),
            (1, 5) => (&[0, 2, 1, 3, 4], 0x37),
            (1, 6) => (&[0, 2, 1, 5, 3, 4], 0x3F),
            (1, 7) => (&[0, 2, 1, 6, 5, 3, 4], 0x70F),
            (1, 8) => (&[0, 2, 1, 7, 5, 6, 3, 4], 0x63F),
            _ => return ((0..self.channels).collect(), 0),
        };
        (order.to_vec(), mask)
    }
}

const TRUNCATED: Error = Error::Malformed("truncated identification header");

/// The channel mapping table.
fn read_table(table: &[u8], channels: usize, family: u8) -> Result<(usize, usize, Mapping), Error> {
    let &[streams, coupled, ref rest @ ..] = table else {
        return Err(TRUNCATED);
    };
    let (streams, coupled) = (usize::from(streams), usize::from(coupled));
    let decoded = streams + coupled;
    if streams == 0 || coupled > streams || decoded > 255 {
        return Err(Error::Malformed("numbers of streams"));
    }
    if family == 3 {
        // Column after column, in Q15.
        let size = 2 * decoded * channels;
        let matrix = rest.get(..size).ok_or(TRUNCATED)?;
        let at = |row: usize, column: usize| {
            let at = 2 * (column * channels + row);
            f32::from(i16::from_le_bytes([matrix[at], matrix[at + 1]])) / 32768.0
        };
        let rows = (0..channels).flat_map(|row| (0..decoded).map(move |column| at(row, column)));
        return Ok((streams, coupled, Mapping::Matrix(rows.collect())));
    }
    let indices = rest.get(..channels).ok_or(TRUNCATED)?;
    let channel = |&index: &u8| match usize::from(index) {
        255 => Ok(None),
        index if index < decoded => Ok(Some(index)),
        _ => Err(Error::Malformed("channel of no stream")),
    };
    let mapping = indices.iter().map(channel).collect::<Result<_, _>>()?;
    Ok((streams, coupled, Mapping::Channels(mapping)))
}

/// Full spheres of order 0 to 14, and maybe two channels more (RFC 8486,
/// section 3.3).
fn is_ambisonic(channels: usize) -> bool {
    (1..=15).any(|n| channels == n * n || channels == n * n + 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(channels: u8, family: u8, table: &[u8]) -> Result<Head, Error> {
        let fixed = [channels, 0x38, 1, 0x44, 0xAC, 0, 0, 0, 0xFF, family];
        Head::parse(&[b"OpusHead\x01", &fixed[..], table].concat())
    }

    #[test]
    fn fields_in_both_orders() {
        let ogg = head(2, 0, &[]).unwrap();
        assert_eq!(
            (ogg.channels, ogg.pre_skip, ogg.input_rate),
            (2, 312, 44100)
        );
        assert_eq!((ogg.gain, ogg.streams, ogg.coupled), (-256, 1, 1));
        let mp4 = Head::parse_box(&[0, 2, 1, 0x38, 0, 0, 0xAC, 0x44, 0xFF, 0, 0]);
        assert_eq!(mp4, Ok(ogg));
    }

    #[test]
    fn tables() {
        let surround = head(6, 1, &[4, 2, 0, 4, 1, 2, 3, 5]).unwrap();
        assert_eq!((surround.streams, surround.coupled), (4, 2));
        assert_eq!(surround.wave_order().1, 0x3F);
        let silent = head(2, 255, &[1, 0, 255, 0]).unwrap();
        assert_eq!(silent.mapping, Mapping::Channels(vec![None, Some(0)]));
        let matrix = [1, 1, 0, 64, 0, 0, 0, 0, 0, 192, 0, 32, 0, 0];
        let ambisonic = head(3, 3, &matrix).unwrap();
        let expected = vec![0.5, -0.5, 0.0, 0.25, 0.0, 0.0];
        assert_eq!(ambisonic.mapping, Mapping::Matrix(expected));
    }

    #[test]
    fn broken_headers() {
        let broken = [
            head(0, 0, &[]),
            head(3, 0, &[]),
            head(9, 1, &[5, 4, 0, 1, 2, 3, 4, 5, 6, 7, 8]),
            head(2, 1, &[1, 1, 0]),
            head(2, 1, &[0, 0, 0, 1]),
            head(2, 1, &[1, 2, 0, 1]),
            head(2, 1, &[1, 1, 0, 2]),
            head(5, 2, &[5, 0, 0, 1, 2, 3, 4]),
            head(4, 3, &[4, 0, 1, 1]),
            Head::parse(b"OpusHead\x01\x02"),
            Head::parse(b"OpusTags"),
        ];
        for result in broken {
            assert!(matches!(result, Err(Error::Malformed(_))), "{result:?}");
        }
        let other = head(2, 77, &[1, 1, 0, 1]);
        assert_eq!(other, Err(Error::Unsupported("channel mapping family")));
    }
}
