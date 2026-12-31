//! Which packets of a sound can stay when a video is cut.
//!
//! A packet can have sound from around its own time, and none of what was cut away may
//! be in the new file. So only codecs that are known here are copied at a cut, and
//! only when each packet near it is as long as its own header says. All others are
//! coded again, or the video cannot be cut with its sound.
//!
//! | Codec | Before its time | After it | What is done |
//! |---|---|---|---|
//! | uncompressed, one sample per moment | - | - | cut to the moment |
//! | ALAC, FLAC | - | - | packets inside are kept |
//! | AAC-LC | - | 1024 samples, as windows overlap | packets at a cut are coded again |
//! | HE-AAC v1, v2 | - | overlap, and the delay of the high tones | two more packets go |
//! | MP3 | - | 1056 samples of its filters, and bytes of later frames | what ends before that is kept, and those bytes become zero |
//! | MPEG layer II | - | 480 samples of its filters | the same |
//! | AC-3, E-AC-3 | - | 256 samples of overlap | the same |
//! | Opus, one stream | a copy of the packet before (LBRR), 1 s in the padding (DRED) | 2.5 ms of overlap | one more packet goes, and padding becomes zero |
//!
//! Each of these was tried with files of real encoders that have loud tones around a
//! cut.

use std::fs::File;
use std::ops::Range;

use oc_mp4::hvcc::SampleEntry;

use crate::export::Source;
use crate::sound::ends_again;
use crate::trim::Edit;

/// Sound without compression, as MP4 and QuickTime name it: one sample for each
/// moment, which has nothing of any other.
const UNCOMPRESSED: [&[u8; 4]; 12] = [
    b"sowt", b"twos", b"lpcm", b"ipcm", b"fpcm", b"in24", b"in32", b"fl32", b"fl64", b"raw ", b"ulaw", b"alaw",
];

/// Whether a track has a sample of `size` bytes for each moment.
pub fn is_raw(entry: &SampleEntry, size: u32) -> bool {
    let channels = entry.channels.unwrap_or(0) as u32;
    let each = match &entry.fourcc {
        b"ulaw" | b"alaw" => 1,
        b"in24" => 3,
        b"in32" | b"fl32" => 4,
        b"fl64" => 8,
        // The field for it can be wrong for sizes that came with QuickTime 3.
        _ => size / channels.max(1),
    };
    UNCOMPRESSED.contains(&&entry.fourcc) && channels > 0 && (1..=8).contains(&each) && size == channels * each
}

/// The sound of a file, by what is known of its packets.
#[derive(Clone, Copy)]
pub enum Packets {
    Alac {
        /// Samples of a packet that does not say how many it has.
        frame: u32,
        rate: u32,
    },
    Flac,
    /// AAC-LC, of which single packets can be coded again.
    Aac(oc_aac::Config),
    /// By the rate of its lower half.
    HeAac(u32),
    Mpeg,
    Ac3,
    Opus,
    Unknown,
}

/// A part of the sound that packets are chosen for, in ticks of the track.
#[derive(Clone, Copy)]
pub struct Part {
    pub from: i64,
    pub to: i64,
    /// Whether nothing of what is before and after it may stay.
    pub clean: [bool; 2],
    pub timescale: u32,
    /// How far times can be off from being rounded.
    pub slack: i64,
}

/// What the header of a packet says.
#[derive(Clone, Debug, PartialEq)]
struct Head {
    samples: u32,
    rate: u32,
    /// Samples with other sound, before and after.
    reach: [u32; 2],
    /// Bytes that nobody needs.
    padding: Range<usize>,
}

/// No codec here has larger packets.
const MOST_BYTES: u32 = 1 << 20;
/// Packets are looked at for this long on each side of a cut, in seconds. Nothing
/// reaches further.
const NEAR: i64 = 2;

impl Packets {
    /// Of a track in an MP4 file.
    pub fn of(entry: &SampleEntry, timescale: u32) -> Packets {
        // The box with the configuration is after the entry's own type.
        let inner = |kind: &[u8]| {
            let raw = entry.raw.get(8..)?;
            let at = raw.windows(4).position(|w| w == kind)?;
            raw.get(at + 4..)
        };
        match &entry.fourcc {
            b"alac" => {
                // After the version: the length of frames, and the rate at its end.
                let word = |at: usize| Some(u32::from_be_bytes(inner(b"alac")?.get(at..at + 4)?.try_into().ok()?));
                match (word(4), word(24)) {
                    (Some(frame), Some(rate)) => Packets::Alac { frame, rate },
                    _ => Packets::Unknown,
                }
            }
            b"fLaC" => Packets::Flac,
            b".mp3" | b"mp3 " => Packets::Mpeg,
            b"ac-3" | b"ec-3" => Packets::Ac3,
            b"Opus" => Packets::opus(inner(b"dOps").and_then(|config| config.get(10..))),
            b"mp4a" => match (entry.object_type_indication(), entry.audio_specific_config()) {
                (Some(0x69 | 0x6B), _) => Packets::Mpeg,
                (Some(0xA5 | 0xA6), _) => Packets::Ac3,
                (Some(0x40 | 0x67), Some(config)) => Packets::aac(config, timescale),
                _ => Packets::Unknown,
            },
            _ => Packets::Unknown,
        }
    }

    pub fn aac(configuration: &[u8], timescale: u32) -> Packets {
        // An extension says whether there are high tones as in HE-AAC (14496-3, 1.6.5).
        let more = matches!(configuration.get(2..5), Some([0x56, 0xE5, flags]) if flags & 0x80 != 0);
        let object_type = configuration.first().map_or(0, |v| v >> 3);
        match (object_type, oc_aac::parse_core_config(configuration)) {
            (2, Ok(config)) if !more && config.sample_rate == timescale => Packets::Aac(config),
            (2, Ok(config)) if more => Packets::HeAac(config.sample_rate),
            (5 | 29, Ok(config)) => Packets::HeAac(config.sample_rate),
            _ => Packets::Unknown,
        }
    }

    /// `mapping` is the channel mapping of the header, from its family on.
    pub fn opus(mapping: Option<&[u8]>) -> Packets {
        // Several streams in a packet have other lengths (RFC 7845, 5.1.1).
        match mapping {
            Some([0, ..]) | Some([_, 1, ..]) => Packets::Opus,
            _ => Packets::Unknown,
        }
    }

    /// Chooses the packets of a part of `src`. The first can be later than its start.
    /// `None` when something of the rest could be in them.
    pub fn choose(self, src: &str, samples: Vec<Source>, part: Part) -> Option<Vec<Source>> {
        if part.clean == [false; 2] {
            // As it is, with what the source has around it.
            let begin = before(&samples, part.from);
            let end = samples.partition_point(|s| s.at < part.to);
            return Some(samples.into_iter().take(end).skip(begin).collect());
        }
        let mut file = File::open(src).ok()?;
        match self {
            Packets::Unknown => None,
            Packets::Aac(config) => ends_again(&mut file, config, &samples, part),
            _ => self.inside(&mut file, samples, part),
        }
    }

    /// Only packets that have nothing of what is outside.
    fn inside(self, file: &mut File, samples: Vec<Source>, part: Part) -> Option<Vec<Source>> {
        let near = NEAR * part.timescale as i64;
        let first = if part.clean[0] { samples.partition_point(|s| s.at < part.from) } else { before(&samples, part.from) };
        let last = samples.partition_point(|s| s.at < part.to);
        let mut look = |index: usize| {
            let source = &samples[index];
            let data = read(file, source)?;
            let head = self.head(&data)?;
            let ticks = |samples: u32| {
                let exact = samples as i64 * part.timescale as i64;
                (exact + head.rate as i64 - 1) / head.rate.max(1) as i64
            };
            let (length, given) = (ticks(head.samples), source.sample.duration as i64);
            // The last packet of a track can be shown for less than it has.
            let agrees = (given > 0 && (given - length).abs() <= part.slack) || (index + 1 == samples.len() && given < length);
            (agrees && length > 3 * part.slack).then(|| {
                let [before, after] = head.reach.map(ticks);
                (source.at - before - part.slack >= part.from, source.at + length + after + part.slack <= part.to, head.padding)
            })
        };
        let mut edits: Vec<(usize, Range<usize>)> = Vec::new();
        let mut begin = first;
        if part.clean[0] {
            begin = last;
            for index in (first..last).take_while(|&index| samples[index].at < part.from.saturating_add(near)) {
                let (after_the_cut, _, padding) = look(index)?;
                if after_the_cut {
                    begin = begin.min(index);
                    if !padding.is_empty() {
                        edits.push((index, padding));
                    }
                }
            }
        }
        let mut end = last;
        if part.clean[1] {
            end = first;
            for index in (first..last).rev().take_while(|&index| samples[index].at >= part.to.saturating_sub(near)) {
                if look(index)?.1 {
                    end = end.max(index + 1);
                }
            }
        }
        if begin >= end {
            return Some(Vec::new());
        }
        // Data is in the frames before in the file, whatever a table says.
        let ordered = samples.windows(2).all(|pair| pair[0].offset < pair[1].offset);
        if matches!(self, Packets::Mpeg) && !ordered {
            return None;
        }
        let borrowed = match (self, part.clean[1].then(|| samples.get(end)).flatten()) {
            (Packets::Mpeg, Some(next)) => Mpeg::of(&read(file, next)?)?.borrowed,
            _ => 0,
        };
        let mut kept: Vec<Source> = samples.into_iter().take(end).skip(begin).collect();
        for (index, padding) in edits {
            if let Some(source) = index.checked_sub(begin).and_then(|index| kept.get_mut(index)) {
                source.edit = Some(Box::new(Edit::Blank(padding)));
            }
        }
        lend_nothing(file, &mut kept, borrowed)?;
        Some(kept)
    }

    fn head(self, packet: &[u8]) -> Option<Head> {
        let none = packet.len()..packet.len();
        Some(match self {
            Packets::Alac { frame, rate } => {
                // Whether it has its own length is bit 19, and that follows bit 23.
                let samples = match packet.get(2)? & 0x10 {
                    0 => frame,
                    _ => {
                        let bits = packet.get(2..7)?.iter().fold(0u64, |sum, &v| sum << 8 | v as u64);
                        (bits >> 1) as u32
                    }
                };
                Head { samples: Some(samples).filter(|&n| n <= frame)?, rate, reach: [0, 0], padding: none }
            }
            Packets::Flac => flac(packet)?,
            Packets::HeAac(rate) => Head { samples: 1024, rate, reach: [0, 2 * 1024], padding: none },
            Packets::Mpeg => {
                let frame = Mpeg::of(packet).filter(|frame| frame.size == packet.len())?;
                let after = if frame.layer == 3 { 1056 } else { 480 };
                Head { samples: frame.samples, rate: frame.rate, reach: [0, after], padding: none }
            }
            Packets::Ac3 => ac3(packet)?,
            Packets::Opus => {
                let samples = opus_samples(packet)?;
                Head { samples, rate: 48_000, reach: [samples.max(960), 120], padding: opus_padding(packet)? }
            }
            Packets::Aac(_) | Packets::Unknown => return None,
        })
    }
}

/// The packet before the one at a time, which decoders need to begin with.
fn before(samples: &[Source], time: i64) -> usize {
    let after = samples.partition_point(|s| s.at <= time);
    let Some(there) = after.checked_sub(1).map(|index| samples[index].at) else { return 0 };
    samples.partition_point(|s| s.at < there).saturating_sub(1)
}

fn read(file: &mut File, source: &Source) -> Option<Vec<u8>> {
    let size = Some(source.size).filter(|size| (1..=MOST_BYTES).contains(size))?;
    oc_mp4::read_at(file, source.offset, size as usize).ok()
}

/// A frame of MP3 can have data of later ones, up to 511 bytes in several frames. The
/// last `borrowed` bytes before the first frame that goes are such.
fn lend_nothing(file: &mut File, kept: &mut [Source], mut borrowed: usize) -> Option<()> {
    for source in kept.iter_mut().rev() {
        if borrowed == 0 {
            break;
        }
        let frame = Mpeg::of(&read(file, source)?)?;
        let main = frame.size.checked_sub(frame.head)?;
        let count = main.min(borrowed);
        source.edit = Some(Box::new(Edit::Blank(frame.size - count..frame.size)));
        borrowed -= count;
    }
    Some(())
}

/// A frame of MPEG audio, layers II and III (ISO/IEC 11172-3, 2.4.1; 13818-3, 2.4.1).
struct Mpeg {
    layer: u8,
    samples: u32,
    rate: u32,
    size: usize,
    /// Bytes before the main data of layer III.
    head: usize,
    /// How many bytes of the main data are in frames before this one.
    borrowed: usize,
}

impl Mpeg {
    fn of(frame: &[u8]) -> Option<Mpeg> {
        let &[0xFF, second, third, fourth, ..] = frame else { return None };
        let (version, layer) = (second >> 3 & 3, 4 - (second >> 1 & 3));
        let index = (third >> 2 & 3) as usize;
        if second < 0xE0 || version == 1 || !(2..=3).contains(&layer) || index == 3 {
            return None;
        }
        let first = version == 3;
        let kbits: [u32; 14] = match (first, layer) {
            (true, 2) => [32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
            (true, _) => [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
            (false, _) => [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        };
        let kbits = *kbits.get((third as usize >> 4).checked_sub(1)?)?;
        let rate = [44_100, 48_000, 32_000][index] >> [2, 0, 1, 0][version as usize];
        let samples = if first || layer == 2 { 1152 } else { 576 };
        let size = (samples / 8 * kbits * 1000 / rate + (third as u32 >> 1 & 1)) as usize;
        let mut frame_ = Mpeg { layer, samples, rate, size, head: 4, borrowed: 0 };
        if layer == 3 {
            let side = 4 + 2 * (second & 1 == 0) as usize;
            let (a, b) = (*frame.get(side)? as usize, *frame.get(side + 1)? as usize);
            frame_.borrowed = if first { a << 1 | b >> 7 } else { a };
            frame_.head = side
                + match (first, fourth >> 6 == 3) {
                    (true, false) => 32,
                    (true, true) | (false, false) => 17,
                    (false, true) => 9,
                };
        }
        Some(frame_)
    }
}

/// The frames of AC-3 or E-AC-3 in a packet (ETSI TS 102 366, 4.4.1 and E.1.3.1).
fn ac3(packet: &[u8]) -> Option<Head> {
    let (mut blocks, mut rate) = (0, 0);
    let mut rest = packet;
    while !rest.is_empty() {
        let &[0x0B, 0x77, a, b, c, d, ..] = rest else { return None };
        let size = if d >> 3 <= 10 {
            const KBITS: [u32; 19] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
            let kbits = *KBITS.get(c as usize >> 1 & 31)?;
            rate = *[48_000, 44_100, 32_000].get(c as usize >> 6)?;
            blocks += 6;
            // The low bit is a word more at 44.1 kHz.
            let more = if rate == 44_100 { c as u32 & 1 } else { 0 };
            2 * (kbits * 1000 * 96 / rate + more) as usize
        } else {
            let half = c >> 6 == 3;
            let index = if half { c >> 4 & 3 } else { c >> 6 };
            rate = [48_000, 44_100, 32_000].get(index as usize)? >> half as u32;
            // Others belong to the first stream, or are parts of it.
            if a >> 6 != 1 && a >> 3 & 7 == 0 {
                blocks += if half { 6 } else { [1, 2, 3, 6][c as usize >> 4 & 3] };
            }
            2 * ((a as usize & 7) << 8 | b as usize) + 2
        };
        rest = rest.get(size..)?;
    }
    Some(Head { samples: blocks * 256, rate, reach: [0, 256], padding: packet.len()..packet.len() })
}

/// The header of a frame (RFC 9639, 9.1).
fn flac(packet: &[u8]) -> Option<Head> {
    let &[0xFF, 0xF8 | 0xF9, sizes, _, number, ..] = packet else { return None };
    // The number of the frame is coded like a letter in UTF-8.
    let after = 4 + (number.leading_ones() as usize).max(1);
    let byte = |at: usize| packet.get(after + at).map(|&v| v as u32);
    let word = |at: usize| Some(byte(at)? << 8 | byte(at + 1)?);
    let (samples, next) = match sizes >> 4 {
        1 => (192, 0),
        n @ 2..=5 => (576 << (n - 2), 0),
        6 => (byte(0)? + 1, 1),
        7 => (word(0)? + 1, 2),
        n @ 8..=15 => (256 << (n - 8), 0),
        _ => return None,
    };
    let rate = match sizes & 15 {
        n @ 1..=11 => {
            [88_200, 176_400, 192_000, 8000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000][n as usize - 1]
        }
        12 => byte(next)? * 1000,
        13 => word(next)?,
        14 => word(next)? * 10,
        _ => return None,
    };
    (rate > 0).then_some(Head { samples, rate, reach: [0, 0], padding: packet.len()..packet.len() })
}

/// Samples at 48 kHz (RFC 6716, 3.1 and 3.2).
fn opus_samples(packet: &[u8]) -> Option<u32> {
    let toc = *packet.first()?;
    let frame = match toc >> 3 {
        n @ 0..=11 => [480, 960, 1920, 2880][n as usize & 3],
        n @ 12..=15 => [480, 960][n as usize & 1],
        n => [120, 240, 480, 960][n as usize & 3],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => *packet.get(1)? as u32 & 63,
    };
    Some(frame * count).filter(|samples| (1..=5760).contains(samples))
}

/// The padding at the end of a packet, which is zero for all that do not know what is
/// in it (RFC 6716, 3.2.5).
fn opus_padding(packet: &[u8]) -> Option<Range<usize>> {
    let end = packet.len();
    if packet.first()? & 3 != 3 || packet.get(1)? & 0x40 == 0 {
        return Some(end..end);
    }
    let (mut at, mut size) = (2, 0);
    loop {
        let v = *packet.get(at)? as usize;
        at += 1;
        size += v.min(254);
        if v < 255 {
            break;
        }
    }
    Some(end.checked_sub(size).filter(|&start| start >= at)?..end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mp4_writer::Sample;

    const PCM: &[u8] = &[0, 0, 0, 0];

    fn entry(kind: &[u8; 4], object_type: u8, config: &[u8]) -> SampleEntry {
        let mut entry = crate::export::mpeg_sound_entry(object_type, config, 2, 48_000);
        entry[4..8].copy_from_slice(kind);
        SampleEntry::parse_sound(&entry[4..]).unwrap()
    }

    #[test]
    fn only_known_sound_is_cut_by_packets() {
        // AAC Main, LTP, ELD and USAC, MP3 in MPEG-4 (34), an escaped type, 960 samples.
        let configs: [&[u8]; 6] =
            [&[0x0A, 0x10], &[0x22, 0x10], &[0xF8, 0xE6, 0x20, 0], &[0xF9, 0x46, 0x20, 0], &[0xF8, 0x46, 0x20], &[0x12, 0x14]];
        for config in configs {
            assert!(matches!(Packets::of(&entry(b"mp4a", 0x40, config), 44_100), Packets::Unknown), "{config:x?}");
        }
        for kind in [b"samr", b"sawb", b"ima4", b"ms\0\x02", b"agsm", b"dtsc", b"mlpa", b"ac-4", b"mhm1", b"Opus", b"alac", b"zzzz"] {
            assert!(matches!(Packets::of(&entry(kind, 0, &[]), 44_100), Packets::Unknown), "{kind:?}");
        }
        assert!(matches!(Packets::of(&entry(b"mp4a", 0xDD, &[]), 44_100), Packets::Unknown));
        assert!(matches!(Packets::of(&entry(b"mp4a", 0x40, &[0x12, 0x10]), 44_100), Packets::Aac(_)));
        // Times in other units than samples.
        assert!(matches!(Packets::of(&entry(b"mp4a", 0x40, &[0x12, 0x10]), 1000), Packets::Unknown));
        // HE-AAC in its three ways of saying so.
        for config in [&[0x2B, 0x92, 0x08, 0][..], &[0xEB, 0x92, 0x08, 0], &[0x13, 0x90, 0x56, 0xE5, 0xA0]] {
            assert!(matches!(Packets::of(&entry(b"mp4a", 0x40, config), 44_100), Packets::HeAac(22_050)), "{config:x?}");
        }
        assert!(matches!(Packets::opus(Some(&[1, 1, 1])), Packets::Opus));
        assert!(matches!(Packets::opus(Some(&[1, 4, 2])), Packets::Unknown));
        // Two channels of 16 bits, and what has not a sample for each moment.
        assert!(is_raw(&entry(b"sowt", 0, PCM), 4) && is_raw(&entry(b"in24", 0, PCM), 6) && is_raw(&entry(b"ulaw", 0, PCM), 2));
        assert!(!is_raw(&entry(b"sowt", 0, PCM), 1) && !is_raw(&entry(b"in24", 0, PCM), 4) && !is_raw(&entry(b"ulaw", 0, PCM), 160));
        assert!(!is_raw(&entry(b"samr", 0, PCM), 4) && !is_raw(&entry(b"ima4", 0, PCM), 2));
    }

    #[test]
    fn lengths_are_those_of_the_packets() {
        // SILK of 60 ms, CELT of 2.5 ms, two and three frames.
        for (packet, samples) in [(&[0x18][..], 2880), (&[0x80], 120), (&[0xF9], 1920), (&[0x43, 3], 1440), (&[0xFB, 48], 0), (&[0xFB, 0], 0)] {
            assert_eq!(opus_samples(packet), Some(samples).filter(|&n| n > 0), "{packet:?}");
        }
        assert_eq!(opus_padding(&[0xFC, 1, 2]), Some(3..3));
        assert_eq!(opus_padding(&[0xFF, 0x01, 5, 6]), Some(4..4));
        assert_eq!(opus_padding(&[0xFF, 0x41, 2, 5, 6, 7]), Some(4..6));
        let long = [&[0xFF, 0x41, 255, 1][..], &[9; 300]].concat();
        assert_eq!(opus_padding(&long), Some(304 - 255..304));
        for bad in [&[][..], &[0xFF], &[0xFF, 0x41], &[0xFF, 0x41, 9, 1], &[0xFF, 0x41, 255]] {
            assert_eq!(opus_padding(bad), None, "{bad:?}");
        }
        // One and two frames of AC-3 with 384 kbit/s at 48 kHz.
        let frame = [&[0x0B, 0x77, 0, 0, 0x1C, 0x40][..], &[0; 1530]].concat();
        assert_eq!(ac3(&frame).unwrap().samples, 1536);
        assert_eq!(ac3(&[&frame[..], &frame].concat()).unwrap().samples, 3072);
        assert_eq!(ac3(&frame[..1500]), None);
        // An ALAC packet with its own length.
        let alac = Packets::Alac { frame: 4096, rate: 44_100 };
        assert_eq!(alac.head(&[0, 0, 0, 0]).unwrap().samples, 4096);
        assert_eq!(alac.head(&[0, 0, 0x10, 0, 0, 0x02, 0]).unwrap().samples, 256);
        assert_eq!(alac.head(&[0, 0, 0x10, 0, 0x40, 0, 0]), None);
        assert_eq!(flac(&[0xFF, 0xF8, 0xC9, 0x18, 0, 0]).map(|head| (head.samples, head.rate)), Some((4096, 44_100)));
        assert_eq!(flac(&[0xFF, 0xF8, 0x7C, 0x18, 0xC2, 0x80, 0x03, 0xFF, 48]).map(|head| (head.samples, head.rate)), Some((1024, 48_000)));
    }

    /// Packets of a file with the same content.
    fn repeated(name: &str, packet: &[u8], count: i64, duration: u32) -> (String, Vec<Source>) {
        let path = std::env::temp_dir().join(format!("oc-packets-{name}-{}", std::process::id()));
        std::fs::write(&path, packet.repeat(count as usize)).unwrap();
        let sample = Sample { count: 1, duration, offset: 0, sync: true };
        let source = |i: i64| Source {
            offset: i as u64 * packet.len() as u64,
            size: packet.len() as u32,
            sample,
            at: i * duration as i64,
            edit: None,
        };
        (path.to_str().unwrap().to_string(), (0..count).map(source).collect())
    }

    const PART: Part = Part { from: 96_000, to: 480_000, clean: [true; 2], timescale: 48_000, slack: 1 };

    #[test]
    fn older_sound_in_the_padding_of_opus_is_not_kept() {
        // 20 ms with 60 bytes of padding.
        let packet = [&[0xFF, 0x41, 60][..], &[7; 37], &[0xDD; 60]].concat();
        let (path, samples) = repeated("padding", &packet, 600, 960);
        let kept = Packets::Opus.choose(&path, samples, PART).unwrap();
        // The first one could have a copy of the packet before it, and the last one
        // 2.5 ms of the next.
        assert_eq!((kept[0].at, kept.last().unwrap().at), (96_960 + 960, 480_000 - 2 * 960));
        for source in kept.iter().take_while(|s| s.at < 96_000 + 48_000) {
            let data = source.edit.as_ref().unwrap().apply(packet.clone()).unwrap();
            assert_eq!(data, [&packet[..40], &[0; 60]].concat());
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_table_that_does_not_agree_with_the_packets_is_not_believed() {
        let (path, good) = repeated("table", &[0xFC, 1, 2, 3], 600, 960);
        let choose = |samples: &[Source]| Packets::Opus.choose(&path, samples.to_vec(), PART);
        assert!(choose(&good).is_some());
        // Nothing of the durations near a cut may be zero or wrong, on both sides.
        for (at, duration) in [(499, 0), (497, 0), (497, 958), (450, 970), (110, 0), (102, 480), (120, 1920)] {
            let mut bad = good.clone();
            bad[at].sample.duration = duration;
            let mut time = 0;
            for source in &mut bad {
                source.at = time;
                time += source.sample.duration as i64;
            }
            assert!(choose(&bad).is_none(), "{at} {duration}");
        }
        // A thousand packets at one time, as with lacing.
        let mut bad = good.clone();
        bad[300..].iter_mut().for_each(|s| s.at = 479_000);
        bad[300..].iter_mut().for_each(|s| s.sample.duration = 0);
        assert!(choose(&bad).is_none());
        // Rounded to milliseconds, a packet has to stay away from the cut by one more.
        let rounded = Part { slack: 49, ..PART };
        let kept = Packets::Opus.choose(&path, good, rounded).unwrap();
        assert_eq!(kept[0].at, 96_960 + 960);
        // Too large to be a packet, or not in the file at all.
        for size in [0, u32::MAX, 1 << 21] {
            let (_, mut bad) = repeated("table", &[0xFC, 1, 2, 3], 600, 960);
            bad[495].size = size;
            assert!(choose(&bad).is_none());
        }
        std::fs::remove_file(path).unwrap();
    }
}
