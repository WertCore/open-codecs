//! The sound of an exported video. It is copied where it can be; packets that hold
//! sound from both sides of a cut are coded again without the part that was cut
//! away. With another volume, or of a kind that MP4 files do not have, all of it is
//! coded again as AAC-LC.

use std::fs::File;

use oc_aac_enc::{Encoder, FrameEncoder, Sequence, Window};
use oc_mp4::hvcc::SampleEntry;
use oc_player::Player;

use crate::export::{failed, mpeg_sound_entry, Copier, Source};
use crate::mp4_writer::{Mp4Writer, Presented, Sample, TrackInfo};
use crate::trim::Edit;

/// What the message of an error starts with when the volume of a sound cannot be
/// changed, as it is not decoded here.
pub const SOUND_VOLUME: &str = "EXPORT_SOUND_VOLUME";

/// Bits per second of a channel.
const BITRATE: u32 = 160_000;
const FRAME: i64 = oc_aac_enc::FRAME as i64;

/// Sound without compression, as MP4 and QuickTime name it: one sample for each
/// moment, which has nothing of any other.
pub const UNCOMPRESSED: [&[u8; 4]; 12] = [
    b"sowt", b"twos", b"lpcm", b"ipcm", b"fpcm", b"in24", b"in32", b"fl32", b"fl64", b"raw ", b"ulaw", b"alaw",
];

/// How far the sound in a packet reaches over its own time.
#[derive(Clone, Copy, Default)]
pub struct Reach {
    /// Before it and after it, in durations of the packet.
    packets: [i64; 2],
    /// And in microseconds.
    micros: [i64; 2],
}

/// How sound is cut. What a packet has of the time around it, by codec:
///
/// | Codec | Before its time | After it | Rule |
/// |---|---|---|---|
/// | uncompressed, one sample per moment | - | - | cut to the moment |
/// | ALAC, FLAC | - | - | whole packets inside |
/// | AAC-LC | - | 1024 samples, as windows overlap | packets at a cut are coded again |
/// | HE-AAC | - | 2 packets: overlap, delay of the high tones | packets that end before that |
/// | other AAC | - | 3 packets, as AAC-ELD has long windows | the same |
/// | MP3 | - | 1056 samples of its filters | the same, and bytes of later frames become zero |
/// | MP2, MP1 | - | 480 samples of the filters | the same without bytes, as there are none |
/// | AC-3, E-AC-3 | - | 256 samples of overlap | 8 ms, which is that at 32 kHz |
/// | Opus | a copy of the packet before (LBRR), 1 s in the padding (DRED) | 2.5 ms of overlap | one packet, 4 ms; padding becomes zero |
/// | AMR, AMR-WB | 8 frames in the noise of pauses | 5 ms that its filters are made from | 160 ms, 10 ms |
/// | IMA and Microsoft ADPCM, GSM | the last samples, to go on from | - | one packet |
///
/// All others, such as Vorbis, DTS, TrueHD, AC-4 and MPEG-H, are coded again if they
/// can be decoded, and otherwise the video cannot be cut with its sound.
#[derive(Clone, Copy)]
pub enum Packets<'a> {
    Reach(Reach),
    /// AAC-LC in this file, of which single packets can be coded again.
    Aac(&'a str, oc_aac::Config),
    Mp3(&'a str),
    Opus(&'a str),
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
}

impl<'a> Packets<'a> {
    /// Of a track in an MP4 file.
    pub fn of(src: &'a str, entry: &SampleEntry, timescale: u32) -> Packets<'a> {
        let reach = |packets, micros| Packets::Reach(Reach { packets, micros });
        const AC3: [i64; 2] = [0, 8000];
        match &entry.fourcc {
            kind if UNCOMPRESSED.contains(&kind) => reach([0, 0], [0, 0]),
            b"alac" | b"fLaC" => reach([0, 0], [0, 0]),
            b".mp3" | b"mp3 " => Packets::Mp3(src),
            b"mp4a" => match (entry.object_type_indication(), entry.audio_specific_config()) {
                (Some(0x69 | 0x6B), _) => Packets::Mp3(src),
                (Some(0xA5 | 0xA6), _) => reach([0, 0], AC3),
                (Some(0x40 | 0x66..=0x68), Some(config)) => Packets::aac(src, config, timescale),
                _ => Packets::Unknown,
            },
            b"ac-3" | b"ec-3" => reach([0, 0], AC3),
            b"Opus" => {
                let config = entry.raw.windows(4).position(|w| w == b"dOps").map(|at| at + 4);
                Packets::opus(src, config.and_then(|at| entry.raw.get(at + 10..)))
            }
            b"samr" | b"sawb" => reach([0, 0], [160_000, 10_000]),
            b"ima4" | b"ms\0\x02" | b"ms\0\x11" | b"agsm" | b"ms\0\x31" => reach([1, 0], [0, 0]),
            _ => Packets::Unknown,
        }
    }

    pub fn aac(src: &'a str, configuration: &[u8], timescale: u32) -> Packets<'a> {
        // An extension says whether there are high tones as in HE-AAC (14496-3, 1.6.5).
        let more = matches!(configuration.get(2..5), Some([0x56, 0xE5, flags]) if flags & 0x80 != 0);
        match oc_aac::parse_audio_specific_config(configuration) {
            Ok(config) if !more && config.sample_rate == timescale => Packets::Aac(src, config),
            // LC and the types of HE-AAC.
            _ if matches!(configuration.first().map(|v| v >> 3), Some(2 | 5 | 29)) => Packets::Reach(HE_AAC),
            _ => Packets::Reach(Reach { packets: [0, 3], micros: [0, 0] }),
        }
    }

    /// `mapping` is the channel mapping of the header, from its family on.
    pub fn opus(src: &'a str, mapping: Option<&[u8]>) -> Packets<'a> {
        // Several streams in a packet have other lengths (RFC 7845, 5.1.1).
        match mapping {
            Some([0, ..]) | Some([_, 1, ..]) => Packets::Opus(src),
            _ => Packets::Unknown,
        }
    }

    /// Chooses the packets of a part. The first can be later than its start. `None`
    /// when something of the rest would be in them.
    pub fn choose(self, samples: Vec<Source>, part: Part) -> Option<Vec<Source>> {
        match self {
            // As it is, with what the source has around it.
            _ if part.clean == [false; 2] => Some(chosen(samples, part, Reach::default())),
            Packets::Reach(reach) => Some(chosen(samples, part, reach)),
            Packets::Aac(src, config) => {
                ends_again(src, config, &samples, part).or_else(|| Some(chosen(samples, part, HE_AAC)))
            }
            Packets::Mp3(src) => mp3(src, samples, part),
            Packets::Opus(src) => opus(src, samples, part),
            Packets::Unknown => None,
        }
    }
}

/// Also of files that do not say that they are.
const HE_AAC: Reach = Reach { packets: [0, 2], micros: [0, 0] };

/// Only packets that have nothing of what is outside.
fn chosen(samples: Vec<Source>, part: Part, reach: Reach) -> Vec<Source> {
    let ticks = |micros: i64| ((micros as i128 * part.timescale as i128 + 999_999) / 1_000_000) as i64;
    let duration = |s: &Source| s.sample.duration as i64;
    // Decoding needs the packet before the first, where that is allowed.
    let begin = if part.clean[0] {
        let inside = |s: &Source| s.at - duration(s) * reach.packets[0] - ticks(reach.micros[0]) >= part.from;
        samples.iter().position(inside)
    } else {
        Some(samples.iter().rposition(|s| s.at <= part.from).unwrap_or(0).saturating_sub(1))
    };
    let inside = |s: &Source| {
        let end = s.at + duration(s) * (1 + reach.packets[1]) + ticks(reach.micros[1]);
        s.at < part.to && (!part.clean[1] || end <= part.to)
    };
    let end = samples.iter().rposition(inside).map_or(0, |last| last + 1);
    samples.into_iter().take(end).skip(begin.unwrap_or(end)).collect()
}

/// What the start of an MPEG audio frame says (ISO/IEC 11172-3, 2.4.1; 13818-3).
struct Mpeg {
    layer: u8,
    rate: u32,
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
        if second < 0xE0 || version == 1 || layer == 4 || index == 3 {
            return None;
        }
        let rate = [44_100, 48_000, 32_000][index] >> [2, 0, 1, 0][version as usize];
        let (first, mono) = (version == 3, fourth >> 6 == 3);
        let side = 4 + 2 * (second & 1 == 0) as usize;
        let size = match (first, mono) {
            (true, false) => 32,
            (true, true) | (false, false) => 17,
            (false, true) => 9,
        };
        let (a, b) = (*frame.get(side)? as usize, *frame.get(side + 1)? as usize);
        let borrowed = if first { a << 1 | b >> 7 } else { a };
        Some(Mpeg { layer, rate, head: side + size, borrowed })
    }
}

/// A frame of layer III can have data of later ones, up to 511 bytes in several
/// frames. At the end of a part these become zero.
fn mp3(src: &str, samples: Vec<Source>, part: Part) -> Option<Vec<Source>> {
    let mut file = File::open(src).ok()?;
    let mut read = |s: &Source| {
        // The largest frame has 2881 bytes.
        let size = Some(s.size as usize).filter(|&size| size <= 4096)?;
        oc_mp4::read_at(&mut file, s.offset, size).ok()
    };
    let first = Mpeg::of(&read(samples.first()?)?)?;
    let after = if first.layer == 3 { 1056 } else { 480 };
    let reach = Reach { packets: [0, 0], micros: [0, (after * 1_000_000 + first.rate as i64 - 1) / first.rate as i64] };
    let next = |kept: &[Source]| kept.last().and_then(|last| samples.iter().position(|s| s.at > last.at));
    let mut kept = chosen(samples.clone(), part, reach);
    let next = next(&kept).filter(|_| part.clean[1]);
    let Some(next) = next else { return Some(kept) };
    let frame = Mpeg::of(&read(&samples[next])?)?;
    let mut left = if frame.layer == 3 { frame.borrowed } else { 0 };
    for source in kept.iter_mut().rev() {
        if left == 0 {
            break;
        }
        let mut data = read(source)?;
        let head = Mpeg::of(&data).filter(|frame| frame.layer == 3)?.head;
        let main = data.get_mut(head..)?;
        let from = main.len().saturating_sub(left);
        left -= main.len() - from;
        main[from..].fill(0);
        source.edit = Some(Box::new(Edit::Made(data)));
    }
    Some(kept)
}

/// Packets can have the sound of up to a second before them in their padding, and at
/// low rates a copy of the packet before. Padding is zero for all that do not know
/// what is in it (RFC 6716, 3.2.5).
fn opus(src: &str, samples: Vec<Source>, part: Part) -> Option<Vec<Source>> {
    let mut kept = chosen(samples, part, Reach { packets: [1, 0], micros: [0, 4000] });
    if !part.clean[0] {
        return Some(kept);
    }
    let mut file = File::open(src).ok()?;
    let until = part.from + 2 * part.timescale as i64;
    for source in kept.iter_mut().take_while(|s| s.at < until) {
        // 48 frames of 1275 bytes, and padding.
        let size = Some(source.size as usize).filter(|&size| size <= 1 << 17)?;
        let mut data = oc_mp4::read_at(&mut file, source.offset, size).ok()?;
        let padding = opus_padding(&data)?;
        if data[padding.clone()].iter().any(|&v| v != 0) {
            data[padding].fill(0);
            source.edit = Some(Box::new(Edit::Made(data)));
        }
    }
    Some(kept)
}

/// The padding at the end of a packet. `None` for one that makes no sense.
fn opus_padding(packet: &[u8]) -> Option<std::ops::Range<usize>> {
    let end = packet.len();
    if packet.first().map_or(true, |toc| toc & 3 != 3) {
        return Some(end..end);
    }
    if packet.get(1)? & 0x40 == 0 {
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

/// The packets of a part, with those at its ends coded again. A window reaches over
/// the time of a packet and of the next one, so two at each end have something of
/// what is outside. `None` for streams that this cannot be done with.
fn ends_again(src: &str, config: oc_aac::Config, samples: &[Source], part: Part) -> Option<Vec<Source>> {
    let begin = samples.iter().rposition(|s| s.at <= part.from).unwrap_or(0).saturating_sub(1);
    let end = samples.iter().rposition(|s| s.at < part.to)? + 1;
    let mut out = samples.get(begin..end)?.to_vec();
    if out[..out.len().checked_sub(1)?].iter().any(|s| s.sample.duration as i64 != FRAME) {
        return None;
    }
    let mixed = |s: &Source| part.clean[0] && s.at < part.from || part.clean[1] && s.at + 2 * FRAME > part.to;
    let mut file = File::open(src).ok()?;
    let mut n = 0;
    while n < out.len() {
        let count = out[n..].iter().take_while(|s| mixed(s)).count();
        if count > 0 {
            let packets = begin + n..begin + n + count;
            for (made, data) in out[n..].iter_mut().zip(again(&mut file, config, samples, packets, part)?) {
                made.edit = Some(Box::new(Edit::Made(data)));
            }
        }
        n += count + 1;
    }
    Some(out)
}

/// Codes packets again with the windows they have, and silence outside of a part.
/// With the same windows they overlap with the packets around them as before.
fn again(
    file: &mut File,
    config: oc_aac::Config,
    samples: &[Source],
    packets: std::ops::Range<usize>,
    part: Part,
) -> Option<Vec<Vec<u8>>> {
    let channels = config.channels;
    let encoder = FrameEncoder::new(config.sample_rate, channels, BITRATE * channels as u32).ok()?;
    let mut encoder = encoder.with_margin(12.0);
    let mut decoder = oc_aac::Decoder::new(config).ok()?;
    let mut kaiser = vec![false; channels];
    let mut windows: Vec<Window> = Vec::new();
    // The time of the packet before, and of this one.
    let mut sound = vec![[0f32; 2048]; channels];
    let mut decoded = Vec::new();
    let mut out = Vec::with_capacity(packets.len());
    for index in packets.start.saturating_sub(1)..=packets.end {
        for sound in &mut sound {
            sound.copy_within(FRAME as usize.., 0);
            sound[FRAME as usize..].fill(0.0);
        }
        let before = std::mem::take(&mut windows);
        // After the last packet there is silence.
        if let Some(source) = samples.get(index) {
            // 6144 bits for each channel, and what is not sound.
            if source.size as usize > 768 * channels + 4096 {
                return None;
            }
            let data = oc_mp4::read_at(file, source.offset, source.size as usize).ok()?;
            decoded.clear();
            decoder.decode_frame(&data, &mut decoded).ok()?;
            for (n, frame) in decoded.chunks_exact(channels).enumerate() {
                if (part.from..part.to).contains(&(source.at + n as i64)) {
                    let channel = config.output_order().iter();
                    channel.zip(frame).for_each(|(&channel, &v)| sound[channel][FRAME as usize + n] = v);
                }
            }
            for (channel, last) in kaiser.iter_mut().enumerate() {
                let (sequence, shape) = decoder.window(channel);
                windows.push(Window { sequence: Sequence::new(sequence), kaiser: [*last, shape] });
                *last = shape;
            }
        }
        if index > packets.start {
            out.push(encoder.encode(&sound, &before).ok()?);
        }
    }
    Some(out)
}

/// Codes a part of a sound again.
pub struct Coder {
    player: Player,
    volume: f32,
    rate: u32,
    channels: u16,
    /// Samples of each channel to come.
    left: u64,
    taken: u64,
    written: u64,
    /// `None` after the last packet.
    encoder: Option<Encoder>,
    track: usize,
}

impl Coder {
    /// `None` for a sound that is not decoded here, or that AAC cannot have.
    pub fn new(src: &str, start_ns: i64, end_ns: i64, volume: f32) -> Option<Coder> {
        let mut player = Player::open_with_threads(src, 1).ok()?;
        let info = player.info().audio.clone()?;
        let (rate, channels) = (info.sample_rate, info.channels);
        let encoder = Encoder::new(rate, channels as usize, BITRATE * channels as u32).ok()?;
        player.seek_audio(start_ns).ok()?;
        let left = end_ns.saturating_sub(start_ns).max(0) as u128 * rate as u128 / 1_000_000_000;
        Some(Coder { player, volume, rate, channels, left: left as u64, taken: 0, written: 0, encoder: Some(encoder), track: 0 })
    }

    pub fn info(&self) -> Option<TrackInfo> {
        let configuration = self.encoder.as_ref()?.configuration();
        Some(TrackInfo {
            handler: *b"soun",
            timescale: self.rate,
            sample_entry: mpeg_sound_entry(0x40, &configuration, self.channels, self.rate),
            width: 0,
            height: 0,
            rotation: 0,
        })
    }

    fn until(&mut self, ns: i64, writer: &mut Mp4Writer) -> Result<(), String> {
        let ticks = ns as i128 * self.rate as i128 / 1_000_000_000;
        while (self.written as i128) < ticks {
            let Some(mut encoder) = self.encoder.take() else { break };
            let mut packets = Vec::new();
            let most = self.left.min(4096) as usize;
            let chunk = if most > 0 { self.player.next_audio(most).map_err(|error| format!("decode: {error}"))? } else { None };
            let done = match chunk.filter(|chunk| !chunk.samples.is_empty()) {
                Some(mut chunk) => {
                    chunk.samples.truncate(most * self.channels as usize);
                    chunk.samples.iter_mut().for_each(|v| *v *= self.volume);
                    self.left -= chunk.frames() as u64;
                    self.taken += chunk.frames() as u64;
                    let done = encoder.push(&chunk.samples, |packet| packets.push(packet));
                    self.encoder = Some(encoder);
                    done
                }
                None => encoder.finish(|packet| packets.push(packet)),
            };
            done.map_err(|error| format!("encode: {error}"))?;
            for packet in packets {
                let sample = Sample { count: 1, duration: FRAME as u32, offset: 0, sync: true };
                writer.sample(self.track, sample, &packet).map_err(failed("write export"))?;
                self.written += FRAME as u64;
            }
        }
        if self.encoder.is_none() {
            let duration_ns = (self.taken as i128 * 1_000_000_000 / self.rate as i128) as i64;
            writer.present(self.track, Presented { delay_ns: 0, start: oc_aac_enc::DELAY as i64, duration_ns });
        }
        Ok(())
    }
}

/// The sound of an export, on its way to the file.
pub enum Sound {
    Copy(Copier),
    Code(Box<Coder>),
}

impl Sound {
    pub fn begin(&mut self, track: usize, writer: &mut Mp4Writer) {
        match self {
            Sound::Copy(copier) => {
                copier.track = track;
                writer.present(track, copier.selection.presented);
            }
            Sound::Code(coder) => coder.track = track,
        }
    }

    /// Writes what begins before a time.
    pub fn until(&mut self, ns: i64, writer: &mut Mp4Writer) -> Result<(), String> {
        match self {
            Sound::Copy(copier) => copier.until(ns, writer),
            Sound::Code(coder) => coder.until(ns, writer),
        }
    }

    pub fn done(&self) -> bool {
        match self {
            Sound::Copy(copier) => copier.done(),
            Sound::Code(coder) => coder.encoder.is_none(),
        }
    }
}

/// Whether the sound of a video can be coded again. `None` when it has none.
pub fn can_code(src: &str) -> Option<bool> {
    let player = Player::open_with_threads(src, 1).ok()?;
    match &player.info().audio {
        Some(info) => Some(Encoder::new(info.sample_rate, info.channels as usize, BITRATE).is_ok()),
        None => player.audio_problem().map(|_| false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [bool; 2] = [true; 2];

    fn packets(count: i64, duration: u32) -> Vec<Source> {
        let sample = Sample { count: 1, duration, offset: 0, sync: true };
        (0..count).map(|i| Source { offset: 0, size: 100, sample, at: i * duration as i64, edit: None }).collect()
    }

    fn entry(kind: &[u8; 4], object_type: u8, config: &[u8]) -> SampleEntry {
        let mut entry = mpeg_sound_entry(object_type, config, 2, 48_000);
        entry[4..8].copy_from_slice(kind);
        SampleEntry::parse_sound(&entry[4..]).unwrap()
    }

    /// Times that packets of a codec can have when 1 to 2 seconds are kept.
    fn kept(kind: &[u8; 4], object_type: u8, config: &[u8], duration: u32, timescale: u32) -> Option<(i64, i64)> {
        let entry = entry(kind, object_type, config);
        let second = timescale as i64;
        let part = Part { from: second, to: 2 * second, clean: ALL, timescale };
        let kept = Packets::of("", &entry, timescale).choose(packets(4 * second / duration as i64, duration), part)?;
        let last = kept.last().unwrap();
        Some((kept[0].at, last.at + last.sample.duration as i64))
    }

    #[test]
    fn packets_with_sound_of_both_sides_of_a_cut_are_left_out() {
        // From the first packet that begins there to the last one that ends there.
        assert_eq!(kept(b"alac", 0, &[], 4096, 48_000), Some((12 * 4096, 23 * 4096)));
        assert_eq!(kept(b"fLaC", 0, &[], 4800, 48_000), Some((48_000, 96_000)));
        // The last packet would have 256 samples of overlap after the cut.
        assert_eq!(kept(b"ac-3", 0, &[], 1536, 48_000), Some((32 * 1536, 62 * 1536)));
        assert_eq!(kept(b"ec-3", 0, &[], 1500, 48_000), Some((48_000, 63 * 1500)));
        assert_eq!(kept(b"mp4a", 0xA5, &[], 1500, 48_000), Some((48_000, 63 * 1500)));
        assert_eq!(kept(b"samr", 0, &[], 160, 8000), Some((8000 + 8 * 160, 16_000 - 160)));
        assert_eq!(kept(b"sawb", 0, &[], 320, 16_000), Some((16_000 + 8 * 320, 32_000 - 320)));
        assert_eq!(kept(b"ima4", 0, &[], 64, 48_000), Some((48_000 + 64, 96_000)));
        // HE-AAC in its three ways of saying so, and AAC-ELD.
        for config in [&[0x2B, 0x11, 0x88, 0][..], &[0xEB, 0x11, 0x88, 0], &[0x13, 0x10, 0x56, 0xE5, 0x98]] {
            assert_eq!(kept(b"mp4a", 0x40, config, 2000, 48_000), Some((48_000, 96_000 - 2 * 2000)), "{config:x?}");
        }
        assert_eq!(kept(b"mp4a", 0x40, &[0xF8, 0xE6, 0x20, 0], 480, 48_000), Some((48_000, 96_000 - 3 * 480)));
        // Vorbis, DTS and others have no rule.
        for (kind, object_type) in [(b"mp4a", 0xDD), (b"mp4a", 0xA9), (b"dtsc", 0), (b"mlpa", 0), (b"ac-4", 0), (b"mhm1", 0), (b"Opus", 0), (b"zzzz", 0)] {
            assert_eq!(kept(kind, object_type, &[], 1024, 48_000), None);
        }
        // They are copied when nothing is cut.
        let part = Part { from: 0, to: 48_000, clean: [false; 2], timescale: 48_000 };
        assert_eq!(Packets::Unknown.choose(packets(40, 1200), part).unwrap().len(), 40);
    }

    #[test]
    fn the_padding_of_opus_is_found() {
        assert_eq!(opus_padding(&[0xFC, 1, 2]), Some(3..3));
        assert_eq!(opus_padding(&[0xFF, 0x01, 5, 6]), Some(4..4));
        // Two bytes of padding, and 254 + 1.
        assert_eq!(opus_padding(&[0xFF, 0x41, 2, 5, 6, 7]), Some(4..6));
        let long = [&[0xFF, 0x41, 255, 1][..], &[9; 300]].concat();
        assert_eq!(opus_padding(&long), Some(304 - 255..304));
        assert_eq!(opus_padding(&[]), Some(0..0));
        for bad in [&[0xFF][..], &[0xFF, 0x41], &[0xFF, 0x41, 9, 1], &[0xFF, 0x41, 255]] {
            assert_eq!(opus_padding(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn older_sound_in_the_padding_of_opus_is_not_kept() {
        let path = std::env::temp_dir().join(format!("oc-opus-{}", std::process::id()));
        let packet = [&[0xFF, 0x41, 60][..], &[7; 37], &[0xDD; 60]].concat();
        std::fs::write(&path, &packet).unwrap();
        let part = Part { from: 96_000, to: 480_000, clean: ALL, timescale: 48_000 };
        let kept = Packets::opus(path.to_str().unwrap(), Some(&[0])).choose(packets(600, 960), part).unwrap();
        // The first one could have a copy of the packet before it.
        assert_eq!(kept[0].at, 96_000 + 960);
        for source in kept.iter().take_while(|s| s.at < 96_000 + 48_000) {
            let Some(Edit::Made(data)) = source.edit.as_deref() else { panic!("{}", source.at) };
            assert_eq!(data[..], [&packet[..40], &[0; 60]].concat());
        }
        std::fs::remove_file(path).unwrap();
    }
}
