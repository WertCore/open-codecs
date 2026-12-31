//! The sound of an exported video. It is copied where it can be; packets that hold
//! sound from both sides of a cut are coded again without the part that was cut
//! away. With another volume, or of a kind that MP4 files do not have, all of it is
//! coded again as AAC-LC.

use std::fs::File;

use oc_aac_enc::{Encoder, FrameEncoder, Sequence, Window};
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

/// How the packets of a sound hang together.
#[derive(Clone, Copy)]
pub enum Packets<'a> {
    /// Each has just its own time, as those without loss.
    Whole,
    /// Each also has something of the time of the next one.
    Lapped,
    /// AAC-LC in this file, of which single packets can be coded again.
    Aac(&'a str, oc_aac::Config),
}

/// A part of the sound that packets are chosen for, in ticks of the track.
#[derive(Clone, Copy)]
pub struct Part {
    pub from: i64,
    pub to: i64,
    /// Whether nothing of what is before and after it may stay.
    pub clean: [bool; 2],
}

impl Packets<'_> {
    /// Chooses the packets of a part. The first can be later than its start.
    pub fn choose(self, samples: Vec<Source>, part: Part) -> Option<Vec<Source>> {
        let laps = match self {
            Packets::Whole => 0,
            Packets::Lapped => 1,
            Packets::Aac(src, config) => match ends_again(src, config, &samples, part) {
                Some(samples) => return Some(samples),
                None => 1,
            },
        };
        // Decoding needs the packet before the first, where that is allowed.
        let begin = match samples.iter().rposition(|s| s.at <= part.from).unwrap_or(0) {
            n if part.clean[0] => n + (samples.get(n)?.at < part.from) as usize,
            n => n.saturating_sub(1),
        };
        let inside = |s: &Source| {
            let duration = s.sample.duration as i64;
            s.at < part.to && (!part.clean[1] || s.at + duration * (1 + laps) <= part.to)
        };
        let end = samples.iter().rposition(inside)? + 1;
        (begin < end).then(|| samples.into_iter().take(end).skip(begin).collect())
    }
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
