//! What `ocaudio` does with sound: finds the track of a file, decodes it packet
//! by packet and writes a WAVE file, all without having either in memory.

pub(crate) mod flac;
mod joined;
mod mpeg;
mod opus;
mod output;
mod packets;
mod pages;
mod program;
mod surround;
mod track;
mod vorbis;

use std::cell::Cell;
use std::path::Path;

pub use output::part_path;
use output::{Format, Writer};
use packets::Packets;
pub use packets::Source;
pub use track::{open, open_with, probe_ac3, probe_dts, Ac3File, Codec, DtsFile, Options, Track};

const TOO_LARGE: &str = "the packets of the track are larger than the file";

/// What became of a file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Played {
    /// Samples per channel that were written.
    pub frames: u64,
    /// Packets that were decoded and have sound.
    pub good: u64,
    /// Packets that could not be, and became silence of their length.
    pub damaged: u64,
    /// What was wrong with the first of them.
    pub first_error: Option<String>,
    /// Packets that the file says it has but that are not in it: it was cut off.
    pub missing: u64,
    /// Parts of the file could not be read, so nobody knows what was there.
    pub left_out: bool,
    /// Whether the samples have the checksum that the file says, if it does.
    pub checksum: Option<bool>,
    /// Files that were written: more than one if the format changed.
    pub parts: u32,
}

impl Played {
    /// Whether all of the file was there and played.
    pub fn is_whole(&self) -> bool {
        self.damaged == 0
            && self.missing == 0
            && !self.left_out
            && self.checksum != Some(false)
    }

    /// Adds what became of a further part of the file.
    fn add(&mut self, next: Played) {
        self.frames += next.frames;
        self.good += next.good;
        self.damaged += next.damaged;
        self.first_error = self.first_error.take().or(next.first_error);
        self.checksum = self.checksum.or(next.checksum);
        // These are of the whole file each time.
        self.missing = next.missing;
        self.left_out |= next.left_out;
    }
}

/// So many packets can be damaged before the file is given up, if there are not
/// as many good ones. Silence takes no bytes of the file, so without this a list
/// of packets that are none could become any length.
const MAX_DAMAGED: u64 = 100;

/// The part of the decoded samples that is to be heard, per channel.
struct Span {
    skip: u64,
    left: u64,
}

impl Span {
    /// How many of `frames` that nobody has samples for are in the span.
    fn pass(&mut self, frames: u64) -> u64 {
        let from = self.skip.min(frames);
        let heard = (frames - from).min(self.left);
        self.skip -= from;
        self.left -= heard;
        heard
    }

    /// Cuts the next `samples` of so many channels to what is in the span.
    fn cut<'a, T>(&mut self, samples: &'a [T], channels: usize) -> &'a [T] {
        let frames = (samples.len() / channels) as u64;
        let from = self.skip.min(frames);
        let to = frames.min(from.saturating_add(self.left));
        self.skip -= from;
        self.left -= to - from;
        &samples[from as usize * channels..to as usize * channels]
    }
}

/// Decodes all packets, and gives the samples in the span to `sink`, after so many
/// frames of silence. A packet
/// that `decode` fails for is silence of its length, which is `length` unless the
/// container has one. `decode` returns how much of the packet it took, if that is
/// where the next one starts.
fn play<T: Copy + Default>(
    packets: &mut Packets,
    span: &mut Span,
    channels: usize,
    length: u32,
    decode: impl FnMut(&[u8], &mut Vec<T>) -> Result<usize, String>,
    sink: impl FnMut(u64, &[T]) -> Result<(), String>,
) -> Result<Played, String> {
    play_changing(packets, span, &Cell::new(channels), length, decode, sink)
}

/// [`play`] for a codec that can change the number of channels when it decodes.
fn play_changing<T: Copy + Default>(
    packets: &mut Packets,
    span: &mut Span,
    channels: &Cell<usize>,
    length: u32,
    mut decode: impl FnMut(&[u8], &mut Vec<T>) -> Result<usize, String>,
    mut sink: impl FnMut(u64, &[T]) -> Result<(), String>,
) -> Result<Played, String> {
    let mut played = Played::default();
    let mut packet = Vec::new();
    let mut samples = Vec::new();
    let mut number = 0;
    // Frames of silence before the first sound, which may never come.
    let mut waiting = 0u64;
    let mut decoded = false;
    while span.left > 0 {
        let Some(frames) = packets.next(&mut packet)? else {
            break;
        };
        number += 1;
        samples.clear();
        let mut result = match packets.problem.take() {
            Some(problem) => Err(problem),
            None => decode(&packet, &mut samples),
        };
        while result.is_err() && packets.read_more(packet.len())? {
            packets.next(&mut packet)?;
            samples.clear();
            result = decode(&packet, &mut samples);
        }
        match result {
            Ok(used) => {
                if !samples.is_empty() {
                    played.good += 1;
                    decoded = true;
                }
                if packets.depend_on_decoding() {
                    packets.back(packet.len() - used)?;
                }
            }
            Err(error) if played.good > 0 && packets.depend_on_decoding() => {
                played.first_error = Some(format!("packet {}: {error}", number - 1));
                played.left_out = true;
                break;
            }
            Err(error) => {
                let error = || format!("packet {}: {error}", number - 1);
                played.first_error.get_or_insert_with(error);
                played.damaged += 1;
                if played.damaged > MAX_DAMAGED + played.good {
                    break;
                }
                let frames = u64::from(frames.unwrap_or(length).min(length));
                let frames = frames.min(span.skip.saturating_add(span.left));
                samples.clear();
                samples.resize(frames as usize * channels.get(), T::default());
            }
        }
        let channels = channels.get();
        let heard = span.cut(trimmed(&samples, channels, packets.trim), channels);
        let frames = (heard.len() / channels) as u64;
        played.frames += frames;
        if decoded {
            sink(std::mem::take(&mut waiting), heard)?;
        } else {
            waiting = waiting.saturating_add(frames);
        }
    }
    // What is known only now.
    played.missing = packets.missing;
    played.left_out |= packets.is_left_out();
    if played.damaged > MAX_DAMAGED + played.good || (played.damaged > 0 && played.good == 0) {
        // Not damage here and there, but something this decoder does not know.
        let error = played.first_error.unwrap_or_default();
        let damaged = played.damaged;
        return Err(format!(
            "{error} ({damaged} of {number} packets cannot be decoded)"
        ));
    }
    if number > 0 && !decoded {
        return Err(format!("there is no sound in any of the {number} packets"));
    }
    Ok(played)
}

/// Samples without `trim` per channel at the end, or if negative at the start.
fn trimmed<T>(samples: &[T], channels: usize, trim: i64) -> &[T] {
    let count = usize::try_from(trim.unsigned_abs()).unwrap_or(usize::MAX);
    let count = count.saturating_mul(channels).min(samples.len());
    match trim {
        0.. => &samples[..samples.len() - count],
        _ => &samples[count..],
    }
}

impl Track {
    /// Leaves out `start` samples per channel, and all after `length` more.
    pub fn cut(&mut self, start: u64, length: Option<u64>) {
        self.skip = self.skip.saturating_add(start);
        let left = self.length.map(|all| all.saturating_sub(start));
        self.length = match (left, length) {
            (Some(left), Some(length)) => Some(left.min(length)),
            (left, length) => left.or(length),
        };
    }

    /// Decodes into a WAVE file, or with `raw` into interleaved floats without a
    /// header. Lossless sound keeps its bit depth, other sound becomes 16 bits.
    /// Nothing is written before there is sound. If an error comes later, what was
    /// there until then is a whole file, and the message says so.
    pub fn write(&mut self, path: &Path, raw: bool) -> Result<Played, String> {
        let format = Format {
            channels: self.channels as u16,
            sample_rate: self.sample_rate,
            bits: self.codec.bits(),
            mask: self.mask,
        };
        let mut writer = Writer::new(path, format, raw);
        // Sound that is too long is an error before writing any of it. If the
        // container has the length wrong, the writer notices on the way.
        if self.length.is_some() {
            writer.has_room_for(self.most_frames().saturating_mul(self.channels as u64))?;
        }
        let result = self.decode_into(&mut writer);
        if result.is_ok() || writer.has_begun() {
            let finished = writer.finish();
            if result.is_ok() {
                finished?;
            }
        }
        let result = result.map(|played| Played {
            parts: writer.parts(),
            ..played
        });
        result.map_err(|error| match writer.has_begun() {
            true => format!("{error}; {} has the sound before that", path.display()),
            false => error,
        })
    }
}

#[cfg(test)]
mod mpeg_tests;
#[cfg(test)]
mod ogg_tests;
#[cfg(test)]
mod tests;
