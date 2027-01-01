//! What `ocaudio` does with sound: finds the track of a file, decodes it packet
//! by packet and writes a WAVE file, all without having either in memory.

mod changes;
pub(crate) mod flac;
mod joined;
mod mpeg;
mod opus;
mod output;
mod packets;
mod pages;
mod program;
mod track;
mod vorbis;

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

/// What the writer takes: integers that keep every bit, or floats.
trait Sample: Copy + Default {
    fn write(writer: &mut Writer, samples: &[Self]) -> Result<(), String>;
}

impl Sample for i32 {
    fn write(writer: &mut Writer, samples: &[i32]) -> Result<(), String> {
        writer.integers(samples)
    }
}

impl Sample for f32 {
    fn write(writer: &mut Writer, samples: &[f32]) -> Result<(), String> {
        writer.floats(samples)
    }
}

/// What a codec makes of a packet.
enum Step<K> {
    /// Sound, or nothing yet. It took so many bytes of the packet, if that is where the
    /// next one starts.
    Done(usize),
    /// Nothing, as the packet has another format than those before.
    Other(K),
}

/// A codec that [`play_codec`] gives all packets.
trait Player<T> {
    /// What tells one format from another.
    type Key: PartialEq;

    /// So many packets in a row have to have another format before it is followed: one,
    /// if a check sum or the like says that a packet is whole.
    const SURE: usize;

    fn decode(&mut self, packet: &[u8], out: &mut Vec<T>) -> Result<Step<Self::Key>, String>;

    /// Goes on with the format of these packets, which are decoded after that. If there
    /// is an error, nothing has changed.
    fn follow(&mut self, packets: &[Held]) -> Result<Format, String>;

    fn channels(&self) -> usize;

    /// The samples per channel of a packet that cannot be decoded, unless the container
    /// has a length for it.
    fn length(&self) -> u32;
}

/// A packet that waits for others in its format.
struct Held {
    packet: Vec<u8>,
    number: u64,
    /// What the container says of its length, and [`packets::Place::trim`].
    frames: Option<u32>,
    trim: i64,
}

/// What has become of a track so far.
struct Output<'a> {
    played: Played,
    span: &'a mut Span,
    writer: &'a mut Writer,
    /// Frames of silence before the first sound, which may never come.
    waiting: u64,
    decoded: bool,
    /// What the next samples are, if that is not what came before.
    format: Option<Format>,
}

impl Output<'_> {
    fn begin(&mut self, next: usize) -> Result<(), String> {
        if let Some(format) = self.format.take() {
            self.writer.next_part(format)?;
        }
        let silence = std::mem::take(&mut self.waiting);
        self.writer.silence(silence, next)
    }

    fn sound<T: Sample>(&mut self, samples: &[T], channels: usize, trim: i64) -> Result<(), String> {
        if !samples.is_empty() {
            self.played.good += 1;
            self.decoded = true;
        }
        let heard = self.span.cut(trimmed(samples, channels, trim), channels);
        let frames = (heard.len() / channels) as u64;
        self.played.frames += frames;
        if !self.decoded {
            self.waiting = self.waiting.saturating_add(frames);
            return Ok(());
        }
        self.begin(heard.len())?;
        T::write(self.writer, heard)
    }

    /// Silence for a packet. False if there are too many, and the track is given up.
    fn damage(&mut self, packet: &Held, length: u32, error: &str) -> Result<bool, String> {
        let error = || format!("packet {}: {error}", packet.number);
        self.played.first_error.get_or_insert_with(error);
        self.played.damaged += 1;
        if self.played.damaged > MAX_DAMAGED + self.played.good {
            return Ok(false);
        }
        let frames = u64::from(packet.frames.unwrap_or(length).min(length));
        let heard = self.span.pass(frames.saturating_sub(packet.trim.unsigned_abs()));
        self.played.frames += heard;
        if self.decoded {
            self.begin(0)?;
            self.writer.silence(heard, 0)?;
        } else {
            self.waiting = self.waiting.saturating_add(heard);
        }
        Ok(true)
    }
}

/// Decodes all packets, and writes the samples in the span. A packet that cannot be
/// decoded is silence of its length. Where the format changes, the sound goes on in
/// another file; a few packets in another format are damage.
fn play_codec<T: Sample, P: Player<T>>(
    codec: &mut P,
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
) -> Result<Played, String> {
    const FEW: &str = "another format than the packets around it";
    let mut out = Output {
        played: Played::default(),
        span,
        writer,
        waiting: 0,
        decoded: false,
        format: None,
    };
    let mut packet = Vec::new();
    let mut samples = Vec::new();
    let mut number = 0;
    let (mut held, mut key): (Vec<Held>, _) = (Vec::new(), None);
    'all: while out.span.left > 0 {
        let Some(frames) = packets.next(&mut packet)? else {
            break;
        };
        number += 1;
        samples.clear();
        let mut result = match packets.problem.take() {
            Some(problem) => Err(problem),
            None => codec.decode(&packet, &mut samples),
        };
        while result.is_err() && packets.read_more(packet.len())? {
            packets.next(&mut packet)?;
            samples.clear();
            result = codec.decode(&packet, &mut samples);
        }
        let other = match &mut result {
            Ok(Step::Other(other)) => Some(other),
            _ => None,
        };
        if other.as_deref() != key.as_ref() {
            for packet in held.drain(..) {
                if !out.damage(&packet, codec.length(), FEW)? {
                    break 'all;
                }
            }
        }
        let this = |packet: &mut Vec<u8>| Held {
            packet: std::mem::take(packet),
            number: number - 1,
            frames,
            trim: packets.trim,
        };
        key = None;
        match result {
            Ok(Step::Done(used)) => {
                out.sound(&samples, codec.channels(), packets.trim)?;
                if packets.depend_on_decoding() {
                    packets.back(packet.len() - used)?;
                }
            }
            Ok(Step::Other(other)) => {
                held.push(this(&mut packet));
                if held.len() < P::SURE {
                    key = Some(other);
                    continue;
                }
                let mut problem = None;
                match codec.follow(&held) {
                    Ok(format) => out.format = Some(format),
                    Err(error) => problem = Some(error),
                }
                for packet in held.drain(..) {
                    samples.clear();
                    let error = match &problem {
                        Some(error) => error.clone(),
                        None => match codec.decode(&packet.packet, &mut samples) {
                            Ok(Step::Done(_)) => {
                                out.sound(&samples, codec.channels(), packet.trim)?;
                                continue;
                            }
                            Ok(Step::Other(_)) => FEW.into(),
                            Err(error) => error,
                        },
                    };
                    if !out.damage(&packet, codec.length(), &error)? {
                        break 'all;
                    }
                }
            }
            Err(error) if out.played.good > 0 && packets.depend_on_decoding() => {
                let error = format!("packet {}: {error}", number - 1);
                out.played.first_error = Some(error);
                out.played.left_out = true;
                break;
            }
            Err(error) => {
                if !out.damage(&this(&mut packet), codec.length(), &error)? {
                    break;
                }
            }
        }
    }
    for packet in held.drain(..) {
        if !out.damage(&packet, codec.length(), FEW)? {
            break;
        }
    }
    let (mut played, decoded) = (out.played, out.decoded);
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

/// A codec of one format.
struct Plain<F> {
    channels: usize,
    length: u32,
    decode: F,
}

impl<T, F: FnMut(&[u8], &mut Vec<T>) -> Result<usize, String>> Player<T> for Plain<F> {
    type Key = ();
    const SURE: usize = 1;

    fn decode(&mut self, packet: &[u8], out: &mut Vec<T>) -> Result<Step<()>, String> {
        (self.decode)(packet, out).map(Step::Done)
    }

    fn follow(&mut self, _packets: &[Held]) -> Result<Format, String> {
        Err("one format only".into())
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn length(&self) -> u32 {
        self.length
    }
}

/// [`play_codec`] with a function that decodes a packet, and returns how much of it that
/// took. `length` is that of packets for which it fails.
fn play<T: Sample>(
    packets: &mut Packets,
    span: &mut Span,
    writer: &mut Writer,
    (channels, length): (usize, u32),
    decode: impl FnMut(&[u8], &mut Vec<T>) -> Result<usize, String>,
) -> Result<Played, String> {
    let mut codec = Plain {
        channels,
        length,
        decode,
    };
    play_codec(&mut codec, packets, span, writer)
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
