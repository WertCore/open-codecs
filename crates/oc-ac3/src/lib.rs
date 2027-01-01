//! oc-ac3: a pure-Rust AC-3 and E-AC-3 (Dolby Digital and Dolby Digital Plus) decoder.
//!
//! ```no_run
//! # fn main() -> Result<(), oc_ac3::Error> {
//! # let units: Vec<Vec<u8>> = Vec::new();
//! let mut decoder = oc_ac3::Decoder::new(oc_ac3::Options::default());
//! let mut samples: Vec<f32> = Vec::new();
//! for unit in &units {
//!     let sound = decoder.decode(unit, &mut samples)?;
//!     println!("{} Hz, {:?}", sound.sample_rate, sound.speakers);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Written from ETSI TS 102 366 V1.4.1, whose clauses and tables the comments name.
//! Reduced sample rates are as in V1.2.1. What the decoder does in order:
//!
//! * `stream` - finds the frames of a raw stream;
//! * `header` - finds out what a frame is and whether it is intact;
//! * `frame` - reads the blocks of a frame, with `alloc` for the bits of each
//!   mantissa, `mantissa`, and `coupling` and `extension` for the coefficients that
//!   channels share or that are made up;
//! * `transform` - makes samples of them;
//! * `layout` - puts the channels in order or mixes them;
//! * `mixing` - adds an associated programme.

// Loops go over bins and bands of several arrays, as the specification writes them.
#![allow(clippy::needless_range_loop)]

mod alloc;
mod bits;
mod coupling;
mod extension;
mod frame;
mod header;
mod layout;
mod mantissa;
mod mixing;
mod noise;
pub mod stream;
mod tables;
mod transform;
mod transient;
mod vq;

use std::fmt;

use frame::{Frame, LFE};
pub use header::{frame_size, starts_unit, Header, Kind, MixLevels, ProgrammeMix, BLOCK, PREFIX};
use layout::Row;
pub use layout::{channel_mask, Speaker, MAX_CHANNELS};
use mixing::Programme;
use transform::Synthesis;
use transient::Cover;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The data contradicts itself or ends early.
    Malformed(&'static str),
    /// The stream uses a feature this decoder does not implement.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Malformed(what) => write!(f, "malformed stream: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// How much the difference between loud and quiet is reduced (clause 6.7). The
/// encoder sends the gains for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compression {
    /// The full range.
    Off,
    /// `dynrng`, which decoders use unless they are told otherwise.
    #[default]
    Line,
    /// `compr` in frames that have it, for small speakers and quiet rooms.
    Heavy,
}

/// Which channels come out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Downmix {
    /// All that there are.
    #[default]
    Off,
    /// Two, in the way that the stream prefers.
    Auto,
    /// Conventional stereo (Lo/Ro).
    Stereo,
    /// Stereo for a surround decoder (Lt/Rt).
    Matrix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub compression: Compression,
    /// Makes speech equally loud in all streams, 31 dB below full scale (`dialnorm`).
    /// The specification leaves this to the volume control.
    pub normalize_dialogue: bool,
    pub downmix: Downmix,
    /// Frames whose check sums are wrong are an error.
    pub verify: bool,
    /// Puts noise where the encoder left out mantissas and asks for it.
    pub dither: bool,
    /// Which one to decode if E-AC-3 has several programmes: the number of its
    /// independent substream, 0 to 7.
    pub programme: u8,
    /// Another one to mix into it, such as a description for the blind, if the stream
    /// has it.
    pub associated: Option<u8>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            compression: Compression::default(),
            normalize_dialogue: false,
            downmix: Downmix::default(),
            verify: true,
            dither: true,
            programme: 0,
            associated: None,
        }
    }
}

/// What was in an access unit.
#[derive(Clone, Debug, PartialEq)]
pub struct Sound {
    pub sample_rate: u32,
    /// Samples per channel.
    pub samples: usize,
    /// Those of a programme with two languages are left and right.
    pub speakers: Vec<Speaker>,
}

/// What an access unit says about its sound, without decoding it.
#[derive(Clone, Debug, PartialEq)]
pub struct Description {
    /// That of the first frame.
    pub header: Header,
    pub speakers: Vec<Speaker>,
    /// Samples per channel.
    pub samples: usize,
    /// Bits per second of the programme.
    pub bit_rate: u32,
    /// Frames with more channels for the first one.
    pub dependent: usize,
    /// Other programmes, which are not decoded.
    pub others: usize,
}

impl Description {
    /// Describes the first access unit of a packet, and how much sound all of it has.
    pub fn of(packet: &[u8]) -> Result<Description> {
        Description::of_programme(packet, 0)
    }

    /// The same of one of several programmes.
    pub fn of_programme(packet: &[u8], programme: u8) -> Result<Description> {
        let in_order = stream::in_order(packet);
        let mut data = &in_order[..];
        // The frames of the first unit.
        let mut headers: Vec<Header> = Vec::new();
        let (mut starts, mut others, mut units, mut bytes, mut samples) = (0, 0, 0, 0, 0);
        let mut is_ours = false;
        while !data.is_empty() {
            let header = Header::parse(data)?;
            data = data.get(header.size..).unwrap_or_default();
            if header.kind == Kind::Independent {
                is_ours = programme_of(&header) == programme;
                if is_ours {
                    units += 1;
                    samples += header.samples();
                }
                starts += usize::from(programme_of(&header) == 0);
                others += usize::from(!is_ours && starts <= 1);
            }
            if is_ours {
                bytes += header.size;
                if units == 1 {
                    if headers.len() == MAX_SUBSTREAMS {
                        return Err(Error::Malformed("too many substreams"));
                    }
                    headers.push(header);
                }
            }
        }
        let places = layout::of_unit(&headers)?;
        let header = headers.first().ok_or(NO_FRAME)?;
        let bits = 8 * bytes as u64 * u64::from(header.sample_rate);
        Ok(Description {
            speakers: places.iter().map(|place| place.0).collect(),
            samples,
            bit_rate: (bits / samples as u64) as u32,
            dependent: headers.len() - 1,
            others,
            header: header.clone(),
        })
    }
}

impl Sound {
    /// This and what comes after it in the same packet.
    fn and(self, next: Sound) -> Result<Sound> {
        let samples = self.samples + next.samples;
        let is_same = (next.sample_rate, &next.speakers) == (self.sample_rate, &self.speakers);
        match is_same {
            _ if samples > MAX_SAMPLES => Err(TOO_LONG),
            true => Ok(Sound { samples, ..next }),
            false => Err(CHANGES),
        }
    }
}

const TOO_LONG: Error = Error::Unsupported("more than a second of sound in a packet");
const CHANGES: Error = Error::Unsupported("the sound changes within a packet");
const NO_FRAME: Error = Error::Malformed("there is no frame of the programme");

/// The number of an independent frame.
fn programme_of(header: &Header) -> u8 {
    match header.enhanced {
        true => header.substream,
        false => 0,
    }
}

/// A substream: the frame that was read last, and what its channels go on with.
struct Substream {
    frame: Box<Frame>,
    overlap: [[f32; BLOCK]; 6],
    covers: [Cover; 5],
}

/// How the channels of a unit become those that come out.
struct Route {
    /// What this is for: the header fields that matter, of each substream.
    layout: Vec<(u8, bool, Option<u16>, MixLevels)>,
    speakers: Vec<Speaker>,
    /// The substream and channel of each input.
    inputs: Vec<(usize, usize)>,
    /// If an output is not just the input with its number.
    matrix: Option<Vec<Row>>,
}

/// The most samples per channel that come out of one packet. Much sound can be in few
/// bytes, and all of it is in memory at once; containers have 1536 in a packet.
pub const MAX_SAMPLES: usize = 32 * 1536;

/// Independent substream 0 and the up to eight that depend on it.
const MAX_SUBSTREAMS: usize = 9;

pub struct Decoder {
    options: Options,
    synthesis: Synthesis,
    /// A block of each channel.
    pcm: Box<[[f32; BLOCK]; MAX_CHANNELS]>,
    substreams: Vec<Substream>,
    route: Option<Route>,
    speakers: Option<Vec<Speaker>>,
    /// For [`Options::associated`], and what that decoded last.
    associated: Option<(Box<Decoder>, Vec<f32>)>,
}

impl Decoder {
    pub fn new(options: Options) -> Decoder {
        let associated = options.associated.map(|programme| {
            let options = Options {
                programme,
                associated: None,
                downmix: Downmix::Off,
                ..options
            };
            (Box::new(Decoder::new(options)), Vec::new())
        });
        Decoder {
            options,
            synthesis: Synthesis::new(),
            pcm: Box::new([[0.0; BLOCK]; MAX_CHANNELS]),
            substreams: Vec::new(),
            route: None,
            speakers: None,
            associated,
        }
    }

    /// From now on, whatever a unit has is mixed for these speakers.
    pub fn set_speakers(&mut self, speakers: &[Speaker]) {
        self.speakers = Some(speakers.to_vec());
        self.route = None;
    }

    /// Forgets the sound before, as after a seek or something that was lost.
    pub fn reset(&mut self) {
        for substream in &mut self.substreams {
            substream.overlap = [[0.0; BLOCK]; 6];
            substream.covers = Default::default();
        }
        if let Some((other, _)) = &mut self.associated {
            other.reset();
        }
    }

    /// Decodes the chosen programme of one or more access units, and adds its samples to
    /// `out`, channel by channel for each point in time. If there is an error, nothing
    /// is added, and the next unit starts from silence. More than [`MAX_SAMPLES`] are one.
    pub fn decode(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<Sound> {
        let before = out.len();
        let result = match self.associated.take() {
            Some((mut other, mut samples)) => {
                let result = self.decode_both(data, &mut other, &mut samples, out);
                self.associated = Some((other, samples));
                result
            }
            None => self.decode_units(data, out),
        };
        if result.is_err() {
            out.truncate(before);
            self.reset();
        }
        result
    }

    /// Decodes unit by unit, as each says itself how the two programmes are mixed.
    fn decode_both(
        &mut self,
        data: &[u8],
        other: &mut Decoder,
        samples: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<Sound> {
        let in_order = stream::in_order(data);
        let mut data = &in_order[..];
        let mut all: Option<Sound> = None;
        while !data.is_empty() {
            let (unit, rest) = data.split_at(self.unit_length(data)?);
            data = rest;
            let start = out.len();
            let sound = self.decode_units(unit, out)?;
            samples.clear();
            match other.decode_units(unit, samples) {
                Ok(found) if found.samples == sound.samples => {
                    let programme = Programme {
                        samples,
                        speakers: &found.speakers,
                        header: &other.substreams[0].frame.header,
                    };
                    let header = &self.substreams[0].frame.header;
                    let is_downmixed = self.options.downmix != Downmix::Off && header.mode > 2;
                    let main = &mut out[start..];
                    mixing::mix(main, &sound.speakers, header, is_downmixed, &programme);
                }
                Ok(_) => return Err(Error::Malformed("programmes of different lengths")),
                // It need not always be there.
                Err(NO_FRAME) => other.reset(),
                Err(error) => return Err(error),
            }
            all = Some(match all {
                None => sound,
                Some(before) => before.and(sound)?,
            });
        }
        all.ok_or(NO_FRAME)
    }

    /// Up to where the next frame of the programme starts.
    fn unit_length(&self, data: &[u8]) -> Result<usize> {
        let (mut at, mut has_begun) = (0, false);
        while at < data.len() {
            let header = Header::parse(&data[at..])?;
            let is_ours = programme_of(&header) == self.options.programme;
            if header.kind == Kind::Independent && is_ours {
                if has_begun {
                    return Ok(at);
                }
                has_begun = true;
            }
            at += header.size;
        }
        Ok(data.len())
    }

    fn decode_units(&mut self, data: &[u8], out: &mut Vec<f32>) -> Result<Sound> {
        let in_order = stream::in_order(data);
        let mut data = &in_order[..];
        let mut sound: Option<Sound> = None;
        // The frames of the unit that are read, and whether more may come.
        let mut count = 0;
        let mut is_open = false;
        while !data.is_empty() {
            let header = Header::parse(data)?;
            let Some(frame) = data.get(..header.size) else {
                return Err(Error::Malformed("the frame is cut off"));
            };
            data = &data[header.size..];
            if header.kind == Kind::Independent {
                // Other programmes are skipped.
                let is_ours = programme_of(&header) == self.options.programme;
                if is_ours && count > 0 {
                    self.finish(count, &mut sound, out)?;
                    count = 0;
                }
                is_open = is_ours;
            }
            if header.kind == Kind::Dependent && count == 0 && is_open {
                return Err(Error::Malformed("more channels of nothing"));
            }
            let is_left_out = count > 0 && self.options.downmix != Downmix::Off;
            if !is_open || is_left_out {
                continue;
            }
            if self.options.verify && !header::is_intact(frame, header.enhanced) {
                return Err(Error::Malformed("a check sum is wrong"));
            }
            if count == MAX_SUBSTREAMS {
                return Err(Error::Malformed("too many substreams"));
            }
            if self.substreams.len() == count {
                self.substreams.push(Substream {
                    frame: Box::new(Frame::new(header)),
                    overlap: [[0.0; BLOCK]; 6],
                    covers: Default::default(),
                });
            }
            self.substreams[count]
                .frame
                .read(frame, self.options.dither)?;
            count += 1;
        }
        if count > 0 {
            self.finish(count, &mut sound, out)?;
        }
        sound.ok_or(NO_FRAME)
    }

    /// Makes the sound of the unit whose first `count` substreams are read.
    fn finish(
        &mut self,
        count: usize,
        sound: &mut Option<Sound>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let first = &self.substreams[0].frame.header;
        let (sample_rate, blocks) = (first.sample_rate, first.blocks);
        let all = &self.substreams[..count];
        if all
            .iter()
            .any(|s| (s.frame.header.sample_rate, s.frame.header.blocks) != (sample_rate, blocks))
        {
            return Err(Error::Malformed("substreams of different lengths"));
        }
        let before = sound.as_ref().map_or(0, |sound| sound.samples);
        if before + blocks * BLOCK > MAX_SAMPLES {
            return Err(TOO_LONG);
        }
        self.update_route(count)?;
        let route = self.route.as_ref().unwrap();
        if let Some(sound) = sound {
            if sound.sample_rate != sample_rate || sound.speakers != route.speakers {
                return Err(CHANGES);
            }
        }
        // That of the last substream is for all of them (clause E.2.8.5).
        let gains = self.gains(count - 1);
        let channels = route.speakers.len();
        for block in 0..blocks {
            for (pcm, &(substream, channel)) in self.pcm.iter_mut().zip(&route.inputs) {
                let Substream {
                    frame,
                    overlap,
                    covers,
                } = &mut self.substreams[substream];
                let info = &frame.blocks[block];
                let is_short = channel != LFE && info.is_short[channel];
                let gain = gains[block][usize::from(channel == 1)];
                let coefs = &frame.coefs[block][channel];
                let overlap = &mut overlap[channel];
                self.synthesis.block(coefs, is_short, gain, overlap, pcm);
                if let Some(cover) = covers.get_mut(channel) {
                    if block == 0 {
                        cover.start_frame(frame.transients[channel]);
                    }
                    cover.apply(pcm);
                }
            }
            let start = out.len();
            out.resize(start + BLOCK * channels, 0.0);
            write(&self.pcm, route, &mut out[start..]);
        }
        let samples = blocks * BLOCK;
        match sound {
            Some(sound) => sound.samples += samples,
            None => {
                *sound = Some(Sound {
                    sample_rate,
                    samples,
                    speakers: route.speakers.clone(),
                })
            }
        }
        Ok(())
    }

    /// What the blocks are multiplied by, for the first channel and others, and for
    /// the second one.
    fn gains(&self, substream: usize) -> [[f32; 2]; 6] {
        let frame = &self.substreams[substream].frame;
        let header = &frame.header;
        let mut gains = [[1.0; 2]; 6];
        for (gains, block) in gains.iter_mut().zip(&frame.blocks) {
            for (number, gain) in gains.iter_mut().enumerate() {
                // Only two programmes have a second set.
                let number = if header.mode == 0 { number } else { 0 };
                *gain = match (self.options.compression, header.compression[number]) {
                    (Compression::Off, _) => 1.0,
                    (Compression::Heavy, Some(code)) => control_gain(code, 4),
                    _ => control_gain(block.range[number], 5),
                };
                if self.options.normalize_dialogue {
                    let level = self.substreams[0].frame.header.dialogue_level[number];
                    *gain *= 10f64.powf((f64::from(level) - 31.0) / 20.0) as f32;
                }
            }
        }
        gains
    }

    fn update_route(&mut self, count: usize) -> Result<()> {
        let headers = self.substreams[..count].iter().map(|s| &s.frame.header);
        let layout = headers
            .clone()
            .map(|h| (h.mode, h.lfe, h.channel_map, h.mix));
        if let Some(route) = &self.route {
            if route.layout.iter().copied().eq(layout.clone()) {
                return Ok(());
            }
        }
        let places = layout::of_unit(headers)?;
        let speakers: Vec<Speaker> = places.iter().map(|place| place.0).collect();
        let inputs = places.iter().map(|place| place.1).collect();
        let levels = self.substreams[0].frame.header.mix;
        let stereo = vec![Speaker::Left, Speaker::Right];
        let mut matrix = None;
        let mut outputs = speakers.clone();
        if self.options.downmix != Downmix::Off {
            let for_matrix = match self.options.downmix {
                Downmix::Auto => levels.prefers_matrix,
                other => other == Downmix::Matrix,
            };
            outputs = stereo;
            matrix = Some(match for_matrix {
                true => layout::mix_for_matrix(&speakers, &levels),
                false => layout::mix(&speakers, &outputs, &levels),
            });
        } else if let Some(wanted) = &self.speakers {
            if *wanted != speakers {
                outputs = wanted.clone();
                matrix = Some(layout::mix(&speakers, &outputs, &levels));
            }
        }
        let layout = layout.collect();
        self.route = Some(Route {
            layout,
            speakers: outputs,
            inputs,
            matrix,
        });
        Ok(())
    }
}

/// The gain of `dynrng` or `compr`: a power of 2 as a signed number, and a mantissa
/// of `bits` bits after the first one (clauses 6.7.2.2 and 6.7.3.2).
fn control_gain(code: u8, bits: u32) -> f32 {
    let exponent = i32::from(code as i8) >> bits;
    let one = 1 << bits;
    let mantissa = f32::from(code & (one - 1) | one) / f32::from(one);
    mantissa * 2f32.powi(exponent)
}

/// Writes a block of all channels next to each other.
fn write(pcm: &[[f32; BLOCK]; MAX_CHANNELS], route: &Route, out: &mut [f32]) {
    let channels = route.speakers.len();
    if let Some(rows) = &route.matrix {
        for (output, row) in rows.iter().enumerate() {
            let mut mixed = [0.0; BLOCK];
            for (pcm, &gain) in pcm.iter().zip(row).filter(|(_, &gain)| gain != 0.0) {
                for (mixed, sample) in mixed.iter_mut().zip(pcm) {
                    *mixed += sample * gain;
                }
            }
            for (frame, sample) in out.chunks_exact_mut(channels).zip(mixed) {
                frame[output] = sample;
            }
        }
        return;
    }
    fn interleave<const N: usize>(pcm: &[[f32; BLOCK]; MAX_CHANNELS], out: &mut [f32]) {
        for (n, frame) in out.chunks_exact_mut(N).enumerate().take(BLOCK) {
            for (out, pcm) in frame.iter_mut().zip(pcm) {
                *out = pcm[n];
            }
        }
    }
    match channels {
        1 => out.copy_from_slice(&pcm[0]),
        2 => interleave::<2>(pcm, out),
        6 => interleave::<6>(pcm, out),
        8 => interleave::<8>(pcm, out),
        _ => {
            for (n, frame) in out.chunks_exact_mut(channels).enumerate() {
                for (out, pcm) in frame.iter_mut().zip(pcm) {
                    *out = pcm[n];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_words_are_gains() {
        let db = |gain: f32| 20.0 * gain.log10();
        // Clauses 6.7.2.2 and 6.7.3.2
        for (code, bits, expected) in [
            (0x00, 5, 0.0),
            (0x7f, 5, 23.94),
            (0x80, 5, -24.08),
            (0xff, 5, -0.14),
            (0x7f, 4, 47.89),
            (0x80, 4, -48.16),
            (0x00, 4, 0.0),
        ] {
            let gain = db(control_gain(code, bits));
            assert!((gain - expected).abs() < 0.01, "{code:02x}: {gain}");
        }
    }
}
