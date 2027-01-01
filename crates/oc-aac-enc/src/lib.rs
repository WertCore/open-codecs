//! `oc-aac-enc`: a dependency-free AAC-LC encoder, written from ISO/IEC 14496-3
//! subpart 4.
//!
//! It is made for good quality at 96 to 160 kbit/s per channel: windows switch at
//! attacks, a masking threshold gives every band the coarsest step that is not
//! heard, and pairs are coded as middle and side where that is shorter. It writes no
//! TNS, noise substitution, intensity stereo or SBR.
//!
//! [`Encoder`] is for whole sounds. [`FrameEncoder`] makes single packets with given
//! windows, which can stand between packets of another encoder.

mod bits;
mod mdct;
mod model;

use std::fmt;

use oc_aac::{Config, SAMPLE_RATES};
use oc_bitstream::BitWriter;

use bits::Coded;
use model::{Layout, Spectrum};

/// Samples of a channel in a packet.
pub const FRAME: usize = 1024;

/// The decoded sound starts this many samples after that of the first packet.
pub const DELAY: usize = 1024;

/// A channel may take 6144 bits in a packet (4.5.3.1).
const MOST_BITS: usize = 6144;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    SampleRate(u32),
    Channels(usize),
    /// A scale factor that has no code, which would be a mistake of the encoder.
    Scale,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::SampleRate(rate) => write!(f, "AAC has no sample rate of {rate} Hz"),
            Error::Channels(count) => write!(f, "no AAC channel configuration for {count} channels"),
            Error::Scale => write!(f, "scale factors are too far apart for AAC"),
        }
    }
}

impl std::error::Error for Error {}

/// `window_sequence` of ics_info().
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sequence {
    Long,
    Start,
    Short,
    Stop,
}

impl Sequence {
    /// From its value in the stream.
    pub fn new(value: u8) -> Sequence {
        [Sequence::Long, Sequence::Start, Sequence::Short, Sequence::Stop][value as usize & 3]
    }
}

/// How a channel of a packet is windowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub sequence: Sequence,
    /// Kaiser-Bessel derived slopes, not sine: those of the packet before, which its
    /// window begins with, and its own.
    pub kaiser: [bool; 2],
}

#[derive(Clone, Copy)]
enum Element {
    Single(usize),
    Pair(usize),
    Low(usize),
}

fn elements(channels: usize) -> &'static [Element] {
    use Element::*;
    match channels {
        1 => &[Single(0)],
        2 => &[Pair(0)],
        3 => &[Single(0), Pair(1)],
        4 => &[Single(0), Pair(1), Single(3)],
        5 => &[Single(0), Pair(1), Pair(3)],
        6 => &[Single(0), Pair(1), Pair(3), Low(5)],
        _ => &[Single(0), Pair(1), Pair(3), Pair(5), Low(7)],
    }
}

/// Makes packets from 2048 samples per channel, of which the first half are those
/// of the packet before.
pub struct FrameEncoder {
    config: Config,
    model: model::Model,
    /// Decibels that noise is kept below the threshold.
    margin: f32,
    /// Bits of a packet, on average.
    target: f32,
    /// Energy of the bands of the packet before, by channel.
    before: Vec<Option<Vec<f32>>>,
}

impl FrameEncoder {
    /// `bitrate` is for all channels together, and an average.
    pub fn new(sample_rate: u32, channels: usize, bitrate: u32) -> Result<FrameEncoder, Error> {
        let index = SAMPLE_RATES.iter().position(|&rate| rate == sample_rate);
        let index = index.ok_or(Error::SampleRate(sample_rate))?;
        let layout = match channels {
            1..=6 => channels as u8,
            8 => 7,
            _ => return Err(Error::Channels(channels)),
        };
        let config = Config::new(2, index as u8, layout).map_err(|_| Error::Channels(channels))?;
        let each = (bitrate / channels as u32).clamp(16_000, 288_000);
        let target = each as f32 * (channels * FRAME) as f32 / sample_rate as f32;
        Ok(FrameEncoder {
            config,
            model: model::Model::new(index, each),
            margin: 0.0,
            target: target.min((MOST_BITS * channels) as f32 * 0.9),
            before: vec![None; channels],
        })
    }

    /// For a few packets that cannot wait for the rate to settle: decibels less noise
    /// than usual to begin with.
    pub fn with_margin(self, margin: f32) -> FrameEncoder {
        FrameEncoder { margin, ..self }
    }

    /// The `AudioSpecificConfig` of the stream (1.6.2.1).
    pub fn configuration(&self) -> [u8; 2] {
        let bits = 2 << 11 | (self.config.sample_rate_index as u16) << 7 | (self.config.channel_config as u16) << 3;
        bits.to_be_bytes()
    }

    /// Channels and windows are in the order of the stream; see
    /// [`Config::output_order`]. Samples may be up to 8 times as loud as full scale.
    pub fn encode(&mut self, samples: &[[f32; 2048]], windows: &[Window]) -> Result<Vec<u8>, Error> {
        let mut values = vec![[0f32; 1024]; samples.len()];
        for ((samples, window), values) in samples.iter().zip(windows).zip(&mut values) {
            let samples = samples.map(|v| if v.is_finite() { v.clamp(-8.0, 8.0) } else { 0.0 });
            mdct::forward(&samples, window.sequence, window.kaiser, values);
        }
        self.encode_values(&values, windows)
    }

    /// Like `encode`, from spectra. Values are finite and below 2 to the power of 31.
    #[doc(hidden)]
    pub fn encode_values(&mut self, values: &[[f32; 1024]], windows: &[Window]) -> Result<Vec<u8>, Error> {
        let count = self.config.channels;
        assert!(values.len() == count && windows.len() == count);
        let mut spectra: Vec<Spectrum> = Vec::with_capacity(count);
        for (channel, (values, &window)) in values.iter().zip(windows).enumerate() {
            let low = elements(count).iter().any(|e| matches!(e, Element::Low(c) if *c == channel));
            spectra.push(self.model.spectrum(values, window, low));
        }
        for element in elements(count) {
            if let Element::Pair(first) = *element {
                if windows[first] == windows[first + 1] {
                    let (a, b) = spectra.split_at_mut(first + 1);
                    self.model.same_groups(&mut a[first], &mut b[0]);
                }
            }
        }
        for (spectrum, before) in spectra.iter_mut().zip(&mut self.before) {
            self.model.thresholds(spectrum, before);
        }
        for element in elements(count) {
            if let Element::Pair(first) = *element {
                if windows[first] == windows[first + 1] {
                    let (a, b) = spectra.split_at_mut(first + 1);
                    model::middle_and_side(&mut a[first], &mut b[0]);
                }
            }
        }

        let mut margin = self.margin;
        let mut packet = self.write(&spectra, windows, margin)?;
        // Every decibel is about a sixth of a bit per value. Without any noise
        // allowed nothing fits, with enough of it all values are zero.
        while packet.bit_len() > MOST_BITS * count {
            margin -= 2.0 + (packet.bit_len() as f32 / (MOST_BITS * count) as f32 - 1.0) * 10.0;
            packet = self.write(&spectra, windows, margin)?;
        }
        let used = packet.bit_len() as f32 / self.target;
        self.margin = (margin + 0.8 * (1.0 - used)).clamp(-12.0, 15.0);
        Ok(packet.into_bytes())
    }

    fn write(&self, spectra: &[Spectrum], windows: &[Window], margin: f32) -> Result<BitWriter, Error> {
        let mut out = BitWriter::new();
        let mut tags = [0u32; 3];
        let mut start = |out: &mut BitWriter, id: u32, tag: usize| {
            out.u(id, 3);
            out.u(tags[tag], 4);
            tags[tag] += 1;
        };
        for element in elements(spectra.len()) {
            match *element {
                Element::Single(c) => {
                    start(&mut out, 0, 0);
                    single(&mut out, &spectra[c], windows[c], margin)?;
                }
                Element::Low(c) => {
                    start(&mut out, 3, 2);
                    single(&mut out, &spectra[c], windows[c], margin)?;
                }
                Element::Pair(c) => {
                    start(&mut out, 1, 1);
                    let (a, b) = (&spectra[c], &spectra[c + 1]);
                    let common = windows[c] == windows[c + 1];
                    out.flag(common);
                    if !common {
                        single(&mut out, a, windows[c], margin)?;
                        single(&mut out, b, windows[c + 1], margin)?;
                        continue;
                    }
                    let (mut a_coded, mut b_coded) = (Coded::new(a, margin), Coded::new(b, margin));
                    let most = a_coded.used_bands.max(b_coded.used_bands);
                    a_coded.used_bands = most;
                    b_coded.used_bands = most;
                    window_info(&mut out, &a.layout, windows[c], most);
                    let mask = || (0..a.layout.groups.len()).flat_map(|g| a.layout.group(g).start..a.layout.group(g).start + most);
                    let sides = mask().filter(|&band| a.side[band]).count();
                    match sides {
                        0 => out.u(0, 2),
                        n if n == mask().count() => out.u(2, 2),
                        _ => {
                            out.u(1, 2);
                            mask().for_each(|band| out.flag(a.side[band]));
                        }
                    }
                    a_coded.write(&mut out, &a.layout, |_| ())?;
                    b_coded.write(&mut out, &b.layout, |_| ())?;
                }
            }
        }
        out.u(7, 3);
        Ok(out)
    }
}

fn single(out: &mut BitWriter, spectrum: &Spectrum, window: Window, margin: f32) -> Result<(), Error> {
    let coded = Coded::new(spectrum, margin);
    coded.write(out, &spectrum.layout, |out| window_info(out, &spectrum.layout, window, coded.used_bands))
}

/// ics_info() (table 4.6).
fn window_info(out: &mut BitWriter, layout: &Layout, window: Window, bands: usize) {
    out.flag(false);
    out.u(window.sequence as u32, 2);
    out.flag(window.kaiser[1]);
    if window.sequence == Sequence::Short {
        out.u(bands as u32, 4);
        let mut together = [true; 8];
        let mut first = 0;
        for &group in &layout.groups {
            together[first] = false;
            first += group;
        }
        together[1..].iter().for_each(|&bit| out.flag(bit));
    } else {
        out.u(bands as u32, 6);
        out.flag(false);
    }
}

/// Encodes a sound from its start to its end.
pub struct Encoder {
    frames: FrameEncoder,
    /// Samples still to come out, by channel in the order of the stream. The first
    /// 1024 have been in a packet.
    waiting: Vec<Vec<f32>>,
    attacks: Vec<model::Attacks>,
    /// Sequences of the packet before.
    sequences: Vec<Sequence>,
}

impl Encoder {
    pub fn new(sample_rate: u32, channels: usize, bitrate: u32) -> Result<Encoder, Error> {
        Ok(Encoder {
            frames: FrameEncoder::new(sample_rate, channels, bitrate)?,
            waiting: vec![vec![0.0; DELAY]; channels],
            attacks: vec![model::Attacks::default(); channels],
            sequences: vec![Sequence::Long; channels],
        })
    }

    pub fn configuration(&self) -> [u8; 2] {
        self.frames.configuration()
    }

    /// Takes interleaved samples, in the order of [`Config::output_order`], and gives
    /// each finished packet to `take`.
    pub fn push(&mut self, samples: &[f32], mut take: impl FnMut(Vec<u8>)) -> Result<(), Error> {
        let order = self.frames.config.output_order();
        for part in samples.chunks(FRAME * order.len()) {
            for (position, &channel) in order.iter().enumerate() {
                let samples = part.iter().skip(position).step_by(order.len());
                self.waiting[channel].extend(samples);
            }
            while self.waiting[0].len() >= model::AHEAD {
                take(self.packet()?);
            }
        }
        Ok(())
    }

    /// The last packets. A decoder gives [`DELAY`] samples, then all that were pushed.
    pub fn finish(mut self, mut take: impl FnMut(Vec<u8>)) -> Result<(), Error> {
        let mut left = self.waiting[0].len();
        while left > 0 {
            self.waiting.iter_mut().for_each(|channel| channel.resize(model::AHEAD.max(channel.len()), 0.0));
            take(self.packet()?);
            left = left.saturating_sub(FRAME);
        }
        Ok(())
    }

    fn packet(&mut self) -> Result<Vec<u8>, Error> {
        let count = self.waiting.len();
        // An attack is looked for a packet ahead, as the window before must close.
        let mut next: Vec<bool> = (0..count).map(|c| self.attacks[c].ahead(&self.waiting[c])).collect();
        let mut now: Vec<bool> = self.attacks.iter_mut().zip(&next).map(|(a, &next)| std::mem::replace(&mut a.found, next)).collect();
        for element in elements(count) {
            match *element {
                // Pairs switch together, to be coded as middle and side.
                Element::Pair(c) => {
                    for list in [&mut next, &mut now] {
                        let either = list[c] || list[c + 1];
                        list[c] = either;
                        list[c + 1] = either;
                    }
                }
                Element::Low(c) => {
                    next[c] = false;
                    now[c] = false;
                }
                Element::Single(_) => {}
            }
        }
        let mut windows = Vec::with_capacity(count);
        for c in 0..count {
            let open = matches!(self.sequences[c], Sequence::Start | Sequence::Short);
            let sequence = match (open, now[c], next[c]) {
                (_, true, _) | (true, _, true) => Sequence::Short,
                (true, false, false) => Sequence::Stop,
                (false, false, true) => Sequence::Start,
                (false, false, false) => Sequence::Long,
            };
            self.sequences[c] = sequence;
            windows.push(Window { sequence, kaiser: [false; 2] });
        }
        let samples: Vec<[f32; 2048]> =
            self.waiting.iter().map(|channel| channel[..2048].try_into().expect("2048 samples")).collect();
        self.waiting.iter_mut().for_each(|channel| drop(channel.drain(..FRAME)));
        self.frames.encode(&samples, &windows)
    }
}
