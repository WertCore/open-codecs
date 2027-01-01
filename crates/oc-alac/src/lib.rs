//! oc-alac: a pure-Rust Apple Lossless (ALAC) decoder.
//!
//! ```no_run
//! # fn main() -> Result<(), oc_alac::Error> {
//! # let (cookie, packets): (Vec<u8>, Vec<Vec<u8>>) = Default::default();
//! let mut decoder = oc_alac::Decoder::new(oc_alac::Config::parse(&cookie)?);
//! let mut samples: Vec<i32> = Vec::new();
//! for packet in &packets {
//!     decoder.decode_packet(packet, &mut samples)?;
//! }
//! # Ok(())
//! # }
//! ```
//!
//! ALAC has no standard. This follows the description of the format in the
//! "Audio Formats Reference" of Python Audio Tools, Apple's description of the
//! magic cookie, and what FFmpeg and CoreAudio make of streams written to find
//! out what those leave open.
//!
//! * `cookie` - the decoder configuration in the container;
//! * `residual` - the adaptive Rice code of the prediction residuals;
//! * `predict` - the adaptive linear predictor;
//! * `wide` - both again, slowly, for what no encoder writes.

mod cookie;
mod predict;
mod residual;
mod wide;

use std::fmt;

use oc_bitstream::BitReader;

pub use cookie::{Config, MAX_CHANNELS, MAX_FRAME_LENGTH};
use predict::Predictor;
use residual::Params;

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

impl From<oc_bitstream::Error> for Error {
    fn from(_: oc_bitstream::Error) -> Self {
        Error::Malformed("the packet ends early")
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// What a packet is made of, numbered as in AAC.
mod element {
    pub const MONO: u32 = 0;
    pub const PAIR: u32 = 1;
    pub const COUPLING: u32 = 2;
    pub const LFE: u32 = 3;
    pub const DATA: u32 = 4;
    pub const PROGRAM: u32 = 5;
    pub const FILL: u32 = 6;
    pub const END: u32 = 7;
}

/// Decodes the packets of one stream. They do not depend on each other, so a
/// player can start and seek anywhere.
pub struct Decoder {
    config: Config,
    /// The channels of one element.
    work: [Vec<i32>; 2],
    wide: [Vec<i64>; 2],
    simd: bool,
}

impl Decoder {
    pub fn new(config: Config) -> Decoder {
        Decoder {
            config,
            work: [Vec::new(), Vec::new()],
            wide: [Vec::new(), Vec::new()],
            simd: true,
        }
    }

    /// A decoder that keeps to the scalar code, to test the other against.
    #[doc(hidden)]
    pub fn scalar(config: Config) -> Decoder {
        Decoder {
            simd: false,
            ..Decoder::new(config)
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Decodes one packet and appends its samples to `out`, interleaved in the
    /// channel order of WAVE files, as integers of the stream's bit depth.
    /// Returns the samples per channel. An error leaves `out` as it was.
    pub fn decode_packet(&mut self, packet: &[u8], out: &mut Vec<i32>) -> Result<usize> {
        let start = out.len();
        let result = self.packet(packet, out);
        if result.is_err() {
            out.truncate(start);
        }
        result.map(|(frames, _)| frames)
    }

    /// Decodes the packet at the start of `data`, which goes on with others, as a
    /// file does whose list of packets is lost. Returns the samples per channel
    /// and the bytes of the packet.
    pub fn decode_next(&mut self, data: &[u8], out: &mut Vec<i32>) -> Result<(usize, usize)> {
        let start = out.len();
        let result = self.packet(data, out).and_then(|(frames, mut bits)| {
            // After the last channel there can be padding, and has to be an end.
            loop {
                match bits.u(3)? {
                    element::DATA => skip_data(&mut bits)?,
                    element::FILL => skip_fill(&mut bits)?,
                    element::END => break,
                    _ => return Err(Error::Malformed("no end after the last channel")),
                }
            }
            Ok((frames, bits.bit_pos().div_ceil(8)))
        });
        if result.is_err() {
            out.truncate(start);
        }
        result
    }

    /// Returns the samples per channel, and what follows the last one.
    fn packet<'a>(
        &mut self,
        packet: &'a [u8],
        out: &mut Vec<i32>,
    ) -> Result<(usize, BitReader<'a>)> {
        let channels = self.config.channels;
        let places = self.config.places();
        let start = out.len();
        let mut bits = BitReader::new(packet);
        let mut done = 0;
        let mut frames = 0;
        // Like CoreAudio, do not look at what follows the last channel: an end
        // element, as a rule.
        while done < channels {
            let width = match bits.u(3)? {
                element::MONO | element::LFE => 1,
                element::PAIR => 2,
                // CoreAudio refuses these before the last channel, and no
                // description says what they have in ALAC.
                element::COUPLING => return Err(Error::Unsupported("a coupling channel element")),
                element::PROGRAM => return Err(Error::Unsupported("a program config element")),
                element::DATA => {
                    skip_data(&mut bits)?;
                    continue;
                }
                element::FILL => {
                    skip_fill(&mut bits)?;
                    continue;
                }
                _ => return Err(Error::Malformed("fewer channels than the cookie says")),
            };
            // The number of the element, and twelve bits without a meaning.
            bits.skip(16)?;
            let own_length = bits.flag()?;
            let low_bytes = bits.u(2)?;
            let verbatim = bits.flag()?;
            let count = if own_length {
                bits.u(32)?
            } else {
                self.config.frame_length
            };
            // CoreAudio ends some files with a packet of no samples.
            if count > self.config.frame_length {
                return Err(Error::Malformed("more samples than the cookie says"));
            }
            let count = count as usize;
            if done + width > channels {
                return Err(Error::Malformed("more channels than the cookie says"));
            }
            if done == 0 {
                frames = count;
                out.resize(start + count * channels, 0);
            } else if count != frames {
                return Err(Error::Malformed("elements of different lengths"));
            }
            let out = &mut out[start..];
            let places = &places[done..done + width];
            let mut low_bits = 8 * low_bytes;
            if low_bits > self.config.bit_depth {
                return Err(Error::Malformed("more bytes shifted off than there are"));
            }
            // Verbatim samples have all their bits, whatever the element says of
            // bytes shifted off; in CoreAudio only those of pairs.
            if verbatim && width == 2 {
                low_bits = 0;
            }
            if verbatim {
                self.verbatim(&mut bits, self.config.bit_depth - low_bits, out, places)?;
            } else {
                self.compressed(&mut bits, count, low_bits, out, places)?;
            }
            done += width;
        }
        Ok((frames, bits))
    }

    /// Samples of `width` bits as they are.
    fn verbatim(
        &self,
        bits: &mut BitReader,
        width: u32,
        out: &mut [i32],
        places: &[usize],
    ) -> Result<()> {
        if width == 0 {
            // A few bytes would be a packet full of zeros.
            return Err(Error::Malformed("verbatim samples of no bits"));
        }
        for frame in out.chunks_exact_mut(self.config.channels) {
            for &place in places {
                frame[place] = predict::wrap(bits.u(width)? as i32, width);
            }
        }
        Ok(())
    }

    fn compressed(
        &mut self,
        bits: &mut BitReader,
        count: usize,
        low_bits: u32,
        out: &mut [i32],
        places: &[usize],
    ) -> Result<()> {
        let config = &self.config;
        let width = places.len();
        // The difference of two channels takes one bit more than they do.
        let sample_bits = config.bit_depth - low_bits + width as u32 - 1;
        // Only the low five bits count in CoreAudio.
        let mix_shift = bits.u(8)? & 31;
        // CoreAudio takes the weight as signed. Encoders write 0 to 4.
        let mix_weight = bits.u(8)? as u8 as i8 as i32;

        let mut predictors = [Predictor::default(); 2];
        let mut params = [Params::default(); 2];
        let mut extra_delta = [false; 2];
        for c in 0..width {
            // CoreAudio takes any type but 0 as a second, first order pass.
            extra_delta[c] = bits.u(4)? != 0;
            let p = &mut predictors[c];
            p.shift = bits.u(4)?;
            params[c] = Params {
                initial_history: config.initial_history,
                history_mult: bits.u(3)? * config.history_mult / 4,
                max_rice: config.max_rice,
                escape_bits: sample_bits,
            };
            p.order = bits.u(5)? as usize;
            for coef in &mut p.coefs[..p.order] {
                *coef = bits.u(16)? as i16 as i32;
            }
        }

        let low_at = bits.bit_pos();
        let low_len = count * width * low_bits as usize;
        if low_len > bits.bits_left() {
            return Err(Error::Malformed("the packet ends early"));
        }
        bits.set_bit_pos(low_at + low_len);
        let mut low = Low {
            data: bits.data(),
            bit_pos: low_at,
            bits: low_bits,
            // CoreAudio reads them for the other depths as well, for nothing.
            kept: matches!(config.bit_depth, 24 | 32),
        };
        if !(1..=32).contains(&sample_bits) || config.max_rice == 0 {
            for c in 0..width {
                let x = &mut self.wide[c];
                x.resize(count, 0);
                wide::read(bits, &params[c], x)?;
                if extra_delta[c] {
                    let delta = Predictor {
                        order: predict::DELTA_ORDER,
                        ..predictors[c]
                    };
                    wide::restore(&delta, x, sample_bits);
                }
                wide::restore(&predictors[c], x, sample_bits);
            }
            for (i, frame) in out.chunks_exact_mut(config.channels).enumerate() {
                let (x, y) = (self.wide[0][i], self.wide[width - 1][i]);
                let (left, right) = if width == 1 || mix_weight == 0 {
                    (x, y)
                } else {
                    let right = x - (y * i64::from(mix_weight) >> mix_shift);
                    (right + y, right)
                };
                for (&place, sample) in places.iter().zip([left, right]) {
                    frame[place] = low.join(sample as i32);
                    if config.bit_depth < 32 {
                        frame[place] = predict::wrap(frame[place], config.bit_depth);
                    }
                }
            }
            return Ok(());
        }
        for c in 0..width {
            let x = &mut self.work[c];
            x.resize(count, 0);
            let end = residual::read(bits.data(), bits.bit_pos(), &params[c], x)
                .ok_or(Error::Malformed("a run of zeros goes past the packet"))?;
            if end > bits.len_bits() {
                return Err(Error::Malformed("the packet ends early"));
            }
            bits.set_bit_pos(end);
            if extra_delta[c] {
                predict::accumulate(x, sample_bits);
            }
        }

        let channels = config.channels;
        let [x, y] = &mut self.work;
        if let [place] = *places {
            predict::restore(&predictors[0], x, sample_bits, self.simd);
            for (frame, &x) in out.chunks_exact_mut(channels).zip(x.iter()) {
                frame[place] = low.join(x);
            }
            return Ok(());
        }
        predict::restore_pair(&predictors, x, y, sample_bits, self.simd);
        let pairs = x.iter().zip(y.iter()).map(|(&x, &y)| {
            if mix_weight == 0 {
                (x, y)
            } else {
                // `y` is the difference, `x` a weighted mean.
                let right = x.wrapping_sub(y.wrapping_mul(mix_weight) >> mix_shift);
                (right.wrapping_add(y), right)
            }
        });
        match (channels, low_bits) {
            (2, 0) => {
                for (frame, (left, right)) in out.chunks_exact_mut(2).zip(pairs) {
                    frame[0] = left;
                    frame[1] = right;
                }
            }
            _ => {
                let (first, second) = (places[0], places[1]);
                for (frame, (left, right)) in out.chunks_exact_mut(channels).zip(pairs) {
                    frame[first] = low.join(left);
                    frame[second] = low.join(right);
                }
            }
        }
        // Residuals of a damaged packet can add up to more than the samples
        // had. Keep the promise of the bit depth.
        if sample_bits + low_bits > config.bit_depth && config.bit_depth < 32 {
            for frame in out.chunks_exact_mut(channels) {
                for &place in places {
                    frame[place] = predict::wrap(frame[place], config.bit_depth);
                }
            }
        }
        Ok(())
    }
}

/// The low bits that were shifted off the samples before they were coded.
struct Low<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bits: u32,
    kept: bool,
}

impl Low<'_> {
    /// Puts the next low bits below `high`.
    #[inline(always)]
    fn join(&mut self, high: i32) -> i32 {
        if self.bits == 0 || !self.kept {
            return high;
        }
        let at = self.bit_pos >> 3;
        let word = match self.data.get(at..at + 4) {
            Some(bytes) => u32::from_be_bytes(bytes.try_into().unwrap_or_default()),
            None => (at..at + 4).fold(0, |word, i| {
                word << 8 | self.data.get(i).copied().unwrap_or(0) as u32
            }),
        };
        let low = (word << (self.bit_pos & 7)) >> (32 - self.bits);
        self.bit_pos += self.bits as usize;
        (high << self.bits) | low as i32
    }
}

/// A data stream element: bytes for someone else.
fn skip_data(bits: &mut BitReader) -> Result<()> {
    bits.skip(4)?;
    let aligned = bits.flag()?;
    let mut bytes = bits.u(8)?;
    if bytes == 255 {
        bytes += bits.u(8)?;
    }
    if aligned {
        bits.byte_align()?;
    }
    Ok(bits.skip(8 * bytes)?)
}

/// A fill element: padding.
fn skip_fill(bits: &mut BitReader) -> Result<()> {
    let mut bytes = bits.u(4)?;
    if bytes == 15 {
        bytes += bits.u(8)?.saturating_sub(1);
    }
    Ok(bits.skip(8 * bytes)?)
}
