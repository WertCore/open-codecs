//! The lossless extension of DTS-HD Master Audio (clause 8).

use oc_bitstream::BitReader;

use crate::crc::crc16;
use crate::subband::clip24;
use crate::substream::SAMPLE_RATES;
use crate::{downmix_coefficient, tables, DownmixKind, Error};

pub const SYNC_XLL: u32 = 0x41a2_9547;
/// Bytes of a frame that say how long it is.
pub const PREFIX: usize = 10;

/// Size of the lossless frame that starts `data`, once enough of it is there.
pub fn frame_size(data: &[u8]) -> Result<Option<usize>, Error> {
    if data.len() < PREFIX {
        return Ok(None);
    }
    let mut r = BitReader::new(data);
    if r.u(32)? != SYNC_XLL {
        return Err(Error::Malformed("no XLL sync word"));
    }
    r.skip(12)?;
    let bits = r.u(5)? + 1;
    Ok(Some(r.u(bits)? as usize + 1))
}

/// Parameters of one frequency band of a channel set.
#[derive(Clone, Debug, Default)]
struct Band {
    /// Original position of each coded channel, when they were paired.
    order: Option<Vec<usize>>,
    pair_factors: Vec<i32>,
    /// Bands above the first: the channels are in the lower ones here, too.
    mixed: bool,
    adaptive_order: Vec<usize>,
    fixed_order: Vec<usize>,
    /// Indices of the quantised reflection coefficients, by channel.
    reflection: Vec<Vec<i32>>,
    low_part_size: usize,
    low_bits: Vec<u32>,
    dropped_bits: Vec<u32>,
}

/// A channel set sub-header (Table 8-4).
#[derive(Clone, Debug)]
pub struct SetHeader {
    pub channels: usize,
    /// A set bit marks a channel that does not build on the core.
    pub independent: u32,
    /// Bits of the source samples, and of the words they were stored in.
    pub resolution: u32,
    pub width: u32,
    pub sample_rate: u32,
    /// The encoder made the samples from a lower sampling frequency.
    pub interpolated: bool,
    pub replacement: u32,
    pub active: bool,
    pub primary: bool,
    pub hierarchical: bool,
    pub downmix_kind: Option<DownmixKind>,
    /// The channels of lower sets contain a mix of this one.
    pub embedded: bool,
    /// For each target channel: the inverse of its scale in Q16, and the gain
    /// of every channel of this set in Q15.
    pub downmix: Vec<Target>,
    /// Speakers by the bits of Table 6-22.
    pub speakers: Option<u32>,
    /// Loudspeaker feeds to make of channels that are none themselves.
    pub mapping: Option<Mapping>,
    bands: Vec<Band>,
}

impl SetHeader {
    pub fn bands(&self) -> usize {
        self.bands.len()
    }

    /// Some channels are residuals to the core.
    pub fn needs_core(&self) -> bool {
        (0..self.channels).any(|ch| self.independent >> ch & 1 == 0)
    }

    /// The channels before this set contain a mix of it.
    pub fn is_mixed_in(&self) -> bool {
        self.embedded && !self.primary
    }

    /// The header as it applies to frequency band 1, which never needs a core and
    /// may not be there.
    pub fn of_upper_band(&self) -> SetHeader {
        SetHeader {
            independent: (1 << self.channels) - 1,
            embedded: self.embedded && self.bands.get(1).is_some_and(|band| band.mixed),
            ..self.clone()
        }
    }

    /// Sampling frequency of frequency band 0 alone.
    pub fn band_rate(&self) -> u32 {
        self.sample_rate / self.bands.len() as u32
    }
}

/// How channels that describe a sound field become loudspeaker feeds.
#[derive(Clone, Debug, PartialEq)]
pub struct Mapping {
    /// By the bits of Table 6-22, or `None` for positions in angles.
    pub speakers: Option<u32>,
    /// For each loudspeaker the gain of every channel.
    pub gains: Vec<Vec<f64>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// In Q15.
    pub scale: i32,
    /// The channels were turned around for the mix.
    pub negative: bool,
    /// In Q16.
    pub inverse_scale: i32,
    pub gains: Vec<i32>,
}

/// Samples of band 0 that joining the bands needs from before the frame.
pub const HISTORY: usize = 7;

/// One decoded channel set.
#[derive(Clone, Debug)]
pub struct Set {
    pub header: SetHeader,
    /// High parts of the samples of frequency band 0, by channel.
    pub samples: Vec<Vec<i32>>,
    pub low: Vec<LowPart>,
    /// Frequency band 1, for sampling frequencies above 96 kHz.
    pub upper: Option<UpperBand>,
}

/// What a set has beyond the sampling frequency of band 0.
#[derive(Clone, Debug)]
pub struct UpperBand {
    pub samples: Vec<Vec<i32>>,
    /// Samples before the first ones, for each channel (8.5.2.4).
    pub history: Vec<[i32; HISTORY]>,
}

/// The channel sets of a frame.
pub struct Sets {
    pub list: Vec<Set>,
    /// More follows the channel sets than padding. The standard does not say
    /// what; DTS:X streams have their height channels and objects there.
    pub beyond: bool,
}

/// Common header (Table 8-1).
struct Header {
    size: usize,
    frame_size: usize,
    sets: usize,
    segments: usize,
    samples: usize,
    size_bits: u32,
    checksums: u32,
    split: bool,
    mask_bits: u32,
    fixed_low_bits: u32,
}

/// Samples per channel of a frame in one frequency band. An extension
/// substream lasts at most 4096 periods of a clock of 32 to 48 kHz (clause
/// 7.5.2), and a band has at most twice that sampling frequency (8.2.5).
const MAX_SAMPLES: usize = 2 * 4096;

/// Channels in a frame: an asset can have that many (`nuTotalNumChs`).
pub const MAX_CHANNELS: usize = 256;

/// Decodes a lossless frame. `speaker_feeds` repeats a flag of the asset
/// descriptor that decides about fields of the set headers.
///
/// Band 1 holds what lies above 48 kHz, for sampling frequencies up to 192 kHz.
/// Frames with four bands give the first two, where the standard lets a
/// decoder for 192 kHz stop (clause 8.2.5).
pub fn decode(data: &[u8], speaker_feeds: bool) -> Result<Sets, Error> {
    let header = read_header(data)?;
    let data = data
        .get(..header.frame_size)
        .ok_or(Error::Malformed("XLL frame ends early"))?;
    let mut position = header.size;
    let mut sets: Vec<SetHeader> = Vec::with_capacity(header.sets);
    for _ in 0..header.sets {
        let rest = &data[position.min(data.len())..];
        let size = BitReader::new(rest).u(10)? as usize + 1;
        let own = rest
            .get(..size)
            .ok_or(Error::Malformed("XLL channel set header ends early"))?;
        if crc16(own) != 0 {
            return Err(Error::Malformed("XLL channel set header checksum"));
        }
        let set = read_set_header(own, &header, &sets, speaker_feeds)?;
        let earlier: usize = sets.iter().map(|set| set.channels).sum();
        if earlier + set.channels > MAX_CHANNELS {
            return Err(Error::Unsupported("XLL frames of more than 256 channels"));
        }
        sets.push(set);
        position += size;
    }

    // Navigation table (clause 8.4.2): the size of every piece of the frame.
    let mut r = BitReader::new(data);
    r.set_bit_pos(position * 8);
    let bands = sets.iter().map(|set| set.bands.len()).max().unwrap_or(0);
    // Every piece has at least one byte.
    let pieces: usize = sets.iter().map(|set| set.bands.len()).sum::<usize>() * header.segments;
    if pieces > data.len() {
        return Err(Error::Malformed("XLL navigation table size"));
    }
    let mut sizes = Vec::with_capacity(pieces);
    let mut used = 0;
    for band in 0..bands {
        for _ in 0..header.segments {
            for set in &sets {
                if set.bands.len() > band {
                    // Together within the frame, so sums of them fit a `usize`.
                    let size = r.u(header.size_bits)? as usize;
                    if size >= data.len() - used {
                        return Err(Error::Malformed("XLL navigation table size"));
                    }
                    used += size + 1;
                    sizes.push(size + 1);
                }
            }
        }
    }
    r.byte_align()?;
    r.skip(16)?;
    let end = r.bit_pos() / 8;
    if crc16(&data[position..end]) != 0 {
        return Err(Error::Malformed("XLL navigation table checksum"));
    }

    let first = &sets[0];
    let base = first.sample_rate as usize / first.bands.len();
    let lengths = sets
        .iter()
        .map(|set| {
            let rate = set.sample_rate as usize / set.bands.len();
            let samples = header.samples * rate / base.max(1);
            if samples == 0 || samples * header.segments > MAX_SAMPLES {
                return Err(Error::Malformed("XLL segment length"));
            }
            Ok(samples)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let body = &data[end..];
    let beyond = body.len() > used + 3;
    let after_first: usize = sets.len() * header.segments;
    let start = sizes[..after_first].iter().sum::<usize>();
    let read = |field| -> Result<_, Error> {
        let lower = read_band(0, body, &sizes, &sets, &lengths, &header, field)?;
        if bands < 2 {
            return Ok((lower, Vec::new()));
        }
        let (body, sizes) = (body.get(start..).unwrap_or(&[]), &sizes[after_first..]);
        let upper = read_band(1, body, sizes, &sets, &lengths, &header, field)?;
        Ok((lower, upper))
    };
    let (lower, upper) = match read(None) {
        // Table 8-4 codes the parameters of 16-bit audio in four bits, but
        // real streams have five. Only the right size uses up every segment.
        Err(_) if sets.iter().any(|set| set.width <= 16) => read(Some(5))?,
        result => result?,
    };
    let mut upper = upper.into_iter();
    let list = sets
        .into_iter()
        .zip(lower)
        .map(|(set, decoder)| {
            let (samples, low) = decoder.finish(&set.bands[0], header.fixed_low_bits);
            let upper = upper.next().filter(|_| set.bands.len() > 1).map(|decoder| {
                let history = decoder.history.clone();
                let (mut samples, low) = decoder.finish(&set.bands[1], header.fixed_low_bits);
                low.iter()
                    .zip(&mut samples)
                    .for_each(|(low, v)| low.append_to(v));
                UpperBand { samples, history }
            });
            Set {
                upper,
                header: set,
                samples,
                low,
            }
        })
        .collect();
    Ok(Sets { list, beyond })
}

/// Reads a frequency band of all segments and channel sets. `field` overrides
/// the size of the coding parameters.
fn read_band(
    index: usize,
    data: &[u8],
    sizes: &[usize],
    sets: &[SetHeader],
    lengths: &[usize],
    header: &Header,
    field: Option<u32>,
) -> Result<Vec<BandDecoder>, Error> {
    let several = (header.sets > 1) as u32;
    let mut decoders: Vec<BandDecoder> = sets
        .iter()
        .zip(lengths)
        .map(|(set, &samples)| {
            let field = field.unwrap_or(match set.width {
                17.. => 5,
                9.. => 4 + several,
                _ => 3 + several,
            });
            BandDecoder::new(set.channels, samples, header.segments, field)
        })
        .collect();
    let mut position = 0;
    let mut sizes = sizes.iter();
    for segment in 0..header.segments {
        for (set, decoder) in sets.iter().zip(&mut decoders) {
            if set.bands.len() <= index {
                continue;
            }
            let size = sizes.next().copied().unwrap_or(0);
            let piece = data
                .get(position..position + size)
                .ok_or(Error::Malformed("XLL segment ends early"))?;
            position += size;
            decoder.read_segment(index, piece, segment, set, header)?;
        }
    }
    Ok(decoders)
}

fn read_header(data: &[u8]) -> Result<Header, Error> {
    let mut r = BitReader::new(data);
    if r.u(32)? != SYNC_XLL {
        return Err(Error::Malformed("no XLL sync word"));
    }
    let version = r.u(4)? + 1;
    if version > 1 {
        return Err(Error::Unsupported("XLL syntax version above 1"));
    }
    let size = r.u(8)? as usize + 1;
    match data.get(4..size) {
        Some(own) if crc16(own) == 0 => {}
        _ => return Err(Error::Malformed("XLL header checksum")),
    }
    let bits = r.u(5)? + 1;
    let frame_size = r.u(bits)? as usize + 1;
    let sets = r.u(4)? as usize + 1;
    let segments = 1usize << r.u(4)?;
    let samples = 1usize << r.u(4)?;
    let size_bits = r.u(5)? + 1;
    let checksums = r.u(2)?;
    let split = r.flag()?;
    let mask_bits = r.u(5)? + 1;
    let fixed_low_bits = if split { r.u(4)? } else { 0 };
    if segments * samples > MAX_SAMPLES {
        return Err(Error::Malformed("XLL frame length"));
    }
    Ok(Header {
        size,
        frame_size,
        sets,
        segments,
        samples,
        size_bits,
        checksums,
        split,
        mask_bits,
        fixed_low_bits,
    })
}

/// C, L, R, Ls, Rs and LFE in Table 6-22.
const SURROUND: u32 = 0x3f;

/// Codes 0, 1, 2, 3, ... stand for 0, -1, 1, -2, ...
#[inline(always)]
fn signed(code: u32) -> i32 {
    (code >> 1) as i32 ^ -((code & 1) as i32)
}

fn read_set_header(
    data: &[u8],
    header: &Header,
    earlier: &[SetHeader],
    speaker_feeds: bool,
) -> Result<SetHeader, Error> {
    let mut r = BitReader::new(data);
    r.skip(10)?;
    let channels = r.u(4)? as usize + 1;
    // The first channel is the last bit read.
    let independent = r.u(channels as u32)?;
    let resolution = r.u(5)? + 1;
    let width = r.u(5)? + 1;
    let sample_rate = SAMPLE_RATES[r.u(4)? as usize];
    let interpolated = r.u(2)? > 0;
    let replacement = r.u(2)?;
    let active = replacement == 0 || r.flag()?;
    if resolution > width {
        return Err(Error::Malformed("XLL sample width"));
    }

    let mut set = SetHeader {
        channels,
        independent,
        resolution,
        width,
        sample_rate,
        interpolated,
        replacement,
        active,
        primary: true,
        hierarchical: true,
        downmix_kind: None,
        embedded: false,
        downmix: Vec::new(),
        speakers: None,
        mapping: None,
        bands: Vec::new(),
    };
    if speaker_feeds {
        set.primary = r.flag()?;
        let has_downmix = r.flag()?;
        set.embedded = has_downmix && r.flag()?;
        if has_downmix && set.primary {
            set.downmix_kind = DownmixKind::from_code(r.u(3)?);
            if set.downmix_kind.is_none() {
                return Err(Error::Malformed("XLL downmix type"));
            }
        }
        set.hierarchical = r.flag()?;
        if has_downmix {
            let targets = match set.downmix_kind {
                Some(kind) => kind.outputs(),
                None => earlier
                    .iter()
                    .filter(|set| set.hierarchical && set.replacement == 0)
                    .map(|set| set.channels)
                    .sum(),
            };
            for _ in 0..targets {
                let target = read_target(&mut r, channels, set.primary)?;
                set.downmix.push(target);
            }
        }
        if r.flag()? {
            set.speakers = Some(r.u(header.mask_bits)?);
        } else {
            for _ in 0..channels {
                r.skip(25)?;
            }
        }
    } else if r.flag()? {
        let bits = 6 + 2 * r.u(3)?;
        let one = 1i32 << (bits - 4);
        for _ in 0..r.u(2)? + 1 {
            let active = r.u(channels as u32)?;
            let count = r.u(6)? as usize + 1;
            let speakers = match r.flag()? {
                true => Some(r.u(header.mask_bits)?),
                false => None,
            };
            let mut gains = vec![vec![0.0; channels]; count];
            for gains in &mut gains {
                if speakers.is_none() {
                    r.skip(25)?;
                }
                for (ch, gain) in gains.iter_mut().enumerate() {
                    if active >> ch & 1 != 0 {
                        let code = (r.u(bits)? << (32 - bits)) as i32 >> (32 - bits);
                        *gain = f64::from(code) / f64::from(one);
                    }
                }
            }
            if speakers.is_some_and(|mask| mask.count_ones() as usize != count) {
                return Err(Error::Malformed("XLL speaker mask"));
            }
            // One of the layouts is 5.1, which is the one to take.
            let mapping = Mapping { speakers, gains };
            if speakers == Some(SURROUND) || set.mapping.is_none() {
                set.mapping = Some(mapping);
            }
        }
    }

    // Table 8-4 has two bands for 0 and four for 1. The prose after it says
    // otherwise, but the checksums of real streams agree with the table.
    let bands = match sample_rate > 96000 {
        true if r.flag()? => 4,
        true => 2,
        false => 1,
    };
    let order_bits = usize::BITS - (channels - 1).leading_zeros();
    for index in 0..bands {
        let mut band = Band::default();
        if r.flag()? {
            let order = (0..channels)
                .map(|_| Ok(r.u(order_bits)? as usize))
                .collect::<Result<Vec<_>, Error>>()?;
            let mut seen = 0u32;
            order.iter().for_each(|&at| seen |= 1 << at);
            if seen != (1 << channels) - 1 {
                return Err(Error::Malformed("XLL channel order"));
            }
            for _ in 0..channels / 2 {
                let factor = if r.flag()? { signed(r.u(7)?) } else { 0 };
                band.pair_factors.push(factor);
            }
            band.order = Some(order);
        }
        for _ in 0..channels {
            band.adaptive_order.push(r.u(4)? as usize);
        }
        for ch in 0..channels {
            let order = match band.adaptive_order[ch] {
                0 => r.u(2)? as usize,
                _ => 0,
            };
            band.fixed_order.push(order);
        }
        for &order in &band.adaptive_order {
            let indices = (0..order)
                .map(|_| Ok(signed(r.u(8)?)))
                .collect::<Result<Vec<_>, Error>>()?;
            if indices.contains(&-128) {
                return Err(Error::Malformed("XLL reflection coefficient"));
            }
            band.reflection.push(indices);
        }
        // Band 0 follows the split flag of the frame; the others have flags
        // of their own.
        if index > 0 && set.embedded {
            band.mixed = r.flag()?;
        }
        let split = if index == 0 { header.split } else { r.flag()? };
        if split {
            band.low_part_size = r.u(header.size_bits)? as usize;
        }
        band.low_bits = read_nibbles(&mut r, channels, split)?;
        let reduced = if index == 0 { header.split } else { r.flag()? };
        band.dropped_bits = read_nibbles(&mut r, channels, reduced)?;
        set.bands.push(band);
    }
    Ok(set)
}

fn read_nibbles(r: &mut BitReader, count: usize, present: bool) -> Result<Vec<u32>, Error> {
    (0..count)
        .map(|_| Ok(if present { r.u(4)? } else { 0 }))
        .collect()
}

/// The scale of one target channel and the gains into it (C.9). The downmix
/// of a primary set is only a suggestion to the player and has no scales.
fn read_target(r: &mut BitReader, channels: usize, primary: bool) -> Result<Target, Error> {
    const UNITY: u32 = 0x1f1;
    let code = if primary { UNITY } else { r.u(9)? };
    let index = (code & 0xff) as usize;
    let inverse = index
        .checked_sub(41)
        .and_then(|index| tables::INV_DOWNMIX.get(index));
    let Some(&inverse) = inverse else {
        return Err(Error::Malformed("XLL downmix scale"));
    };
    let gains = (0..channels)
        .map(|_| downmix_coefficient(r.u(9)?).ok_or(Error::Malformed("XLL downmix coefficient")))
        .collect::<Result<Vec<_>, Error>>()?;
    // C.9 gives the scale a sign as well. The public stream with three channel
    // sets has it negative and rebuilds its sources only when it is ignored. It
    // counts for who listens to the mix.
    Ok(Target {
        scale: tables::DOWNMIX[index - 1] as i32,
        negative: code & 0x100 == 0,
        inverse_scale: inverse as i32,
        gains,
    })
}

/// How the residuals of one channel, or of all, are coded in a segment.
#[derive(Clone, Copy, Default)]
struct CodeParameters {
    rice: bool,
    /// Bits of isolated samples in hybrid Rice coding, or 0.
    isolated_bits: u32,
    /// Bits before and after the predictor start.
    start_bits: u32,
    bits: u32,
}

/// Residuals of one channel set in one frequency band.
struct BandDecoder {
    segment_length: usize,
    /// Bits of a coding parameter.
    field: u32,
    channels: Vec<Vec<i32>>,
    low: Vec<Vec<i32>>,
    history: Vec<[i32; HISTORY]>,
    joint: bool,
    parameters: Vec<CodeParameters>,
}

impl BandDecoder {
    fn new(channels: usize, segment_length: usize, segments: usize, field: u32) -> Self {
        BandDecoder {
            segment_length,
            field,
            channels: vec![vec![0; segment_length * segments]; channels],
            low: vec![Vec::new(); channels],
            history: vec![[0; HISTORY]; channels],
            joint: false,
            parameters: Vec::new(),
        }
    }

    fn read_segment(
        &mut self,
        index: usize,
        data: &[u8],
        segment: usize,
        set: &SetHeader,
        header: &Header,
    ) -> Result<(), Error> {
        let band = &set.bands[index];
        let split = data
            .len()
            .checked_sub(band.low_part_size)
            .ok_or(Error::Malformed("XLL low part size"))?;
        let (mut high, low) = data.split_at(split);
        if header.checksums > 0 {
            if crc16(high) != 0 || high.len() < 2 {
                return Err(Error::Malformed("XLL segment checksum"));
            }
            high = &high[..high.len() - 2];
        }
        if header.checksums > 1 && !low.is_empty() && crc16(low) != 0 {
            return Err(Error::Malformed("XLL low part checksum"));
        }
        let mut r = BitReader::new(high);
        self.read_high(index, &mut r, segment, set)?;
        // Clause 8.4.4: the codes must end where the segment does.
        if r.bits_left() > 7 {
            return Err(Error::Malformed("XLL segment has data left over"));
        }

        let mut r = BitReader::new(low);
        for (ch, &bits) in band.low_bits.iter().enumerate() {
            if bits > 0 {
                let out = &mut self.low[ch];
                for _ in 0..self.segment_length {
                    out.push(r.u(bits)? as i32);
                }
            }
        }
        Ok(())
    }

    fn read_high(
        &mut self,
        index: usize,
        r: &mut BitReader,
        segment: usize,
        set: &SetHeader,
    ) -> Result<(), Error> {
        let band = &set.bands[index];
        let field = self.field;
        if segment == 0 || !r.flag()? {
            self.joint = r.flag()?;
            let count = if self.joint { 1 } else { set.channels };
            self.parameters = vec![CodeParameters::default(); count];
            for p in &mut self.parameters {
                p.rice = r.flag()?;
                if !self.joint && p.rice && r.flag()? {
                    p.isolated_bits = r.u(field)? + 1;
                }
            }
            for p in &mut self.parameters {
                // A linear code of more than zero bits has one for the sign.
                let extend = |bits: u32| bits + (!p.rice && bits > 0) as u32;
                if segment == 0 {
                    p.start_bits = extend(r.u(field)?);
                }
                p.bits = extend(r.u(field)?);
            }
        }
        let highest = band.adaptive_order.iter().max().copied().unwrap_or(0);
        let first = segment * self.segment_length;
        for ch in 0..set.channels {
            let p = self.parameters[if self.joint { 0 } else { ch }];
            let start = match (segment, self.joint) {
                (0, true) => highest,
                (0, false) => band.adaptive_order[ch],
                _ => 0,
            };
            let out = &mut self.channels[ch][first..first + self.segment_length];
            if start > out.len() {
                return Err(Error::Malformed("XLL segment length"));
            }
            let (head, tail) = out.split_at_mut(start);
            if !p.rice {
                read_linear(r, head, p.start_bits)?;
                read_linear(r, tail, p.bits)?;
            } else {
                read_rice(r, head, p.start_bits)?;
                if p.isolated_bits > 0 {
                    read_hybrid(r, tail, p, self.segment_length)?;
                } else {
                    read_rice(r, tail, p.bits)?;
                }
            }
        }
        if segment == 0 && index % 2 == 1 {
            let bits = r.u(5)? + 1;
            for v in self.history.iter_mut().flatten() {
                *v = r.u(bits)? as i32;
            }
        }
        Ok(())
    }

    /// Undoes prediction and channel pairing.
    fn finish(mut self, band: &Band, fixed_low_bits: u32) -> (Vec<Vec<i32>>, Vec<LowPart>) {
        for (ch, samples) in self.channels.iter_mut().enumerate() {
            match band.adaptive_order[ch] {
                0 => undo_fixed_prediction(samples, band.fixed_order[ch]),
                _ => undo_adaptive_prediction(samples, &band.reflection[ch]),
            }
        }
        if let Some(order) = &band.order {
            for (pair, &factor) in self.channels.chunks_exact_mut(2).zip(&band.pair_factors) {
                if factor != 0 {
                    let (basis, other) = pair.split_at_mut(1);
                    for (v, &b) in other[0].iter_mut().zip(&basis[0]) {
                        *v = v.wrapping_add(((b as i64 * factor as i64 + 4) >> 3) as i32);
                    }
                }
            }
            let mut sorted = vec![Vec::new(); order.len()];
            for (samples, &at) in self.channels.into_iter().zip(order) {
                sorted[at] = samples;
            }
            self.channels = sorted;
        }
        let low = self.low.into_iter().enumerate().map(|(ch, samples)| {
            let (bits, dropped) = (band.low_bits[ch], band.dropped_bits[ch]);
            // After a reduction the low part has one more bit, for dither.
            let shift = if fixed_low_bits > 0 {
                fixed_low_bits
            } else {
                bits - (bits > 0 && dropped > 0) as u32 + dropped
            };
            LowPart {
                shift,
                dropped,
                samples,
            }
        });
        (self.channels, low.collect())
    }
}

/// The least significant bits of a channel, coded apart (clause 8.6.1).
#[derive(Clone, Debug, Default)]
pub struct LowPart {
    /// Bits below the high part.
    pub shift: u32,
    /// Of those, bits that authoring took away.
    dropped: u32,
    samples: Vec<i32>,
}

impl LowPart {
    /// Joins the high part of a channel with this one.
    pub fn append_to(&self, high: &mut [i32]) {
        if self.shift > 0 {
            high.iter_mut()
                .for_each(|v| *v = v.wrapping_shl(self.shift));
        }
        for (v, &low) in high.iter_mut().zip(&self.samples) {
            *v = v.wrapping_add(low << self.dropped);
        }
    }
}

fn read_linear(r: &mut BitReader, out: &mut [i32], bits: u32) -> Result<(), Error> {
    if bits > 0 {
        for v in out {
            *v = signed(r.u(bits)?);
        }
    }
    Ok(())
}

/// The zeros before the next one bit, which is consumed as well.
#[inline]
fn read_unary(r: &mut BitReader) -> Result<u32, Error> {
    let mut count = 0;
    loop {
        let zeros = r.peek32().leading_zeros();
        if zeros < 32 {
            r.skip(zeros + 1)?;
            return Ok(count + zeros);
        }
        r.skip(32)?;
        count += 32;
    }
}

#[inline]
fn read_rice_code(r: &mut BitReader, bits: u32) -> Result<i32, Error> {
    let word = r.peek32();
    let zeros = word.leading_zeros();
    if zeros + 1 + bits <= 32 {
        // One read covers the whole code.
        r.skip(zeros + 1 + bits)?;
        let rest = ((word as u64) << (zeros + 1)) as u32 as u64;
        return Ok(signed((zeros << bits) | (rest >> (32 - bits)) as u32));
    }
    let high = read_unary(r)?;
    Ok(signed((high << bits) | r.u(bits)?))
}

fn read_rice(r: &mut BitReader, out: &mut [i32], bits: u32) -> Result<(), Error> {
    for v in out {
        *v = read_rice_code(r, bits)?;
    }
    Ok(())
}

/// Hybrid Rice codes: samples at listed places are linear.
fn read_hybrid(
    r: &mut BitReader,
    out: &mut [i32],
    p: CodeParameters,
    segment_length: usize,
) -> Result<(), Error> {
    let place_bits = segment_length.trailing_zeros();
    out.fill(0);
    for _ in 0..r.u(place_bits)? {
        let place = r.u(place_bits)? as usize;
        *out.get_mut(place)
            .ok_or(Error::Malformed("XLL isolated sample place"))? = 1;
    }
    for v in out {
        *v = if *v == 0 {
            read_rice_code(r, p.bits)?
        } else {
            signed(r.u(p.isolated_bits)?)
        };
    }
    Ok(())
}

/// Clause 8.5.3: each order is a running sum.
fn undo_fixed_prediction(samples: &mut [i32], order: usize) {
    for _ in 0..order {
        let mut sum = 0i32;
        for v in samples.iter_mut() {
            sum = sum.wrapping_add(*v);
            *v = sum;
        }
    }
}

/// Predictor coefficients in Q16 from the indices of quantised reflection
/// coefficients (clause 8.5.4).
fn predictor(indices: &[i32]) -> [i64; 16] {
    let mut c = [0i64; 16];
    for (order, &index) in indices.iter().enumerate() {
        let magnitude = tables::REFLECTION[index.unsigned_abs() as usize] as i64;
        let k = if index < 0 { -magnitude } else { magnitude };
        for m in 0..(order + 1) / 2 {
            let (a, b) = (c[m], c[order - 1 - m]);
            c[m] = a + ((k * b + (1 << 15)) >> 16);
            c[order - 1 - m] = b + ((k * a + (1 << 15)) >> 16);
        }
        c[order] = k;
    }
    c
}

fn undo_adaptive_prediction(samples: &mut [i32], indices: &[i32]) {
    let order = indices.len();
    let c = predictor(indices);
    for n in order..samples.len() {
        let sum: i64 = samples[n - order..n]
            .iter()
            .rev()
            .zip(&c)
            .map(|(&v, &c)| (v as i64).wrapping_mul(c))
            .fold(0, i64::wrapping_add);
        let predicted = clip24(sum.wrapping_add(1 << 15) >> 16);
        samples[n] = samples[n].wrapping_sub(predicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_bitstream::BitWriter;

    #[test]
    fn codes_alternate_in_sign() {
        assert_eq!([0, 1, 2, 3, 4].map(signed), [0, -1, 1, -2, 2]);
        assert_eq!(signed(u32::MAX), i32::MIN);
    }

    #[test]
    fn rice_codes_of_every_length_are_read() {
        for bits in [0u32, 1, 7, 15, 31] {
            let values: [i32; 7] = [0, -1, 1, 1000 >> (12u32.saturating_sub(bits)), -3, 5, 0];
            let mut w = BitWriter::new();
            for v in values {
                let code = if v < 0 {
                    (-(v + 1) as u32) * 2 + 1
                } else {
                    v as u32 * 2
                };
                for _ in 0..code >> bits {
                    w.u(0, 1);
                }
                w.u(1, 1);
                w.u(code & ((1u64 << bits) - 1) as u32, bits);
            }
            let data = w.into_bytes();
            let mut r = BitReader::new(&data);
            let mut out = [0; 7];
            read_rice(&mut r, &mut out, bits).unwrap();
            assert_eq!(out, values, "{bits}");
        }
        assert!(read_unary(&mut BitReader::new(&[0; 50])).is_err());
    }

    #[test]
    fn fixed_prediction_follows_the_recursion() {
        // A parabola has a constant second difference.
        let mut samples = [0, 1, 1, 1, 1, 1];
        undo_fixed_prediction(&mut samples, 2);
        assert_eq!(samples, [0, 1, 3, 6, 10, 15]);
    }

    #[test]
    fn adaptive_prediction_undoes_the_encoder() {
        let indices = [100, -90, 30, 5];
        let c = predictor(&indices);
        let signal: Vec<i32> = (0..200).map(|n| ((n * n * 7919) % 65536) - 32768).collect();
        let mut coded = signal.clone();
        for n in 4..signal.len() {
            let sum: i64 = (0..4).map(|k| signal[n - 1 - k] as i64 * c[k]).sum();
            coded[n] = signal[n] + clip24((sum + (1 << 15)) >> 16);
        }
        undo_adaptive_prediction(&mut coded, &indices);
        assert_eq!(coded, signal);
    }
}
