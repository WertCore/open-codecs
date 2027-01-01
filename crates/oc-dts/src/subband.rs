//! Subband coding shared by the core (clauses 5.4.3 to 5.6) and its channel
//! extensions XCH (6.4) and XXCH (6.5).
//!
//! Subband samples are integers on the scale of 24-bit PCM, rounded the way
//! clause 6.3.8 spells out for the XBR residuals.

use oc_bitstream::BitReader;

use crate::huffman::{books, Decoder};
use crate::{measured, tables, Error};

pub const BANDS: usize = 32;
/// Samples the subband predictor looks back.
pub const HISTORY: usize = 4;
pub const MAX_SUBFRAMES: usize = 16;

/// The largest and smallest 24-bit samples.
pub const HIGH: i32 = (1 << 23) - 1;
pub const LOW: i32 = -(1 << 23);

#[inline]
pub fn clip24(v: i64) -> i32 {
    v.clamp(LOW as i64, HIGH as i64) as i32
}

/// Per-channel fields of the primary audio coding header (Table 5-21).
#[derive(Clone, Copy, Debug, Default)]
pub struct Coding {
    /// Active subbands.
    pub bands: usize,
    /// First subband coded with the high frequency vector book.
    vq_start: usize,
    /// Joint intensity source channel plus one, or 0.
    joint: usize,
    tmode_book: usize,
    scale_book: usize,
    abits_book: usize,
    select: [u8; 10],
    adjust: [u8; 10],
}

impl Coding {
    /// True when the scale factors index the 7-bit table.
    pub fn seven_bit_scales(&self) -> bool {
        self.scale_book == 6
    }
}

/// Reads the coding header of `count` channels, without its checksum.
///
/// Joint coding numbers its source channels from the first core channel, so a
/// channel extension passes how many channels come `before` its own (6.4.3:
/// the source index is smaller than that of the channel itself).
pub fn read_coding(r: &mut BitReader, count: usize, before: usize) -> Result<Vec<Coding>, Error> {
    let mut set = vec![Coding::default(); count];
    for c in &mut set {
        c.bands = r.u(5)? as usize + 2;
    }
    for c in &mut set {
        c.vq_start = r.u(5)? as usize + 1;
    }
    for c in &mut set {
        c.joint = r.u(3)? as usize;
    }
    for c in &mut set {
        c.tmode_book = r.u(2)? as usize;
    }
    for c in &mut set {
        c.scale_book = r.u(3)? as usize;
    }
    for c in &mut set {
        c.abits_book = r.u(3)? as usize;
    }
    for n in 0..10 {
        for c in &mut set {
            c.select[n] = r.u(SELECT_BITS[n])? as u8;
        }
    }
    for n in 0..10 {
        for c in &mut set {
            if c.select[n] < books().levels[n].len() as u8 {
                c.adjust[n] = r.u(2)? as u8;
            }
        }
    }
    for (index, c) in set.iter().enumerate() {
        if c.bands > BANDS {
            return Err(Error::Malformed("active subband count"));
        }
        if c.scale_book == 7 || c.abits_book == 7 {
            return Err(Error::Malformed("reserved code book"));
        }
        if c.joint > before + count || c.joint == before + index + 1 {
            return Err(Error::Malformed("joint intensity source channel"));
        }
    }
    Ok(set)
}

const SELECT_BITS: [u32; 10] = [1, 2, 2, 2, 2, 3, 3, 3, 3, 3];

/// Subband samples of one channel over a frame.
#[derive(Clone, Debug)]
pub struct Channel {
    /// Time rows, the first `HISTORY` of which belong to the previous frame.
    pub rows: Vec<[i32; BANDS]>,
    history: [[i32; BANDS]; HISTORY],
    /// Transition mode by subframe, which XBR may refer to.
    pub tmode: [[u8; BANDS]; MAX_SUBFRAMES],
}

impl Default for Channel {
    fn default() -> Self {
        Channel {
            rows: Vec::new(),
            history: [[0; BANDS]; HISTORY],
            tmode: [[0; BANDS]; MAX_SUBFRAMES],
        }
    }
}

impl Channel {
    pub fn start_frame(&mut self, blocks: usize, keep_history: bool) {
        self.rows.clear();
        self.rows.resize(HISTORY + blocks, [0; BANDS]);
        if keep_history {
            self.rows[..HISTORY].copy_from_slice(&self.history);
        }
    }

    /// Saves the predictor history before extensions change the samples.
    pub fn end_frame(&mut self) {
        let start = self.rows.len() - HISTORY;
        self.history.copy_from_slice(&self.rows[start..]);
    }
}

/// What a subframe needs from the frame around it.
#[derive(Clone, Copy)]
pub struct Subframe {
    pub index: usize,
    /// First block of the subframe.
    pub start: usize,
    /// Subsubframes of eight blocks.
    pub parts: usize,
}

/// Frame-wide switches of the core header.
#[derive(Clone, Copy)]
pub struct Switches {
    pub crc_present: bool,
    pub lossless_steps: bool,
    pub sync_every_part: bool,
    /// The last subsubframe has the word, too.
    pub sync_at_end: bool,
}

/// Side information of one channel in one subframe (Table 5-28).
#[derive(Clone, Copy, Default)]
pub struct Side {
    predicted: u32,
    predictor: [u16; BANDS],
    abits: [u8; BANDS],
    scales: [[i32; 2]; BANDS],
    joint_scales: [i64; BANDS],
}

/// Channels coded before a set, with their active subbands: possible sources
/// of joint intensity coding.
pub type Earlier<'a> = &'a [(usize, &'a Channel)];

/// Reads the side information of all channels up to the joint scale factors.
pub fn read_side(
    r: &mut BitReader,
    set: &[Coding],
    channels: &mut [Channel],
    earlier: Earlier,
    subframe: Subframe,
) -> Result<Vec<Side>, Error> {
    let tables = books();
    let mut sides = vec![Side::default(); set.len()];
    for (side, c) in sides.iter_mut().zip(set) {
        side.predicted = (r.u(c.bands as u32)?).reverse_bits() >> (32 - c.bands);
    }
    for (side, c) in sides.iter_mut().zip(set) {
        for band in 0..c.bands {
            if side.predicted >> band & 1 != 0 {
                side.predictor[band] = r.u(12)? as u16;
            }
        }
    }
    for (side, c) in sides.iter_mut().zip(set) {
        for band in 0..c.vq_start.min(BANDS) {
            let abits = match c.abits_book {
                5 => r.u(4)? as i32,
                6 => r.u(5)? as i32,
                book => tables.abits[book].read(r)?,
            };
            if abits > 26 {
                return Err(Error::Malformed("bit allocation index"));
            }
            side.abits[band] = abits as u8;
        }
    }
    for ((side, c), channel) in sides.iter().zip(set).zip(channels.iter_mut()) {
        let tmode = &mut channel.tmode[subframe.index];
        *tmode = [0; BANDS];
        if subframe.parts > 1 {
            for band in 0..c.vq_start.min(BANDS) {
                if side.abits[band] > 0 {
                    tmode[band] = tables.tmode[c.tmode_book].read(r)? as u8;
                }
            }
        }
    }
    for ((side, c), channel) in sides.iter_mut().zip(set).zip(channels.iter()) {
        let mut scales = ScaleReader::new(c.scale_book);
        for band in 0..c.vq_start.min(BANDS) {
            if side.abits[band] > 0 {
                side.scales[band][0] = scales.read(r)?;
                if channel.tmode[subframe.index][band] > 0 {
                    side.scales[band][1] = scales.read(r)?;
                }
            }
        }
        for band in c.vq_start..c.bands {
            side.scales[band][0] = scales.read(r)?;
        }
    }
    let mut joint_books = [0; 8];
    for (book, c) in joint_books.iter_mut().zip(set) {
        if c.joint > 0 {
            *book = r.u(3)? as usize;
            if *book == 7 {
                return Err(Error::Malformed("reserved code book"));
            }
        }
    }
    for (index, c) in set.iter().enumerate() {
        if c.joint > 0 {
            let source = c.joint - 1;
            let end = match earlier.get(source) {
                Some(&(bands, _)) => bands,
                None => set[source - earlier.len()].bands,
            };
            for band in c.bands..end {
                sides[index].joint_scales[band] = read_joint_scale(r, joint_books[index])?;
            }
        }
    }
    Ok(sides)
}

/// Reads scale factors, undoing the difference coding of the Huffman books.
pub struct ScaleReader {
    book: usize,
    index: i32,
}

impl ScaleReader {
    pub fn new(book: usize) -> Self {
        ScaleReader { book, index: 0 }
    }

    pub fn read(&mut self, r: &mut BitReader) -> Result<i32, Error> {
        match self.book {
            5 => self.index = r.u(6)? as i32,
            6 => self.index = r.u(7)? as i32,
            book => self.index += books().scales[book].read(r)?,
        }
        scale_factor(self.index as usize, self.book == 6)
    }
}

pub fn scale_factor(index: usize, seven_bit: bool) -> Result<i32, Error> {
    let table: &[i32] = if seven_bit {
        &tables::SCALE_7BIT
    } else {
        &tables::SCALE_6BIT
    };
    table
        .get(index)
        .copied()
        .ok_or(Error::Malformed("scale factor index"))
}

/// A joint intensity scale factor (D.3) in units of 2^-17.
pub fn read_joint_scale(r: &mut BitReader, book: usize) -> Result<i64, Error> {
    let index = 64
        + match book {
            5 => r.u(6)? as i32,
            6 => r.u(7)? as i32,
            book => books().scales[book].read(r)?,
        };
    let units = *tables::JOINT_SCALE
        .get(index as usize)
        .ok_or(Error::Malformed("joint scale factor index"))?;
    // 0.000064 * 2^17 = 2^23 / 10^6.
    Ok((((units as i64) << 23) + 500_000) / 1_000_000)
}

/// Copies joint intensity subbands from their source (C.3.4).
#[inline]
pub fn scale_joint(sample: i32, scale: i64) -> i32 {
    clip24((sample as i64 * scale + (1 << 16)) >> 17)
}

/// The factor of one quantiser and scale factor: a multiplier of at most 23
/// bits and the shift that follows it (clause 6.3.8).
#[derive(Clone, Copy)]
pub struct Gain {
    factor: i64,
    shift: i32,
}

impl Gain {
    /// `step` is scaled by 2^22 as in annex D.2.
    pub fn new(step: i32, scale: i32) -> Gain {
        let product = step as i64 * scale as i64;
        let excess = (64 - product.leading_zeros() as i32 - 23).max(0);
        Gain {
            factor: product >> excess,
            shift: 22 - excess,
        }
    }

    #[inline]
    pub fn apply(self, code: i32) -> i32 {
        let product = self.factor * code as i64;
        clip24(if self.shift > 0 {
            (product + (1 << (self.shift - 1))) >> self.shift
        } else {
            product << -self.shift
        })
    }
}

/// Table 5-27 scaled by 2^22.
const ADJUSTMENTS: [i64; 4] = [0x40_0000, 0x48_0000, 0x50_0000, 0x5c_0000];

/// Reads the vector-coded high frequency subbands (`HFREQ`).
pub fn read_high_frequency(
    r: &mut BitReader,
    set: &[Coding],
    sides: &[Side],
    channels: &mut [Channel],
    subframe: Subframe,
) -> Result<(), Error> {
    for ((c, side), channel) in set.iter().zip(sides).zip(channels) {
        let rows = &mut channel.rows[HISTORY + subframe.start..][..subframe.parts * 8];
        for band in c.vq_start..c.bands {
            let vector = measured::high_frequency(r.u(10)? as usize);
            let scale = side.scales[band][0] as i64;
            for (row, v) in rows.iter_mut().zip(vector) {
                row[band] = clip24((v as i64 * scale + 8) >> 4);
            }
        }
    }
    Ok(())
}

/// Reads the audio data (`AUDIO`) of a subframe, then undoes the prediction
/// and the joint coding.
pub fn read_audio(
    r: &mut BitReader,
    switches: Switches,
    set: &[Coding],
    sides: &[Side],
    channels: &mut [Channel],
    earlier: Earlier,
    subframe: Subframe,
) -> Result<(), Error> {
    let steps = if switches.lossless_steps {
        &tables::STEP_LOSSLESS
    } else {
        &tables::STEP_LOSSY
    };
    let start = HISTORY + subframe.start;
    for part in 0..subframe.parts {
        for ((c, side), channel) in set.iter().zip(sides).zip(channels.iter_mut()) {
            let tmode = &channel.tmode[subframe.index];
            let rows: &mut [[i32; BANDS]; 8] = (&mut channel.rows[start + part * 8..][..8])
                .try_into()
                .expect("eight rows");
            for band in 0..c.vq_start.min(BANDS) {
                let abits = side.abits[band] as usize;
                if abits == 0 {
                    continue;
                }
                let late = tmode[band] > 0 && part >= tmode[band] as usize;
                let mut scale = side.scales[band][late as usize];
                let codes = if abits <= 10 {
                    let select = c.select[abits - 1] as usize;
                    match books().levels[abits - 1].get(select) {
                        Some(book) => {
                            let adjust = ADJUSTMENTS[c.adjust[abits - 1] as usize];
                            scale = ((scale as i64 * adjust) >> 22) as i32;
                            read_huffman(r, book)?
                        }
                        None if abits <= 7 => read_blocks(r, abits)?,
                        None => read_linear(r, abits as u32 - 3)?,
                    }
                } else {
                    read_linear(r, abits as u32 - 3)?
                };
                let gain = Gain::new(steps[abits], scale);
                for (row, code) in rows.iter_mut().zip(codes) {
                    row[band] = gain.apply(code);
                }
            }
        }
        let is_last = part + 1 == subframe.parts && switches.sync_at_end;
        if is_last || switches.sync_every_part {
            check_sync(r)?;
        }
    }

    for ((c, side), channel) in set.iter().zip(sides).zip(channels.iter_mut()) {
        let mut predicted = side.predicted;
        while predicted != 0 {
            let band = predicted.trailing_zeros() as usize;
            predicted &= predicted - 1;
            if band < c.bands {
                let coefficients = measured::adpcm(side.predictor[band] as usize);
                predict(
                    &mut channel.rows,
                    start,
                    subframe.parts * 8,
                    band,
                    coefficients,
                );
            }
        }
    }
    for (index, c) in set.iter().enumerate() {
        if c.joint == 0 {
            continue;
        }
        let source = c.joint - 1;
        for row in start..start + subframe.parts * 8 {
            let (end, from) = match earlier.get(source) {
                Some(&(bands, channel)) => (bands, channel.rows[row]),
                None => {
                    let source = source - earlier.len();
                    (set[source].bands, channels[source].rows[row])
                }
            };
            let to = &mut channels[index].rows[row];
            for band in c.bands..end {
                to[band] = scale_joint(from[band], sides[index].joint_scales[band]);
            }
        }
    }
    Ok(())
}

/// Inverse ADPCM (C.3.3).
pub fn predict<const N: usize>(
    rows: &mut [[i32; N]],
    start: usize,
    count: usize,
    band: usize,
    coefficients: [i32; 4],
) {
    let mut last: [i32; HISTORY] = std::array::from_fn(|n| rows[start - 1 - n][band]);
    for row in &mut rows[start..start + count] {
        let sum: i64 = last
            .iter()
            .zip(coefficients)
            .map(|(&v, c)| v as i64 * c as i64)
            .sum();
        let value = clip24(row[band] as i64 + clip24((sum + (1 << 12)) >> 13) as i64);
        row[band] = value;
        last = [value, last[0], last[1], last[2]];
    }
}

/// `DSYNC`, the check word after the audio data.
pub fn check_sync(r: &mut BitReader) -> Result<(), Error> {
    match r.u(16)? {
        0xffff => Ok(()),
        _ => Err(Error::Malformed("audio data check word")),
    }
}

#[inline]
pub fn read_huffman(r: &mut BitReader, book: &Decoder) -> Result<[i32; 8], Error> {
    let mut codes = [0; 8];
    for code in &mut codes {
        *code = book.read(r)?;
    }
    Ok(codes)
}

/// Eight two's complement codes.
#[inline]
pub fn read_linear(r: &mut BitReader, bits: u32) -> Result<[i32; 8], Error> {
    let mut codes = [0; 8];
    for code in &mut codes {
        *code = ((r.u(bits)? << (32 - bits)) as i32) >> (32 - bits);
    }
    Ok(codes)
}

/// Bits and levels of the block codes by quantiser index, one to seven.
const BLOCKS: [(u32, u32); 7] = [
    (7, 3),
    (10, 5),
    (12, 7),
    (13, 9),
    (15, 13),
    (17, 17),
    (19, 25),
];

/// Two block codes of four samples each (C.3.2).
#[inline]
pub fn read_blocks(r: &mut BitReader, abits: usize) -> Result<[i32; 8], Error> {
    let (bits, levels) = BLOCKS[abits - 1];
    let mut codes = [0; 8];
    for four in codes.chunks_exact_mut(4) {
        let mut block = r.u(bits)?;
        for code in four {
            *code = (block % levels) as i32 - (levels / 2) as i32;
            block /= levels;
        }
        if block != 0 {
            return Err(Error::Malformed("block code"));
        }
    }
    Ok(codes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_bitstream::BitWriter;

    #[test]
    fn block_codes_follow_the_worked_example() {
        // C.3.2: code 64 of the three-level book is (0, -1, 0, +1).
        let mut w = BitWriter::new();
        w.u(64, 7);
        w.u(80, 7);
        w.u(81, 7);
        let data = w.into_bytes();
        let mut r = BitReader::new(&data);
        assert_eq!(read_blocks(&mut r, 1), Ok([0, -1, 0, 1, 1, 1, 1, 1]));
        r.set_bit_pos(7);
        assert!(read_blocks(&mut r, 1).is_err(), "81 needs a fifth digit");
    }

    #[test]
    fn joint_sources_are_counted_from_the_first_core_channel() {
        // One channel that takes its upper subbands from source number four.
        let mut w = BitWriter::new();
        for (value, bits) in [(16, 5), (17, 5), (4, 3), (3, 2), (5, 3), (5, 3), (1, 1)] {
            w.u(value, bits);
        }
        for bits in [2, 2, 2, 2, 3, 3, 3, 3, 3] {
            w.u((1 << bits) - 1, bits);
        }
        let data = w.into_bytes();
        // As XCH after five core channels, and as a core of one channel.
        let set = read_coding(&mut BitReader::new(&data), 1, 5).unwrap();
        assert_eq!((set[0].bands, set[0].joint), (18, 4));
        assert!(read_coding(&mut BitReader::new(&data), 1, 0).is_err());
        // The fourth channel cannot be its own source.
        assert!(read_coding(&mut BitReader::new(&data), 1, 3).is_err());
    }

    #[test]
    fn a_unit_step_and_scale_reproduce_the_code() {
        let gain = Gain::new(1 << 22, 1);
        assert_eq!([-3, 0, 7].map(|v| gain.apply(v)), [-3, 0, 7]);
        // The largest step and scale factor overflow 24 bits and clip.
        let gain = Gain::new(6_710_886, 8_317_638);
        assert_eq!([-1, 1].map(|v| gain.apply(v)), [LOW, HIGH]);
    }

    #[test]
    fn prediction_recovers_a_signal_from_its_residual() {
        // A pure tone obeys x[n] = c x[n-1] - x[n-2].
        let c = (2.0 * 0.3f64.cos() * 8192.0).round() as i32;
        let mut rows = vec![[0i32; BANDS]; 40];
        rows[2][3] = 100_000;
        rows[3][3] = (100_000.0 * 2.0 * 0.3f64.cos()) as i32;
        predict(&mut rows, 4, 36, 3, [c, -8192, 0, 0]);
        let peak = rows.iter().map(|row| row[3].abs()).max().unwrap();
        assert!((300_000..380_000).contains(&peak), "{peak}");
        assert!(rows.iter().all(|row| row[4] == 0));
    }
}
