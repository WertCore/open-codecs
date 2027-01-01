//! Core extensions (clause 6): more channels (XCH, XXCH), twice the sampling
//! frequency (X96) and more resolution (XBR).

use oc_bitstream::BitReader;

use crate::core::{CoreFrame, SYNC_X96, SYNC_XCH, SYNC_XXCH};
use crate::crc::crc16;
use crate::huffman::books;
use crate::subband::{
    check_sync, predict, read_audio, read_blocks, read_coding, read_high_frequency, read_huffman,
    read_joint_scale, read_linear, read_side, scale_factor, scale_joint, Channel, Coding, Earlier,
    Gain, ScaleReader, BANDS, HISTORY,
};
use crate::{measured, tables, Error};

const SYNC_XBR: u32 = 0x655e_315e;
/// Subbands with the frequency extension.
pub const WIDE: usize = 64;

/// How to take an extension channel out of the core channels it was mixed
/// into by the encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedded {
    /// Undoes the scale that keeps the mix from overflowing. It applies to
    /// every channel coded before, the LFE channel included.
    pub inverse_scale: f64,
    /// Per extension channel: speaker bit (Table 6-22) and gain of each core
    /// channel that contains it.
    pub gains: Vec<Vec<(u32, f64)>>,
}

/// One set of extension channels in a frame.
#[derive(Clone, Debug)]
pub struct ChannelSet {
    pub coding: Vec<Coding>,
    /// Speaker mask by the bits of Table 6-22.
    pub speakers: u32,
    pub embedded: Option<Embedded>,
}

/// Decodes the subframes of an extension channel set; they mirror those of
/// the core.
fn read_channels(
    r: &mut BitReader,
    core: &CoreFrame,
    coding: &[Coding],
    channels: &mut [Channel],
    earlier: Earlier,
) -> Result<(), Error> {
    let switches = core.switches();
    for channel in channels.iter_mut() {
        channel.start_frame(core.header.blocks, core.header.predictor_history);
    }
    for subframe in core.subframes() {
        let sides = read_side(r, coding, channels, earlier, subframe)?;
        if switches.crc_present {
            r.skip(16)?;
        }
        read_high_frequency(r, coding, &sides, channels, subframe)?;
        read_audio(r, switches, coding, &sides, channels, earlier, subframe)?;
    }
    for channel in channels {
        channel.end_frame();
    }
    Ok(())
}

fn with_bands<'a>(coding: &[Coding], channels: &'a [Channel]) -> Vec<(usize, &'a Channel)> {
    coding.iter().map(|c| c.bands).zip(channels).collect()
}

/// XCH (clause 6.4): a centre surround channel.
pub fn read_xch(
    data: &[u8],
    core: &CoreFrame,
    core_channels: &[Channel],
    channels: &mut Vec<Channel>,
) -> Result<ChannelSet, Error> {
    let mut r = BitReader::new(data);
    if r.u(32)? != SYNC_XCH {
        return Err(Error::Malformed("no XCH sync word"));
    }
    r.skip(14)?;
    let count = r.u(3)? as usize + 1;
    if count != 1 {
        return Err(Error::Unsupported("XCH with more than one channel"));
    }
    let earlier = with_bands(&core.coding, core_channels);
    let coding = read_coding(&mut r, count, earlier.len())?;
    if core.header.crc_present {
        r.skip(16)?;
    }
    channels.resize_with(count, Channel::default);
    read_channels(&mut r, core, &coding, channels, &earlier)?;
    // The centre surround is always mixed into both surrounds at -3 dB.
    let gain = std::f64::consts::FRAC_1_SQRT_2;
    Ok(ChannelSet {
        coding,
        speakers: speaker::CS,
        embedded: Some(Embedded {
            inverse_scale: 1.0,
            gains: vec![vec![(speaker::LS, gain), (speaker::RS, gain)]],
        }),
    })
}

/// Speaker positions as the bits of Table 6-22.
#[allow(dead_code)]
pub mod speaker {
    pub const C: u32 = 0x01;
    pub const L: u32 = 0x02;
    pub const R: u32 = 0x04;
    pub const LS: u32 = 0x08;
    pub const RS: u32 = 0x10;
    pub const LFE1: u32 = 0x20;
    pub const CS: u32 = 0x40;
    pub const LSR: u32 = 0x80;
    pub const RSR: u32 = 0x100;
    pub const LSS: u32 = 0x200;
    pub const RSS: u32 = 0x400;
    pub const LC: u32 = 0x800;
    pub const RC: u32 = 0x1000;
    pub const LH: u32 = 0x2000;
    pub const CH: u32 = 0x4000;
    pub const RH: u32 = 0x8000;
    pub const LFE2: u32 = 0x1_0000;
    pub const LW: u32 = 0x2_0000;
    pub const RW: u32 = 0x4_0000;
    pub const OH: u32 = 0x8_0000;
    pub const LHS: u32 = 0x10_0000;
    pub const RHS: u32 = 0x20_0000;
    pub const CHR: u32 = 0x40_0000;
    pub const LHR: u32 = 0x80_0000;
    pub const RHR: u32 = 0x100_0000;
    /// Below the ears of the listener.
    pub const CL: u32 = 0x200_0000;
    pub const LL: u32 = 0x400_0000;
    pub const RL: u32 = 0x800_0000;
}

/// XXCH (clause 6.5): up to four sets of further channels. Returns the
/// speaker mask of the core channels and the sets; `channels` receives the
/// channels of all sets in order.
pub fn read_xxch(
    data: &[u8],
    core: &CoreFrame,
    core_channels: &[Channel],
    channels: &mut Vec<Channel>,
) -> Result<(u32, Vec<ChannelSet>), Error> {
    let mut r = BitReader::new(data);
    if r.u(32)? != SYNC_XXCH {
        return Err(Error::Malformed("no XXCH sync word"));
    }
    let header_size = r.u(6)? as usize + 1;
    check_header(data, 4, header_size, "XXCH header checksum")?;
    let set_checksums = r.flag()?;
    let mask_bits = r.u(5)? + 1;
    if mask_bits < 7 {
        return Err(Error::Malformed("XXCH speaker mask size"));
    }
    let sizes = (0..r.u(2)? + 1)
        .map(|_| Ok(r.u(14)? as usize + 1))
        .collect::<Result<Vec<_>, Error>>()?;
    let core_speakers = r.u(mask_bits)?;

    let mut sets = Vec::with_capacity(sizes.len());
    let mut start = header_size;
    let mut first = 0;
    for size in sizes {
        let data = data
            .get(start..start + size)
            .ok_or(Error::Malformed("XXCH channel set ends early"))?;
        start += size;
        let mut r = BitReader::new(data);
        let header_size = r.u(7)? as usize + 1;
        if set_checksums {
            check_header(data, 0, header_size, "XXCH channel set checksum")?;
        }
        let count = r.u(3)? as usize + 1;
        let speakers = r.u(mask_bits - 6)? << 6;
        if speakers.count_ones() as usize != count {
            return Err(Error::Malformed("XXCH speaker mask"));
        }
        let mut embedded = None;
        if r.flag()? {
            let is_embedded = r.flag()?;
            let scale_code = r.u(6)? as usize;
            let masks = (0..count)
                .map(|_| Ok(r.u(mask_bits)?))
                .collect::<Result<Vec<_>, Error>>()?;
            let mut gains = vec![Vec::new(); count];
            for (gains, mask) in gains.iter_mut().zip(masks) {
                for bit in (0..mask_bits).filter(|bit| mask >> bit & 1 != 0) {
                    let code = r.u(7)?;
                    let magnitude = coefficient(code & 0x3f)?;
                    let sign = if code & 0x40 != 0 { 1.0 } else { -1.0 };
                    gains.push((1 << bit, sign * magnitude));
                }
            }
            if is_embedded {
                // D.11 has the inverse from entry 40 on, -40 dB.
                let inverse = (scale_code * 4)
                    .checked_sub(44)
                    .and_then(|index| tables::INV_DOWNMIX.get(index))
                    .ok_or(Error::Malformed("XXCH downmix scale"))?;
                embedded = Some(Embedded {
                    inverse_scale: *inverse as f64 / (1 << 16) as f64,
                    gains,
                });
            }
        }
        channels.resize_with(channels.len().max(first + count), Channel::default);
        let (before, own) = channels.split_at_mut(first);
        let mut earlier = with_bands(&core.coding, core_channels);
        let codings = sets.iter().flat_map(|set: &ChannelSet| &set.coding);
        earlier.extend(codings.map(|c| c.bands).zip(before.iter()));
        let coding = read_coding(&mut r, count, earlier.len())?;
        if header_size * 8 < r.bit_pos() {
            return Err(Error::Malformed("XXCH channel set header size"));
        }
        r.set_bit_pos(header_size * 8);
        read_channels(&mut r, core, &coding, &mut own[..count], &earlier)?;
        first += count;
        sets.push(ChannelSet {
            coding,
            speakers,
            embedded,
        });
    }
    channels.truncate(first);
    Ok((core_speakers, sets))
}

/// Linear gain of a 6-bit downmix code: every fourth entry of D.11.
fn coefficient(code: u32) -> Result<f64, Error> {
    if code == 0 {
        return Ok(0.0);
    }
    tables::DOWNMIX
        .get((code as usize - 1) * 4)
        .map(|&v| v as f64 / (1 << 15) as f64)
        .ok_or(Error::Malformed("downmix coefficient"))
}

fn check_header(data: &[u8], from: usize, size: usize, what: &'static str) -> Result<(), Error> {
    match data.get(from..size) {
        Some(header) if crc16(header) == 0 => Ok(()),
        _ => Err(Error::Malformed(what)),
    }
}

/// Subband samples of one channel over 64 bands: the extension residual
/// first, then the sum with the core.
#[derive(Clone, Debug, Default)]
pub struct WideChannel {
    pub rows: Vec<[i32; WIDE]>,
    history: Vec<[i32; WIDE]>,
}

/// Per-channel fields of the X96 channel set header (Table 6-4).
#[derive(Clone, Copy, Default)]
struct WideCoding {
    end: usize,
    /// Joint intensity source within the set.
    source: Option<usize>,
    scale_book: usize,
    abits_book: usize,
    select: [u8; 10],
}

#[derive(Clone, Copy)]
struct WideSide {
    predictor: [Option<u16>; WIDE],
    abits: [u8; WIDE],
    scales: [i32; WIDE],
    joint_scales: [i64; WIDE],
}

/// Noise for subbands without bits. The standard asks for uniformly
/// distributed samples and leaves the generator open.
#[derive(Clone, Debug)]
pub struct Noise(u32);

impl Default for Noise {
    fn default() -> Self {
        Noise(1)
    }
}

impl Noise {
    /// A value between plus and minus half of `scale`.
    fn next(&mut self, scale: i32) -> i32 {
        self.0 = self.0.wrapping_mul(1_103_515_245).wrapping_add(12345);
        ((self.0 as i32 as i64 * scale as i64) >> 32) as i32
    }
}

/// X96 (clause 6.2). `groups` holds the sizes of the channel groups coded so
/// far, core first; each X96 channel set extends one of them.
pub struct X96<'a> {
    pub core: &'a CoreFrame,
    pub groups: &'a [usize],
    pub noise: &'a mut Noise,
}

impl X96<'_> {
    /// The form inside the core substream: a single set.
    pub fn read_core_form(&mut self, data: &[u8], out: &mut Vec<WideChannel>) -> Result<(), Error> {
        let mut r = BitReader::new(data);
        if r.u(32)? != SYNC_X96 {
            return Err(Error::Malformed("no X96 sync word"));
        }
        r.skip(12)?;
        let revision = check_revision(r.u(4)?)?;
        out.resize_with(self.groups[0], WideChannel::default);
        self.read_set(&mut r, None, revision, out)
    }

    /// The form inside an extension substream.
    pub fn read_substream_form(
        &mut self,
        data: &[u8],
        out: &mut Vec<WideChannel>,
    ) -> Result<(), Error> {
        let mut r = BitReader::new(data);
        if r.u(32)? != SYNC_X96 {
            return Err(Error::Malformed("no X96 sync word"));
        }
        let header_size = r.u(6)? as usize + 1;
        check_header(data, 4, header_size, "X96 header checksum")?;
        let revision = check_revision(r.u(4)?)?;
        let checksums = r.flag()?;
        let count = r.u(2)? as usize + 1;
        let mut sizes = Vec::with_capacity(count);
        for _ in 0..count {
            sizes.push(r.u(12)? as usize + 1);
        }
        let mut start = header_size;
        let mut first = 0;
        for (index, size) in sizes.into_iter().enumerate() {
            let channels = r.u(3)? as usize + 1;
            if self.groups.get(index) != Some(&channels) {
                return Err(Error::Malformed("X96 channel count"));
            }
            let data = data
                .get(start..start + size)
                .ok_or(Error::Malformed("X96 channel set ends early"))?;
            start += size;
            out.resize_with(out.len().max(first + channels), WideChannel::default);
            let set = &mut out[first..first + channels];
            self.read_set(&mut BitReader::new(data), Some(checksums), revision, set)?;
            first += channels;
        }
        out.truncate(first);
        Ok(())
    }

    /// One channel set. `checksum` is `None` in the core substream, where the
    /// set header has no size of its own.
    fn read_set(
        &mut self,
        r: &mut BitReader,
        checksum: Option<bool>,
        revision: u32,
        out: &mut [WideChannel],
    ) -> Result<(), Error> {
        let header_size = match checksum {
            Some(checksum) => {
                let size = r.u(7)? as usize + 1;
                if checksum {
                    check_header(r.data(), 0, size, "X96 channel set checksum")?;
                }
                Some(size)
            }
            None => None,
        };
        let high_resolution = r.flag()?;
        let first_band = if revision < 8 {
            let band = r.u(5)? as usize;
            if band > 27 {
                return Err(Error::Malformed("X96 first subband"));
            }
            band
        } else {
            32
        };
        let mut set = vec![WideCoding::default(); out.len()];
        for c in &mut set {
            c.end = r.u(6)? as usize + 1;
        }
        for (index, c) in set.iter_mut().enumerate() {
            c.source = wide_source(r.u(3)? as usize, index)?;
        }
        for c in &mut set {
            c.scale_book = r.u(3)? as usize;
        }
        for c in &mut set {
            c.abits_book = r.u(3)? as usize;
        }
        // Quantisers of 3 to 17 levels, and to 129 with high resolution.
        let quantisers = if high_resolution { 10 } else { 6 };
        for n in 0..quantisers {
            for c in &mut set {
                c.select[n] = r.u([1, 2, 2, 2, 2, 3, 3, 3, 3, 3][n])? as u8;
            }
        }
        if set.iter().any(|c| c.end < first_band || c.scale_book > 5) {
            return Err(Error::Malformed("X96 channel set header"));
        }
        let crc_present = self.core.header.crc_present;
        match header_size {
            Some(size) if size * 8 < r.bit_pos() => {
                return Err(Error::Malformed("X96 channel set header size"))
            }
            Some(size) => r.set_bit_pos(size * 8),
            None if crc_present => r.skip(16)?,
            None => {}
        }

        for channel in out.iter_mut() {
            channel.rows.clear();
            let rows = HISTORY + self.core.header.blocks;
            channel.rows.resize(rows, [0; WIDE]);
            if self.core.header.predictor_history && !channel.history.is_empty() {
                channel.rows[..HISTORY].copy_from_slice(&channel.history);
            }
        }
        let core = self.core;
        for subframe in core.subframes() {
            let sides = read_wide_side(r, &set, first_band, high_resolution)?;
            if crc_present {
                r.skip(16)?;
            }
            let start = HISTORY + subframe.start;
            self.read_wide_audio(r, &set, &sides, first_band, start, subframe.parts, out)?;
        }
        for channel in out.iter_mut() {
            channel.history = channel.rows[channel.rows.len() - HISTORY..].to_vec();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_wide_audio(
        &mut self,
        r: &mut BitReader,
        set: &[WideCoding],
        sides: &[WideSide],
        first_band: usize,
        start: usize,
        parts: usize,
        out: &mut [WideChannel],
    ) -> Result<(), Error> {
        let switches = self.core.switches();
        let steps = if switches.lossless_steps {
            &tables::STEP_LOSSLESS
        } else {
            &tables::STEP_LOSSY
        };
        let count = parts * 8;
        for ((c, side), channel) in set.iter().zip(sides).zip(out.iter_mut()) {
            let rows = &mut channel.rows[start..start + count];
            for band in first_band..c.end {
                let scale = side.scales[band];
                match side.abits[band] {
                    0 => {
                        for row in rows.iter_mut() {
                            row[band] = self.noise.next(scale);
                        }
                    }
                    1 => {
                        for rows in rows.chunks_mut(16) {
                            let vector = measured::high_frequency(r.u(10)? as usize);
                            for (row, v) in rows.iter_mut().zip(vector) {
                                row[band] = ((v as i64 * scale as i64 + 8) >> 4) as i32;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for part in 0..parts {
            for ((c, side), channel) in set.iter().zip(sides).zip(out.iter_mut()) {
                let rows = &mut channel.rows[start + part * 8..][..8];
                for band in first_band..c.end {
                    let quantiser = match side.abits[band] {
                        0 | 1 => continue,
                        abits => abits as usize - 1,
                    };
                    let book = books().levels.get(quantiser - 1).and_then(|books| {
                        let select = c.select[quantiser - 1] as usize;
                        books.get(select)
                    });
                    let codes = match book {
                        Some(book) => read_huffman(r, book)?,
                        None if quantiser <= 7 => read_blocks(r, quantiser)?,
                        None => read_linear(r, quantiser as u32 - 3)?,
                    };
                    let gain = Gain::new(steps[quantiser], side.scales[band]);
                    for (row, code) in rows.iter_mut().zip(codes) {
                        row[band] = gain.apply(code);
                    }
                }
            }
            if part + 1 == parts || switches.sync_every_part {
                check_sync(r)?;
            }
        }
        for ((c, side), channel) in set.iter().zip(sides).zip(out.iter_mut()) {
            for band in first_band..c.end {
                if let Some(index) = side.predictor[band] {
                    let coefficients = measured::adpcm(index as usize);
                    predict(&mut channel.rows, start, count, band, coefficients);
                }
            }
        }
        for (index, c) in set.iter().enumerate() {
            let Some(from) = c.source else { continue };
            for band in c.end..set[from].end {
                let scale = sides[index].joint_scales[band];
                for row in start..start + count {
                    let source = out[from].rows[row][band];
                    out[index].rows[row][band] = scale_joint(source, scale);
                }
            }
        }
        Ok(())
    }
}

/// The joint intensity source of channel `index` in an X96 channel set.
///
/// Sources are numbered within the set here. Clause 6.2.4.4 refers to Table
/// 5-22, where the source comes before the channel itself; the public 96 kHz
/// stream with XXCH has the second channel of a pair name its own number and
/// means the first.
fn wide_source(joint: usize, index: usize) -> Result<Option<usize>, Error> {
    match (joint, index) {
        (0, _) => Ok(None),
        (_, 0) => Err(Error::Malformed("joint intensity source channel")),
        (joint, index) => Ok(Some((joint - 1).min(index - 1))),
    }
}

fn check_revision(revision: u32) -> Result<u32, Error> {
    match revision {
        1..=8 => Ok(revision),
        0 => Err(Error::Malformed("X96 revision")),
        _ => Err(Error::Unsupported("X96 revision above 8")),
    }
}

fn read_wide_side(
    r: &mut BitReader,
    set: &[WideCoding],
    first_band: usize,
    high_resolution: bool,
) -> Result<Vec<WideSide>, Error> {
    let empty = WideSide {
        predictor: [None; WIDE],
        abits: [0; WIDE],
        scales: [0; WIDE],
        joint_scales: [0; WIDE],
    };
    let mut sides = vec![empty; set.len()];
    for (side, c) in sides.iter_mut().zip(set) {
        for band in first_band..c.end {
            side.predictor[band] = r.flag()?.then_some(0);
        }
    }
    for side in &mut sides {
        for index in side.predictor.iter_mut().flatten() {
            *index = r.u(12)? as u16;
        }
    }
    // Quantiser indices are differences of 17 or 33 level codes.
    let (books_of_abits, linear_bits) = if high_resolution {
        (&books().levels[7], 4)
    } else {
        (&books().levels[5], 3)
    };
    for (side, c) in sides.iter_mut().zip(set) {
        let mut abits = 0;
        for band in first_band..c.end {
            match books_of_abits.get(c.abits_book) {
                Some(book) => abits += book.read(r)?,
                None => abits = r.u(linear_bits)? as i32,
            }
            if abits < 0 || abits >= 1 << linear_bits {
                return Err(Error::Malformed("X96 bit allocation index"));
            }
            side.abits[band] = abits as u8;
        }
    }
    for (side, c) in sides.iter_mut().zip(set) {
        let mut scales = ScaleReader::new(c.scale_book);
        for band in first_band..c.end {
            side.scales[band] = scales.read(r)?;
        }
    }
    let mut joint_books = [0; 8];
    for (book, c) in joint_books.iter_mut().zip(set) {
        if c.source.is_some() {
            *book = r.u(3)? as usize;
            if *book == 7 {
                return Err(Error::Malformed("reserved code book"));
            }
        }
    }
    for (index, c) in set.iter().enumerate() {
        if let Some(from) = c.source {
            for band in c.end..set[from].end {
                sides[index].joint_scales[band] = read_joint_scale(r, joint_books[index])?;
            }
        }
    }
    Ok(sides)
}

/// One channel as XBR sees it.
pub struct XbrChannel<'a> {
    pub channel: &'a mut Channel,
    pub wide: Option<&'a mut WideChannel>,
    pub coding: &'a Coding,
}

/// XBR (clause 6.3): residuals on top of the coded subbands. `groups` are the
/// sizes of the channel groups, core first.
///
/// Table 6-16 limits the residual to 24 bits but not its sum with the coded
/// sample: a full scale signal takes single subbands beyond that.
pub fn read_xbr(
    data: &[u8],
    core: &CoreFrame,
    groups: &[usize],
    channels: &mut [XbrChannel],
) -> Result<(), Error> {
    let mut r = BitReader::new(data);
    if r.u(32)? != SYNC_XBR {
        return Err(Error::Malformed("no XBR sync word"));
    }
    let header_size = r.u(6)? as usize + 1;
    check_header(data, 4, header_size, "XBR header checksum")?;
    let count = r.u(2)? as usize + 1;
    let mut sizes = Vec::with_capacity(count);
    for _ in 0..count {
        sizes.push(r.u(14)? as usize + 1);
    }
    let uses_transitions = r.flag()?;
    let mut sets = Vec::with_capacity(count);
    for _ in 0..count {
        let channels = r.u(3)? + 1;
        let bits = r.u(2)? + 5;
        let bands = (0..channels)
            .map(|_| Ok(r.u(bits)? as usize + 1))
            .collect::<Result<Vec<_>, Error>>()?;
        sets.push(bands);
    }
    let mut start = header_size;
    let mut first = 0;
    for (index, (bands, size)) in sets.iter().zip(sizes).enumerate() {
        if groups.get(index) != Some(&bands.len()) {
            return Err(Error::Malformed("XBR channel count"));
        }
        let data = data
            .get(start..start + size)
            .ok_or(Error::Malformed("XBR channel set ends early"))?;
        start += size;
        let set = &mut channels[first..first + bands.len()];
        first += bands.len();
        let limit = if set[0].wide.is_some() { WIDE } else { BANDS };
        if bands.iter().any(|&bands| bands > limit) {
            return Err(Error::Malformed("XBR active subband count"));
        }
        read_xbr_set(
            &mut BitReader::new(data),
            core,
            bands,
            uses_transitions,
            set,
        )?;
    }
    Ok(())
}

fn read_xbr_set(
    r: &mut BitReader,
    core: &CoreFrame,
    bands: &[usize],
    uses_transitions: bool,
    channels: &mut [XbrChannel],
) -> Result<(), Error> {
    let sync_every_part = core.switches().sync_every_part;
    for subframe in core.subframes() {
        let count = bands.len();
        let mut abits = vec![[0u8; WIDE]; count];
        let mut scales = vec![[[0i32; 2]; WIDE]; count];
        let mut widths = [0u32; 8];
        for width in &mut widths[..count] {
            *width = r.u(2)? + 2;
        }
        for ch in 0..count {
            for abits in &mut abits[ch][..bands[ch]] {
                *abits = r.u(widths[ch])? as u8;
                if *abits > 26 {
                    return Err(Error::Malformed("XBR bit allocation index"));
                }
            }
        }
        for width in &mut widths[..count] {
            *width = r.u(3)?;
            if *width == 0 {
                return Err(Error::Malformed("XBR scale factor size"));
            }
        }
        let late = |channel: &XbrChannel, band: usize| -> usize {
            if uses_transitions && band < BANDS {
                channel.channel.tmode[subframe.index][band] as usize
            } else {
                0
            }
        };
        for ch in 0..count {
            let seven_bit = channels[ch].coding.seven_bit_scales();
            for band in 0..bands[ch] {
                if abits[ch][band] > 0 {
                    let mut read = || scale_factor(r.u(widths[ch])? as usize, seven_bit);
                    scales[ch][band][0] = read()?;
                    if late(&channels[ch], band) > 0 {
                        scales[ch][band][1] = read()?;
                    }
                }
            }
        }
        for part in 0..subframe.parts {
            for ch in 0..count {
                let start = HISTORY + subframe.start + part * 8;
                for band in 0..bands[ch] {
                    let quantiser = abits[ch][band] as usize;
                    if quantiser == 0 {
                        continue;
                    }
                    let codes = if quantiser <= 7 {
                        read_blocks(r, quantiser)?
                    } else {
                        read_linear(r, quantiser as u32 - 3)?
                    };
                    let transition = late(&channels[ch], band);
                    let after = transition > 0 && part >= transition;
                    let scale = scales[ch][band][after as usize];
                    let gain = Gain::new(tables::STEP_LOSSLESS[quantiser], scale);
                    let channel = &mut channels[ch];
                    match &mut channel.wide {
                        Some(wide) => {
                            for (row, code) in wide.rows[start..].iter_mut().zip(codes) {
                                row[band] += gain.apply(code);
                            }
                        }
                        None => {
                            for (row, code) in channel.channel.rows[start..].iter_mut().zip(codes) {
                                row[band] += gain.apply(code);
                            }
                        }
                    }
                }
            }
            if part + 1 == subframe.parts || sync_every_part {
                check_sync(r)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::CoreHeader;
    use oc_bitstream::BitWriter;

    /// A core frame of one channel with one part of eight blocks.
    fn small_core() -> CoreFrame {
        let mut w = BitWriter::new();
        let fields = [
            (0x7ffe_8001, 32),
            (0b1_11111_0, 7),
            (7, 7),
            (95, 14),
            (0, 6),
            (13, 4),
            (15, 5),
            (1, 13),
            (1, 1),
            (7, 4),
            (0, 2),
            (6, 3),
            (0, 6),
        ];
        fields.iter().for_each(|&(value, bits)| w.u(value, bits));
        let data = w.into_bytes();
        CoreFrame {
            header: CoreHeader::read(&mut BitReader::new(&data)).unwrap(),
            coding: vec![Coding::default()],
            parts: vec![1],
            range_codes: Vec::new(),
            dialogue_gain: 0,
            is_partial: false,
            downmix: None,
            xch: None,
            xxch: None,
            x96: None,
        }
    }

    #[test]
    fn xbr_takes_a_full_scale_subband_beyond_24_bits() {
        let mut w = BitWriter::new();
        // Quantiser 1 (three levels, step 1.0) for one band, scale factor 60.
        for (value, bits) in [(3, 2), (1, 5), (6, 3), (60, 6)] {
            w.u(value, bits);
        }
        // Eight samples of level +1, then DSYNC.
        for (value, bits) in [(80, 7), (80, 7), (0xffff, 16)] {
            w.u(value, bits);
        }
        let data = w.into_bytes();
        let core = small_core();
        let mut channel = Channel::default();
        channel.start_frame(core.header.blocks, false);
        channel.rows.iter_mut().for_each(|row| row[0] = 8_000_000);
        let mut list = [XbrChannel {
            channel: &mut channel,
            wide: None,
            coding: &core.coding[0],
        }];
        read_xbr_set(&mut BitReader::new(&data), &core, &[1], false, &mut list).unwrap();
        assert_eq!(channel.rows[HISTORY][0], 8_000_000 + 5_011_872);
        assert_eq!(channel.rows[HISTORY][1], 0);
    }

    #[test]
    fn x96_sources_come_before_their_channel() {
        // C, L, R, Ls, Rs with R joined to L and Rs to Ls.
        assert_eq!(wide_source(0, 2), Ok(None));
        assert_eq!(wide_source(2, 2), Ok(Some(1)));
        assert_eq!(wide_source(4, 4), Ok(Some(3)));
        // A second set of two channels, the second naming itself.
        assert_eq!(wide_source(2, 1), Ok(Some(0)));
        assert!(wide_source(1, 0).is_err());
    }
}
