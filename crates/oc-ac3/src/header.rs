//! The start of a frame: `syncinfo` and `bsi` (clauses 4.3 and E.1.2).

use crate::bits::Bits;
use crate::tables::BIT_RATES;
use crate::{Error, Result};

/// The samples per channel of an audio block.
pub const BLOCK: usize = 256;

/// The bytes at the start of a frame that say how long it is.
pub const PREFIX: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A programme of its own, or what there is of one in 5.1 channels.
    Independent,
    /// More channels for the independent frame before it.
    Dependent,
}

/// How loud the channels are that a mix to stereo adds to left and right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixLevels {
    /// Center and surround, for conventional stereo (Lo/Ro).
    pub stereo: (f32, f32),
    /// The same for stereo that a surround decoder takes (Lt/Rt).
    pub matrix: (f32, f32),
    /// Whether the stream prefers the second one.
    pub prefers_matrix: bool,
    /// The low frequency channel, if it is to be heard at all.
    pub lfe: Option<f32>,
}

impl Default for MixLevels {
    fn default() -> MixLevels {
        MixLevels {
            stereo: (THREE_DB, THREE_DB),
            matrix: (THREE_DB, THREE_DB),
            prefers_matrix: false,
            lfe: None,
        }
    }
}

/// What a programme says of a mix with another one (clause E.2.10), as factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgrammeMix {
    /// `pgmscl` and `pgmscl2`, for this one.
    pub own: [f32; 2],
    /// `extpgmscl`, for all of the other one.
    pub other: f32,
    /// What its channels L, C, R, Ls, Rs, LFE and the two after them get besides.
    pub channels: [f32; 8],
    /// `dmixscl`, in place of these if the other one was mixed for stereo.
    pub downmix: f32,
    /// `panmean` and `panmean2`: where a mono programme comes from, in steps of 1.5
    /// degrees to the right from the center.
    pub pan: [u8; 2],
}

impl Default for ProgrammeMix {
    fn default() -> ProgrammeMix {
        ProgrammeMix {
            own: [1.0; 2],
            other: 1.0,
            channels: [1.0; 8],
            downmix: 1.0,
            pan: [0; 2],
        }
    }
}

/// `pgmscl`: nothing, or -50 to 12 dB.
fn programme_scale(code: u32) -> f32 {
    match code {
        0 => 0.0,
        code => 10f64.powf((f64::from(code) - 51.0) / 20.0) as f32,
    }
}

/// Table E.1.7.
fn channel_scale(code: u32) -> f32 {
    const DECIBELS: [u8; 15] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 19, 22, 25, 28];
    let decibels = DECIBELS.get(code as usize);
    decibels.map_or(0.0, |&db| 10f64.powf(-f64::from(db) / 20.0) as f32)
}

const THREE_DB: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// What a frame says about itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    /// E-AC-3, not AC-3.
    pub enhanced: bool,
    /// The version of the syntax (`bsid`).
    pub version: u8,
    pub kind: Kind,
    pub substream: u8,
    /// In bytes.
    pub size: usize,
    pub sample_rate: u32,
    /// 48, 44.1 or 32 kHz, or what is half or a quarter of it.
    pub(crate) rate: usize,
    /// Has fields for a converter to AC-3: what was AC-3 before has none.
    pub(crate) may_convert: bool,
    /// Audio blocks of 256 samples per channel.
    pub blocks: usize,
    /// `acmod`, which full bandwidth channels there are.
    pub mode: u8,
    pub lfe: bool,
    /// What kind of service this is (`bsmod`).
    pub service: u8,
    /// How many dB below full scale speech is, of both programmes in mode 0.
    pub dialogue_level: [u8; 2],
    /// `compr` and `compr2`.
    pub compression: [Option<u8>; 2],
    /// Where the channels of a dependent frame belong (`chanmap`).
    pub channel_map: Option<u16>,
    pub mix: MixLevels,
    /// For a mix with another programme.
    pub programme: ProgrammeMix,
    /// The channels carry Dolby Atmos objects, which need a decoder of their own.
    pub objects: bool,
}

/// The part of the first bytes that tells frames apart.
struct Start {
    enhanced: bool,
    version: u8,
    size: usize,
    rate: usize,
    sample_rate: u32,
}

const RATES: [u32; 3] = [48000, 44100, 32000];

fn start(data: &[u8]) -> Result<Start> {
    if data.len() < PREFIX {
        return Err(Error::Malformed("the frame ends in its header"));
    }
    if data[..2] != [0x0b, 0x77] {
        return Err(Error::Malformed("no sync word"));
    }
    let version = data[5] >> 3;
    let code = data[4] >> 6;
    if version <= 10 {
        let size_code = usize::from(data[4] & 0x3f);
        let rate = usize::from(code);
        let (Some(&full), Some(&kbits)) = (RATES.get(rate), BIT_RATES.get(size_code / 2)) else {
            return Err(Error::Malformed("reserved sample rate or frame size"));
        };
        // 1536 samples at the bit rate, in words. At 44.1 kHz that is never a
        // whole number, and the last bit says to round up.
        let words = u32::from(kbits) * 96000 / full + u32::from(rate == 1 && size_code & 1 == 1);
        return Ok(Start {
            enhanced: false,
            version,
            size: 2 * words as usize,
            rate,
            sample_rate: full >> version.saturating_sub(8),
        });
    }
    if version > 16 {
        return Err(Error::Unsupported("a version of AC-3 above 16"));
    }
    let size = 2 * (usize::from(data[2] & 7) << 8 | usize::from(data[3])) + 2;
    if size <= PREFIX {
        return Err(Error::Malformed("a frame too small for its header"));
    }
    let (rate, half) = match code {
        // In V1.2.1 of the specification, reserved in later ones.
        3 => (usize::from(data[4] >> 4 & 3), 1),
        _ => (usize::from(code), 0),
    };
    let Some(full) = RATES.get(rate) else {
        return Err(Error::Malformed("reserved sample rate"));
    };
    Ok(Start {
        enhanced: true,
        version,
        size,
        rate,
        sample_rate: full >> half,
    })
}

/// The size in bytes of the frame that starts with these [`PREFIX`] bytes.
pub fn frame_size(data: &[u8]) -> Option<usize> {
    start(data).ok().map(|start| start.size)
}

/// Whether the frame with these [`PREFIX`] bytes starts a new access unit: it is
/// of the first programme, and not more channels of it.
pub fn starts_unit(data: &[u8]) -> bool {
    match start(data) {
        // `strmtyp` and `substreamid`
        Ok(start) => !start.enhanced || matches!(data[2] >> 3, 0b00_000 | 0b10_000),
        Err(_) => false,
    }
}

impl Header {
    /// Reads the header of a frame, of which at most the first 300 bytes matter.
    pub fn parse(data: &[u8]) -> Result<Header> {
        let size = start(data)?.size;
        let mut bits = Bits::new(&data[..size.min(data.len())]);
        let header = Header::read(&mut bits)?;
        if bits.is_past_end() {
            return Err(Error::Malformed("the frame ends in its header"));
        }
        Ok(header)
    }

    /// The full bandwidth channels.
    pub fn full_channels(&self) -> usize {
        [2, 1, 2, 3, 3, 4, 4, 5][usize::from(self.mode)]
    }

    pub fn channels(&self) -> usize {
        self.full_channels() + usize::from(self.lfe)
    }

    /// Samples per channel.
    pub fn samples(&self) -> usize {
        self.blocks * BLOCK
    }

    /// Bits per second.
    pub fn bit_rate(&self) -> u32 {
        (8 * self.size as u64 * u64::from(self.sample_rate) / self.samples() as u64) as u32
    }

    /// The sample rate is half or a quarter of one that has tables of its own.
    pub(crate) fn is_reduced(&self) -> bool {
        self.sample_rate < RATES[self.rate]
    }

    pub(crate) fn has_center(mode: u8) -> bool {
        mode > 2 && mode & 1 != 0
    }

    pub(crate) fn read(bits: &mut Bits) -> Result<Header> {
        let mut prefix = [0; PREFIX];
        let mut peek = bits.clone();
        prefix.fill_with(|| peek.read(8) as u8);
        let start = start(&prefix)?;
        let mut header = Header {
            enhanced: start.enhanced,
            version: start.version,
            kind: Kind::Independent,
            substream: 0,
            size: start.size,
            sample_rate: start.sample_rate,
            rate: start.rate,
            may_convert: false,
            blocks: 6,
            mode: 0,
            lfe: false,
            service: 0,
            dialogue_level: [31; 2],
            compression: [None; 2],
            channel_map: None,
            mix: MixLevels::default(),
            programme: ProgrammeMix::default(),
            objects: false,
        };
        match header.enhanced {
            true => header.read_enhanced(bits)?,
            false => header.read_plain(bits),
        }
        Ok(header)
    }

    fn read_loudness(&mut self, bits: &mut Bits, programme: usize) {
        self.dialogue_level[programme] = match bits.read(5) as u8 {
            0 => 31,
            level => level,
        };
        self.compression[programme] = bits.flag().then(|| bits.read(8) as u8);
    }

    fn read_plain(&mut self, bits: &mut Bits) {
        // syncword, crc1, fscod, frmsizecod, bsid
        bits.skip(16 + 16 + 2 + 6 + 5);
        self.service = bits.read(3) as u8;
        self.mode = bits.read(3) as u8;
        if Header::has_center(self.mode) {
            let level = [THREE_DB, 0.594_603_54, 0.5, 0.594_603_54];
            self.mix.stereo.0 = level[bits.read(2) as usize];
        }
        if self.mode & 4 != 0 {
            self.mix.stereo.1 = [THREE_DB, 0.5, 0.0, 0.5][bits.read(2) as usize];
        }
        if self.mode == 2 {
            bits.skip(2);
        }
        self.lfe = bits.flag();
        for programme in 0..1 + usize::from(self.mode == 0) {
            self.read_loudness(bits, programme);
            if bits.flag() {
                bits.skip(8);
            }
            if bits.flag() {
                bits.skip(7);
            }
        }
        bits.skip(2);
        let first = bits.flag().then(|| bits.read(14));
        let second = bits.flag();
        if second {
            bits.skip(14);
        }
        // Time codes, but not in the alternate syntax (annex D).
        if let (6, Some(levels)) = (self.version, first) {
            self.mix.prefers_matrix = levels >> 12 == 1;
            self.mix.matrix = (level(levels >> 9), surround_level(levels >> 6));
            self.mix.stereo = (level(levels >> 3), surround_level(levels));
        }
        self.read_additional(bits);
    }

    fn read_additional(&mut self, bits: &mut Bits) {
        if bits.flag() {
            let length = bits.read(6) as usize + 1;
            // ETSI TS 103 420: `flag_ec3_extension_type_a`
            self.objects = self.enhanced && length >= 2 && bits.clone().read(8) & 1 != 0;
            bits.skip(8 * length);
        }
    }

    fn read_enhanced(&mut self, bits: &mut Bits) -> Result<()> {
        bits.skip(16);
        let kind = bits.read(2);
        self.kind = match kind {
            0 | 2 => Kind::Independent,
            1 => Kind::Dependent,
            _ => return Err(Error::Malformed("reserved type of substream")),
        };
        self.may_convert = kind == 0;
        self.substream = bits.read(3) as u8;
        bits.skip(11);
        let reduced = bits.read(2) == 3;
        let code = bits.read(2);
        let blocks_code = if reduced { 3 } else { code };
        self.blocks = [1, 2, 3, 6][blocks_code as usize];
        self.mode = bits.read(3) as u8;
        self.lfe = bits.flag();
        bits.skip(5);
        for programme in 0..1 + usize::from(self.mode == 0) {
            self.read_loudness(bits, programme);
        }
        if self.kind == Kind::Dependent && bits.flag() {
            self.channel_map = Some(bits.read(16) as u16);
        }
        if bits.flag() {
            self.read_mixing(bits);
        }
        if bits.flag() {
            self.service = bits.read(3) as u8;
            bits.skip(2);
            if self.mode == 2 {
                bits.skip(4);
            }
            if self.mode >= 6 {
                bits.skip(2);
            }
            for _ in 0..1 + usize::from(self.mode == 0) {
                if bits.flag() {
                    bits.skip(8);
                }
            }
            if !reduced {
                bits.skip(1);
            }
        }
        if kind == 0 && blocks_code != 3 {
            bits.skip(1);
        }
        if kind == 2 && (blocks_code == 3 || bits.flag()) {
            bits.skip(6);
        }
        self.read_additional(bits);
        Ok(())
    }

    /// The mixing metadata.
    fn read_mixing(&mut self, bits: &mut Bits) {
        if self.mode > 2 {
            self.mix.prefers_matrix = bits.read(2) == 1;
        }
        if Header::has_center(self.mode) {
            self.mix.matrix.0 = level(bits.read(3));
            self.mix.stereo.0 = level(bits.read(3));
        }
        if self.mode & 4 != 0 {
            self.mix.matrix.1 = surround_level(bits.read(3));
            self.mix.stereo.1 = surround_level(bits.read(3));
        }
        if self.lfe && bits.flag() {
            // 10 dB minus the code, and 4.5 dB less for each side (clause E.2.9).
            let db = 10.0 - bits.read(5) as f32 - 4.5;
            self.mix.lfe = Some(10f64.powf(f64::from(db) / 20.0) as f32);
        }
        if !self.may_convert {
            return;
        }
        let of_two = 1 + usize::from(self.mode == 0);
        let programme = &mut self.programme;
        for scale in programme.own[..of_two]
            .iter_mut()
            .chain([&mut programme.other])
        {
            if bits.flag() {
                *scale = programme_scale(bits.read(6));
            }
        }
        match bits.read(2) {
            // How to compress the other one before the mix, which decoders need not do.
            1 => bits.skip(5),
            2 => bits.skip(12),
            3 => {
                let length = bits.read(5) as usize + 2;
                let mut data = bits.clone();
                bits.skip(8 * length);
                programme.read_channels(&mut data);
            }
            _ => {}
        }
        if self.mode < 2 {
            for pan in &mut programme.pan[..of_two] {
                if bits.flag() {
                    *pan = bits.read(8) as u8;
                    bits.skip(6);
                }
            }
        }
        if bits.flag() {
            for _ in 0..self.blocks {
                if self.blocks == 1 || bits.flag() {
                    bits.skip(5);
                }
            }
        }
    }
}

impl ProgrammeMix {
    /// `mixdata` with `mixdef` 3, but for what it has of speech.
    fn read_channels(&mut self, bits: &mut Bits) {
        if !bits.flag() {
            return;
        }
        bits.skip(5);
        // In the order of the stream: L, C, R, Ls, Rs, LFE, and the mix.
        for channel in 0..7 {
            if bits.flag() {
                let scale = channel_scale(bits.read(4));
                match channel {
                    6 => self.downmix = scale,
                    _ => self.channels[channel] = scale,
                }
            }
        }
        if bits.flag() {
            for scale in &mut self.channels[6..] {
                if bits.flag() {
                    *scale = channel_scale(bits.read(4));
                }
            }
        }
    }
}

/// Tables D.1.2 and D.1.4: steps of 1.5 dB from +3 dB down, and then nothing.
fn level(code: u32) -> f32 {
    match code & 7 {
        7 => 0.0,
        code => 2f64.powf((2.0 - f64::from(code)) / 4.0) as f32,
    }
}

/// Tables D.1.3 and D.1.5: the same without what would be louder than -1.5 dB.
fn surround_level(code: u32) -> f32 {
    level((code & 7).max(3))
}

/// Whether the frame is what was sent (clause 6.10.1). That of AC-3 also has a
/// check after 5/8, which has to be right as well.
pub fn is_intact(frame: &[u8], enhanced: bool) -> bool {
    let words = frame.len() / 2;
    let early = match enhanced {
        true => 1,
        false => words / 2 + words / 8,
    };
    let (first, rest) = frame.split_at((2 * early).max(2).min(frame.len()));
    let middle = crc(0, first.get(2..).unwrap_or_default());
    middle == 0 && crc(0, rest) == 0
}

/// The remainder of the polynomial x^16 + x^15 + x^2 + 1.
fn crc(start: u16, data: &[u8]) -> u16 {
    /// What a byte does to the remainder when so many others follow.
    static TABLES: [[u16; 256]; 8] = {
        let mut tables = [crc_table(); 8];
        let mut following = 1;
        while following < 8 {
            let mut byte = 0;
            while byte < 256 {
                let before = tables[following - 1][byte];
                tables[following][byte] = before << 8 ^ tables[0][(before >> 8) as usize];
                byte += 1;
            }
            following += 1;
        }
        tables
    };
    let mut crc = start;
    let mut eights = data.chunks_exact(8);
    for eight in &mut eights {
        let mut bytes: [u8; 8] = eight.try_into().unwrap();
        bytes[0] ^= (crc >> 8) as u8;
        bytes[1] ^= crc as u8;
        let parts = bytes.iter().zip(TABLES.iter().rev());
        crc = parts.fold(0, |crc, (&byte, table)| crc ^ table[usize::from(byte)]);
    }
    eights.remainder().iter().fold(crc, |crc, &byte| {
        crc << 8 ^ TABLES[0][usize::from((crc >> 8) as u8 ^ byte)]
    })
}

const fn crc_table() -> [u16; 256] {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut crc = (byte as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = crc << 1 ^ (if crc & 0x8000 != 0 { 0x8005 } else { 0 });
            bit += 1;
        }
        table[byte] = crc;
        byte += 1;
    }
    table
}
