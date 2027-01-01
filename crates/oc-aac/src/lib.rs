//! `oc-aac`: a dependency-free AAC-LC decoder.
//!
//! The crate implements the MPEG-4 Audio "raw data block" syntax used by
//! ADTS streams and by the `mp4a`/`esds` configuration record.  It covers the
//! AAC-LC tools that real encoders emit:
//!
//! * long (1024) and eight-short (128) window sequences, sine and KBD windows;
//! * all eleven spectral codebooks, including escape coding;
//! * scalefactor, pulse, TNS, mid/side and intensity stereo tools;
//! * perceptual noise substitution (PNS).
//!
//! SBR, parametric stereo, coupling channels, 960/768/512 frame lengths and
//! the Main/LTP/SSR object types are rejected with a specific error rather than
//! being decoded incorrectly.

mod bitreader;
mod huffman;
mod imdct;
#[doc(hidden)]
pub mod tables;

use std::fmt;

use bitreader::BitReader;
use huffman::Huffman;

/// The AAC sample rates, indexed by `sampling_frequency_index`.
pub const SAMPLE_RATES: [u32; 13] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
];

const ZERO_BT: u8 = 0;
const NOISE_BT: u8 = 13;
const INTENSITY_BT2: u8 = 14;
const INTENSITY_BT: u8 = 15;

const NOISE_OFFSET: i32 = 90;
const NOISE_PRE: i32 = 256;
const NOISE_PRE_BITS: u32 = 9;
const SCALE_DIFF_ZERO: i32 = 60;

const ONLY_LONG_SEQUENCE: u8 = 0;
const LONG_START_SEQUENCE: u8 = 1;
const EIGHT_SHORT_SEQUENCE: u8 = 2;
const LONG_STOP_SEQUENCE: u8 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    UnexpectedEnd,
    InvalidHuffman,
    InvalidData(&'static str),
    Unsupported(&'static str),
    NotAdts,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedEnd => write!(f, "unexpected end of bitstream"),
            Error::InvalidHuffman => write!(f, "invalid Huffman code"),
            Error::InvalidData(s) => write!(f, "invalid AAC data: {s}"),
            Error::Unsupported(s) => write!(f, "unsupported AAC feature: {s}"),
            Error::NotAdts => write!(f, "not an ADTS stream"),
        }
    }
}

impl std::error::Error for Error {}

/// Decoder configuration, normally taken from an ADTS header or an
/// `AudioSpecificConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// MPEG-4 audio object type; only `2` (AAC-LC) is accepted.
    pub object_type: u8,
    pub sample_rate_index: u8,
    pub sample_rate: u32,
    pub channel_config: u8,
    pub channels: usize,
}

impl Config {
    pub fn new(object_type: u8, sample_rate_index: u8, channel_config: u8) -> Result<Self, Error> {
        if object_type != 2 {
            return Err(Error::Unsupported("only AAC-LC (object type 2) is supported"));
        }
        let sample_rate = *SAMPLE_RATES
            .get(sample_rate_index as usize)
            .ok_or(Error::InvalidData("invalid sample rate index"))?;
        let channels = match channel_config {
            1 => 1,
            2 => 2,
            3 => 3,
            4 => 4,
            5 => 5,
            6 => 6,
            7 => 8,
            _ => return Err(Error::Unsupported("channel configuration without a PCE")),
        };
        Ok(Config {
            object_type,
            sample_rate_index,
            sample_rate,
            channel_config,
            channels,
        })
    }

    /// Map each output channel to its position in the raw data block.
    ///
    /// The AAC bitstream orders channels by syntactic element (front centre
    /// first, then the front pair, then surrounds, then the LFE), while
    /// conventional interleaved PCM follows the WAVE channel-mask order
    /// `FL, FR, FC, LFE, BL, BR, ...`.  The returned slice is indexed by output
    /// channel and yields the bitstream channel to read.
    pub fn output_order(&self) -> &'static [usize] {
        match self.channel_config {
            1 => &[0],
            2 => &[0, 1],
            3 => &[1, 2, 0],
            4 => &[1, 2, 0, 3],
            5 => &[1, 2, 0, 3, 4],
            6 => &[1, 2, 0, 5, 3, 4],
            7 => &[1, 2, 0, 7, 5, 6, 3, 4],
            _ => &[],
        }
    }
}

/// A parsed ADTS frame header.
#[derive(Clone, Copy, Debug)]
pub struct AdtsHeader {
    pub config: Config,
    /// Total frame length in bytes, including this header.
    pub frame_length: usize,
    /// Header size in bytes (7 or 9).
    pub header_len: usize,
}

/// Parse an ADTS header at the start of `data`.
pub fn parse_adts(data: &[u8]) -> Result<AdtsHeader, Error> {
    if data.len() < 7 {
        return Err(Error::UnexpectedEnd);
    }
    if data[0] != 0xff || (data[1] & 0xf0) != 0xf0 {
        return Err(Error::NotAdts);
    }
    if (data[1] >> 1) & 0x03 != 0 {
        return Err(Error::InvalidData("ADTS layer must be 0"));
    }
    let protection_absent = data[1] & 1;
    let profile = (data[2] >> 6) & 0x03;
    let sample_rate_index = (data[2] >> 2) & 0x0f;
    let channel_config = ((data[2] & 1) << 2) | ((data[3] >> 6) & 0x03);
    let frame_length =
        (((data[3] & 0x03) as usize) << 11) | ((data[4] as usize) << 3) | ((data[5] >> 5) as usize);
    let raw_blocks = data[6] & 0x03;
    let header_len = if protection_absent != 0 { 7 } else { 9 };
    if raw_blocks != 0 {
        return Err(Error::Unsupported("multiple raw data blocks per ADTS frame"));
    }
    if frame_length < header_len {
        return Err(Error::InvalidData("ADTS frame length is smaller than its header"));
    }
    let config = Config::new(profile + 1, sample_rate_index, channel_config)?;
    Ok(AdtsHeader {
        config,
        frame_length,
        header_len,
    })
}

/// Parse an `AudioSpecificConfig` (ISO/IEC 14496-3).
pub fn parse_audio_specific_config(data: &[u8]) -> Result<Config, Error> {
    parse_config(data, false)
}

/// Like [`parse_audio_specific_config`], but for HE-AAC it describes the
/// AAC-LC stream inside. That has all but the highest tones, half of the
/// sample rate, and with parametric stereo only one channel.
pub fn parse_core_config(data: &[u8]) -> Result<Config, Error> {
    parse_config(data, true)
}

fn parse_config(data: &[u8], core: bool) -> Result<Config, Error> {
    let mut br = BitReader::new(data);
    let mut object_type = br.read(5)? as u8;
    if object_type == 31 {
        object_type = 32 + br.read(6)? as u8;
    }
    let sample_rate_index = br.read(4)? as u8;
    let _sample_rate = if sample_rate_index == 15 {
        br.read(24)?
    } else {
        *SAMPLE_RATES
            .get(sample_rate_index as usize)
            .ok_or(Error::InvalidData("invalid sample rate index"))?
    };
    let extended = object_type == 5 || object_type == 29;
    if extended && !core {
        return Err(Error::Unsupported("SBR/parametric stereo is not supported"));
    }
    let channel_config = br.read(4)? as u8;
    if extended {
        if br.read(4)? == 15 {
            br.read(24)?;
        }
        object_type = br.read(5)? as u8;
    }
    let config = Config::new(object_type, sample_rate_index, channel_config)?;
    // GASpecificConfig for the LC family.
    let frame_length_flag = br.read_bool()?;
    if frame_length_flag {
        return Err(Error::Unsupported("960-frame AAC is not supported"));
    }
    let depends_on_core = br.read_bool()?;
    if depends_on_core {
        br.read(14)?;
    }
    let extension_flag = br.read_bool()?;
    if extension_flag {
        return Err(Error::Unsupported("AAC extension flags are not supported"));
    }
    Ok(config)
}

/// Iterate over the ADTS frames in a buffer.
pub struct AdtsReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> AdtsReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        AdtsReader { data, pos: 0 }
    }

    /// Return the next frame's payload and its header.
    pub fn next_frame(&mut self) -> Option<Result<(&'a [u8], AdtsHeader), Error>> {
        while self.pos < self.data.len() && self.data[self.pos] != 0xff {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return None;
        }
        let header = match parse_adts(&self.data[self.pos..]) {
            Ok(h) => h,
            Err(e) => return Some(Err(e)),
        };
        let start = self.pos + header.header_len;
        let end = self.pos + header.frame_length;
        if end > self.data.len() {
            self.pos = self.data.len();
            return Some(Err(Error::UnexpectedEnd));
        }
        self.pos = end;
        Some(Ok((&self.data[start..end], header)))
    }
}

#[derive(Clone, Copy, Debug)]
struct Ics {
    window_sequence: u8,
    window_shape: bool,
    max_sfb: usize,
    num_windows: usize,
    num_window_groups: usize,
    group_len: [usize; 8],
    swb_offset: &'static [u16],
    num_swb: usize,
    tns_max_bands: usize,
    predictor_present: bool,
}

impl Ics {
    fn empty() -> Self {
        Ics {
            window_sequence: ONLY_LONG_SEQUENCE,
            window_shape: false,
            max_sfb: 0,
            num_windows: 1,
            num_window_groups: 1,
            group_len: [0; 8],
            swb_offset: &tables::SWB_OFFSET_1024_48,
            num_swb: 0,
            tns_max_bands: 0,
            predictor_present: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Tns {
    present: bool,
    n_filt: [usize; 8],
    length: [[usize; 4]; 8],
    order: [[usize; 4]; 8],
    direction: [[bool; 4]; 8],
    coef: [[[f32; 12]; 4]; 8],
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    num: usize,
    pos: [usize; 4],
    amp: [i32; 4],
}

const MAX_SFB_TOTAL: usize = 128;

/// Fallback channel order used when a layout has no fixed permutation.
const IDENTITY: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

struct Channel {
    ics: Ics,
    /// Window shape of the previous frame, used for the left half of the
    /// current window.
    prev_shape: bool,
    band_type: [u8; MAX_SFB_TOTAL],
    sfo: [i32; MAX_SFB_TOTAL],
    sf: [f32; MAX_SFB_TOTAL],
    coeffs: [f32; 1024],
    overlap: [f32; 1024],
    output: [f32; 1024],
    ms_mask: [bool; MAX_SFB_TOTAL],
    tns: Tns,
    pulse: Option<Pulse>,
}

impl Channel {
    fn new() -> Self {
        Channel {
            ics: Ics::empty(),
            prev_shape: false,
            band_type: [0; MAX_SFB_TOTAL],
            sfo: [0; MAX_SFB_TOTAL],
            sf: [0.0; MAX_SFB_TOTAL],
            coeffs: [0.0; 1024],
            overlap: [0.0; 1024],
            output: [0.0; 1024],
            ms_mask: [false; MAX_SFB_TOTAL],
            tns: Tns::default(),
            pulse: None,
        }
    }
}

struct Tables {
    spectral: [Huffman; 11],
    scalefactor: Huffman,
}

fn tables() -> &'static Tables {
    use std::sync::OnceLock;
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let spectral = std::array::from_fn(|i| {
            let codes: Vec<u32> = tables::SPECTRAL_CODES[i]
                .iter()
                .map(|&c| c as u32)
                .collect();
            Huffman::new(&codes, tables::SPECTRAL_BITS[i])
        });
        let scalefactor = Huffman::new(&tables::SCALEFACTOR_CODES, &tables::SCALEFACTOR_BITS);
        Tables {
            spectral,
            scalefactor,
        }
    })
}

/// A streaming AAC-LC decoder.
pub struct Decoder {
    config: Config,
    channels: Vec<Channel>,
    random_state: i32,
    core_only: bool,
}

impl Decoder {
    pub fn new(config: Config) -> Result<Self, Error> {
        if config.object_type != 2 {
            return Err(Error::Unsupported("only AAC-LC is supported"));
        }
        Ok(Decoder {
            config,
            channels: (0..config.channels).map(|_| Channel::new()).collect(),
            random_state: 0x1f2e_3d4c,
            core_only: false,
        })
    }

    /// A decoder that takes HE-AAC as well, but gives only the AAC-LC stream
    /// inside; see [`parse_core_config`].
    pub fn new_core(config: Config) -> Result<Self, Error> {
        Ok(Decoder { core_only: true, ..Decoder::new(config)? })
    }

    pub fn config(&self) -> Config {
        self.config
    }

    /// `window_sequence` and `window_shape` of a channel in the last frame. Channels
    /// are in the order of the stream.
    pub fn window(&self, channel: usize) -> (u8, bool) {
        let ics = &self.channels[channel].ics;
        (ics.window_sequence, ics.window_shape)
    }

    /// Decode one raw data block (the ADTS payload, without the header).
    ///
    /// The interleaved `f32` samples are appended to `out`.
    pub fn decode_frame(&mut self, payload: &[u8], out: &mut Vec<f32>) -> Result<(), Error> {
        let cfg = self.config;
        let tables = tables();
        let mut br = BitReader::new(payload);
        let mut rng = self.random_state;
        let mut ch_index = 0usize;
        let mut seen_end = false;

        while br.bits_left() >= 3 {
            let id = br.read(3)?;
            if id == 7 {
                seen_end = true;
                break;
            }
            let _tag = br.read(4)?;
            match id {
                0 | 3 => {
                    if ch_index >= self.channels.len() {
                        return Err(Error::InvalidData("too many channel elements"));
                    }
                    let ch = &mut self.channels[ch_index];
                    decode_sce(&cfg, tables, &mut rng, &mut br, ch)?;
                    ch_index += 1;
                }
                1 => {
                    if ch_index + 1 >= self.channels.len() {
                        return Err(Error::InvalidData("too many channel elements"));
                    }
                    let (head, tail) = self.channels.split_at_mut(ch_index + 1);
                    let ch0 = &mut head[ch_index];
                    let ch1 = &mut tail[0];
                    decode_cpe(&cfg, tables, &mut rng, &mut br, ch0, ch1)?;
                    ch_index += 2;
                }
                2 => return Err(Error::Unsupported("coupling channel element")),
                4 => skip_data_stream_element(&mut br)?,
                5 => skip_program_config_element(&mut br)?,
                6 => skip_fill_element(&mut br, _tag as usize, self.core_only)?,
                _ => return Err(Error::InvalidData("unknown element id")),
            }
        }
        self.random_state = rng;
        if !seen_end && br.bits_left() != 0 {
            // Not fatal: some encoders omit ID_END and simply stop.
        }
        if ch_index != cfg.channels {
            return Err(Error::InvalidData("decoded channel count does not match configuration"));
        }

        out.reserve(cfg.channels * 1024);
        let order = cfg.output_order();
        let order: &[usize] = if order.len() == cfg.channels {
            order
        } else {
            // Defensive fallback for layouts without a fixed order.
            &IDENTITY[..cfg.channels.min(IDENTITY.len())]
        };
        for n in 0..1024 {
            for &src in order {
                out.push(self.channels[src].output[n]);
            }
        }
        Ok(())
    }
}

fn decode_sce(
    cfg: &Config,
    tables: &Tables,
    rng: &mut i32,
    br: &mut BitReader,
    ch: &mut Channel,
) -> Result<(), Error> {
    ch.coeffs = [0.0; 1024];
    ch.ms_mask = [false; MAX_SFB_TOTAL];
    decode_ics_payload(cfg, tables, rng, br, ch, false)?;
    if ch.tns.present {
        apply_tns(ch);
    }
    synthesize(ch);
    Ok(())
}

fn decode_cpe(
    cfg: &Config,
    tables: &Tables,
    rng: &mut i32,
    br: &mut BitReader,
    ch0: &mut Channel,
    ch1: &mut Channel,
) -> Result<(), Error> {
    let common_window = br.read_bool()?;
    let mut ms_present = 0u8;
    ch0.ms_mask = [false; MAX_SFB_TOTAL];
    if common_window {
        let ics = decode_ics_info(cfg, br)?;
        ch0.ics = ics;
        ch1.ics = ics;
        ms_present = br.read(2)? as u8;
        if ms_present == 3 {
            return Err(Error::InvalidData("reserved ms_present value"));
        }
        let n = ics.num_window_groups * ics.max_sfb;
        match ms_present {
            0 => {}
            1 => {
                for i in 0..n {
                    ch0.ms_mask[i] = br.read_bool()?;
                }
            }
            2 => {
                for i in 0..n {
                    ch0.ms_mask[i] = true;
                }
            }
            _ => unreachable!(),
        }
    }
    ch0.coeffs = [0.0; 1024];
    ch1.coeffs = [0.0; 1024];
    decode_ics_payload(cfg, tables, rng, br, ch0, common_window)?;
    decode_ics_payload(cfg, tables, rng, br, ch1, common_window)?;

    if common_window {
        if ms_present != 0 {
            apply_mid_side(ch0, ch1);
        }
    }
    apply_intensity(ch0, ch1, ms_present);
    if ch0.tns.present {
        apply_tns(ch0);
    }
    if ch1.tns.present {
        apply_tns(ch1);
    }
    synthesize(ch0);
    synthesize(ch1);
    Ok(())
}

fn decode_ics_payload(
    cfg: &Config,
    tables: &Tables,
    rng: &mut i32,
    br: &mut BitReader,
    ch: &mut Channel,
    common_window: bool,
) -> Result<(), Error> {
    let global_gain = br.read(8)? as i32;
    if !common_window {
        ch.ics = decode_ics_info(cfg, br)?;
    }
    decode_section_data(br, ch)?;
    decode_scalefactors(br, tables, ch, global_gain)?;
    compute_scalefactors(ch);

    ch.pulse = None;
    if br.read_bool()? {
        if ch.ics.window_sequence == EIGHT_SHORT_SEQUENCE {
            return Err(Error::InvalidData("pulse data in an eight-short frame"));
        }
        ch.pulse = Some(decode_pulse(br, &ch.ics)?);
    }

    ch.tns.present = br.read_bool()?;
    if ch.tns.present {
        decode_tns(br, ch)?;
    }
    if br.read_bool()? {
        skip_gain_control(br, ch.ics.window_sequence)?;
    }

    decode_spectrum(tables, rng, br, ch)?;
    Ok(())
}

fn decode_ics_info(cfg: &Config, br: &mut BitReader) -> Result<Ics, Error> {
    let _reserved = br.read_bit()?;
    let window_sequence = br.read(2)? as u8;
    let window_shape = br.read_bool()?;
    let sr = cfg.sample_rate_index as usize;
    let mut ics = Ics::empty();
    ics.window_sequence = window_sequence;
    ics.window_shape = window_shape;
    if window_sequence == EIGHT_SHORT_SEQUENCE {
        ics.max_sfb = br.read(4)? as usize;
        ics.num_windows = 8;
        ics.num_window_groups = 1;
        ics.group_len[0] = 1;
        for _ in 0..7 {
            if br.read_bool()? {
                ics.group_len[ics.num_window_groups - 1] += 1;
            } else {
                ics.num_window_groups += 1;
                ics.group_len[ics.num_window_groups - 1] = 1;
            }
        }
        ics.swb_offset = tables::SWB_OFFSET_128[sr];
        ics.num_swb = tables::NUM_SWB_128[sr] as usize;
        ics.tns_max_bands = tables::TNS_MAX_BANDS_128[sr] as usize;
        ics.predictor_present = false;
    } else {
        ics.max_sfb = br.read(6)? as usize;
        ics.num_windows = 1;
        ics.num_window_groups = 1;
        ics.group_len[0] = 1;
        ics.swb_offset = tables::SWB_OFFSET_1024[sr];
        ics.num_swb = tables::NUM_SWB_1024[sr] as usize;
        ics.tns_max_bands = tables::TNS_MAX_BANDS_1024[sr] as usize;
        ics.predictor_present = br.read_bool()?;
        if ics.predictor_present {
            return Err(Error::Unsupported("AAC prediction/LTP is not supported"));
        }
    }
    if ics.max_sfb > ics.num_swb {
        return Err(Error::InvalidData("max_sfb exceeds the number of scalefactor bands"));
    }
    Ok(ics)
}

fn decode_section_data(br: &mut BitReader, ch: &mut Channel) -> Result<(), Error> {
    let bits = if ch.ics.window_sequence == EIGHT_SHORT_SEQUENCE {
        3
    } else {
        5
    };
    let max_sfb = ch.ics.max_sfb;
    for g in 0..ch.ics.num_window_groups {
        let mut k = 0usize;
        while k < max_sfb {
            let sect_band_type = br.read(4)? as u8;
            if sect_band_type == 12 {
                return Err(Error::InvalidData("reserved band type"));
            }
            let mut sect_end = k;
            loop {
                let inc = br.read(bits)? as usize;
                sect_end += inc;
                if sect_end > max_sfb {
                    return Err(Error::InvalidData("section exceeds max_sfb"));
                }
                if inc != (1usize << bits) - 1 {
                    break;
                }
            }
            for kk in k..sect_end {
                ch.band_type[g * max_sfb + kk] = sect_band_type;
            }
            k = sect_end;
        }
    }
    Ok(())
}

fn decode_scalefactors(
    br: &mut BitReader,
    tables: &Tables,
    ch: &mut Channel,
    global_gain: i32,
) -> Result<(), Error> {
    let mut offset = [global_gain, global_gain - NOISE_OFFSET, 0];
    let mut noise_flag = true;
    let max_sfb = ch.ics.max_sfb;
    for g in 0..ch.ics.num_window_groups {
        for sfb in 0..max_sfb {
            let idx = g * max_sfb + sfb;
            match ch.band_type[idx] {
                ZERO_BT => ch.sfo[idx] = 0,
                INTENSITY_BT | INTENSITY_BT2 => {
                    let diff = tables.scalefactor.decode(br)? as i32 - SCALE_DIFF_ZERO;
                    offset[2] += diff;
                    let clipped = offset[2].clamp(-155, 100);
                    ch.sfo[idx] = clipped - 100;
                }
                NOISE_BT => {
                    if noise_flag {
                        noise_flag = false;
                        offset[1] += br.read(NOISE_PRE_BITS)? as i32 - NOISE_PRE;
                    } else {
                        let diff = tables.scalefactor.decode(br)? as i32 - SCALE_DIFF_ZERO;
                        offset[1] += diff;
                    }
                    let clipped = offset[1].clamp(-100, 155);
                    ch.sfo[idx] = clipped;
                }
                _ => {
                    let diff = tables.scalefactor.decode(br)? as i32 - SCALE_DIFF_ZERO;
                    offset[0] += diff;
                    if offset[0] > 255 {
                        return Err(Error::InvalidData("scalefactor out of range"));
                    }
                    ch.sfo[idx] = offset[0] - 100;
                }
            }
        }
    }
    Ok(())
}

fn compute_scalefactors(ch: &mut Channel) {
    let n = ch.ics.num_window_groups * ch.ics.max_sfb;
    for i in 0..n {
        let bt = ch.band_type[i];
        let sfo = ch.sfo[i];
        ch.sf[i] = match bt {
            ZERO_BT => 0.0,
            INTENSITY_BT | INTENSITY_BT2 => pow2(-(sfo as f32 + 100.0) / 4.0),
            _ => pow2(sfo as f32 / 4.0),
        };
    }
}

fn pow2(x: f32) -> f32 {
    2.0f32.powf(x)
}

fn decode_pulse(br: &mut BitReader, ics: &Ics) -> Result<Pulse, Error> {
    let num = br.read(2)? as usize + 1;
    let pulse_swb = br.read(6)? as usize;
    if pulse_swb >= ics.num_swb {
        return Err(Error::InvalidData("pulse start band out of range"));
    }
    let mut pos = [0usize; 4];
    let mut amp = [0i32; 4];
    let last = ics.swb_offset[ics.num_swb] as usize;
    pos[0] = ics.swb_offset[pulse_swb] as usize + br.read(5)? as usize;
    if pos[0] >= last {
        return Err(Error::InvalidData("pulse position out of range"));
    }
    amp[0] = br.read(4)? as i32;
    for i in 1..num {
        pos[i] = br.read(5)? as usize + pos[i - 1];
        if pos[i] >= last {
            return Err(Error::InvalidData("pulse position out of range"));
        }
        amp[i] = br.read(4)? as i32;
    }
    Ok(Pulse { num, pos, amp })
}

fn decode_tns(br: &mut BitReader, ch: &mut Channel) -> Result<(), Error> {
    let is8 = ch.ics.window_sequence == EIGHT_SHORT_SEQUENCE;
    let max_order = if is8 { 7 } else { 12 };
    for w in 0..ch.ics.num_windows {
        let n_filt = br.read(if is8 { 1 } else { 2 })? as usize;
        ch.tns.n_filt[w] = n_filt;
        if n_filt == 0 {
            continue;
        }
        let coef_res = br.read_bool()?;
        for filt in 0..n_filt {
            let length = br.read(if is8 { 4 } else { 6 })? as usize;
            let order = br.read(if is8 { 3 } else { 5 })? as usize;
            if order > max_order {
                return Err(Error::InvalidData("TNS filter order out of range"));
            }
            ch.tns.length[w][filt] = length;
            ch.tns.order[w][filt] = order;
            if order > 0 {
                let direction = br.read_bool()?;
                let coef_compress = br.read_bool()?;
                let coef_len = (coef_res as u32 + 3) - coef_compress as u32;
                let map_idx = 2 * coef_compress as usize + coef_res as usize;
                let map = tables::TNS_MAPS[map_idx];
                ch.tns.direction[w][filt] = direction;
                for i in 0..order {
                    let v = br.read(coef_len)? as usize;
                    ch.tns.coef[w][filt][i] = map[v];
                }
            }
        }
    }
    Ok(())
}

fn skip_gain_control(br: &mut BitReader, sequence: u8) -> Result<(), Error> {
    const GAIN_MODE: [[usize; 3]; 4] = [[1, 0, 5], [2, 1, 2], [8, 0, 2], [2, 1, 5]];
    let mode = sequence as usize & 3;
    let max_band = br.read(2)? as usize;
    for _ in 0..max_band {
        for wd in 0..GAIN_MODE[mode][0] {
            let adjust_num = br.read(3)? as usize;
            for _ in 0..adjust_num {
                let extra = if wd == 0 && GAIN_MODE[mode][1] != 0 {
                    4
                } else {
                    GAIN_MODE[mode][2]
                };
                br.skip(4 + extra)?;
            }
        }
    }
    Ok(())
}

fn decode_spectrum(
    tables: &Tables,
    rng: &mut i32,
    br: &mut BitReader,
    ch: &mut Channel,
) -> Result<(), Error> {
    let ics = ch.ics;
    let offsets = ics.swb_offset;
    let mut gbase = 0usize;
    for g in 0..ics.num_window_groups {
        let g_len = ics.group_len[g];
        for sfb in 0..ics.max_sfb {
            let idx = g * ics.max_sfb + sfb;
            let band_type = ch.band_type[idx];
            let off_start = offsets[sfb] as usize;
            let off_len = offsets[sfb + 1] as usize - off_start;
            let sf = ch.sf[idx];
            for grp in 0..g_len {
                let base = gbase + grp * 128 + off_start;
                if band_type == ZERO_BT || band_type >= INTENSITY_BT2 {
                    continue;
                }
                if band_type == NOISE_BT {
                    generate_noise(rng, &mut ch.coeffs[base..base + off_len], sf);
                } else {
                    decode_codebook(tables, br, band_type, &mut ch.coeffs[base..base + off_len], sf)?;
                }
            }
        }
        gbase += g_len * 128;
    }

    if let Some(pulse) = ch.pulse {
        for i in 0..pulse.num {
            let pos = pulse.pos[i];
            let mut idx = 0usize;
            while idx + 1 < offsets.len() && offsets[idx + 1] as usize <= pos {
                idx += 1;
            }
            if idx >= MAX_SFB_TOTAL {
                continue;
            }
            if ch.band_type[idx] != NOISE_BT && ch.sf[idx] != 0.0 {
                let co = ch.coeffs[pos];
                let mut ico = -(pulse.amp[i] as f32);
                if co != 0.0 {
                    let v = co / ch.sf[idx];
                    ico = v / v.abs().sqrt().sqrt() + if v > 0.0 { -ico } else { ico };
                }
                ch.coeffs[pos] = ico.abs().cbrt() * ico * ch.sf[idx];
            }
        }
    }
    Ok(())
}

fn decode_codebook(
    tables: &Tables,
    br: &mut BitReader,
    band_type: u8,
    out: &mut [f32],
    sf: f32,
) -> Result<(), Error> {
    let m1 = (band_type - 1) as usize;
    let huff = &tables.spectral[m1];
    let vq = tables::CODEBOOK_VALS[m1];
    let idxt = tables::CODEBOOK_IDX[m1];
    let group = m1 >> 1;
    let len = out.len();
    let mut p = 0usize;
    match group {
        0 => {
            while p + 4 <= len {
                let sym = huff.decode(br)?;
                let ii = idxt[sym] as usize;
                for j in 0..4 {
                    out[p + j] = vq[(ii >> (2 * j)) & 3] * sf;
                }
                p += 4;
            }
        }
        1 => {
            while p + 4 <= len {
                let sym = huff.decode(br)?;
                let ii = idxt[sym] as usize;
                let nnz = ((ii >> 8) & 15) as u32;
                let signbits = br.read(nnz)?;
                let mut sleft = nnz;
                for j in 0..4 {
                    let mut v = vq[(ii >> (2 * j)) & 3];
                    if v != 0.0 {
                        sleft -= 1;
                        if (signbits >> sleft) & 1 == 1 {
                            v = -v;
                        }
                    }
                    out[p + j] = v * sf;
                }
                p += 4;
            }
        }
        2 => {
            while p + 2 <= len {
                let sym = huff.decode(br)?;
                let ii = idxt[sym] as usize;
                for j in 0..2 {
                    out[p + j] = vq[(ii >> (4 * j)) & 15] * sf;
                }
                p += 2;
            }
        }
        3 | 4 => {
            while p + 2 <= len {
                let sym = huff.decode(br)?;
                let ii = idxt[sym] as usize;
                let nnz = ((ii >> 8) & 15) as u32;
                let signbits = br.read(nnz)?;
                let mut sleft = nnz;
                for j in 0..2 {
                    let mut v = vq[(ii >> (4 * j)) & 15];
                    if v != 0.0 {
                        sleft -= 1;
                        if (signbits >> sleft) & 1 == 1 {
                            v = -v;
                        }
                    }
                    out[p + j] = v * sf;
                }
                p += 2;
            }
        }
        _ => {
            while p + 2 <= len {
                let sym = huff.decode(br)?;
                let ii = idxt[sym] as usize;
                let nnz = ((ii >> 12) & 15) as u32;
                let signbits = br.read(nnz)?;
                let mut sleft = nnz;
                for j in 0..2 {
                    let mut v = if (ii >> (8 + j)) & 1 == 1 {
                        decode_escape(br)?
                    } else {
                        vq[(ii >> (4 * j)) & 15]
                    };
                    if v != 0.0 {
                        sleft -= 1;
                        if (signbits >> sleft) & 1 == 1 {
                            v = -v;
                        }
                    }
                    out[p + j] = v * sf;
                }
                p += 2;
            }
        }
    }
    Ok(())
}

fn decode_escape(br: &mut BitReader) -> Result<f32, Error> {
    let mut b = 0u32;
    loop {
        if br.read_bit()? == 0 {
            break;
        }
        b += 1;
        if b > 8 {
            return Err(Error::InvalidData("escape sequence overflow"));
        }
    }
    let bits = b + 4;
    let n = (1u32 << bits) + br.read(bits)?;
    Ok((n as f32).powf(4.0 / 3.0))
}

fn generate_noise(rng: &mut i32, out: &mut [f32], sf: f32) {
    let mut energy = 0f32;
    for v in out.iter_mut() {
        *rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = *rng as f32;
        *v = x;
        energy += x * x;
    }
    if energy > 0.0 {
        let scale = sf / energy.sqrt();
        for v in out.iter_mut() {
            *v *= scale;
        }
    }
}

fn apply_mid_side(ch0: &mut Channel, ch1: &mut Channel) {
    let ics = ch0.ics;
    let mut gbase = 0usize;
    for g in 0..ics.num_window_groups {
        let g_len = ics.group_len[g];
        for sfb in 0..ics.max_sfb {
            let idx = g * ics.max_sfb + sfb;
            if ch0.ms_mask[idx] && ch0.band_type[idx] < NOISE_BT && ch1.band_type[idx] < NOISE_BT {
                let start = ics.swb_offset[sfb] as usize;
                let end = ics.swb_offset[sfb + 1] as usize;
                for grp in 0..g_len {
                    for k in start..end {
                        let pos = gbase + grp * 128 + k;
                        let l = ch0.coeffs[pos];
                        let r = ch1.coeffs[pos];
                        ch0.coeffs[pos] = l + r;
                        ch1.coeffs[pos] = l - r;
                    }
                }
            }
        }
        gbase += g_len * 128;
    }
}

fn apply_intensity(ch0: &mut Channel, ch1: &mut Channel, ms_present: u8) {
    let ics = ch1.ics;
    let mut gbase = 0usize;
    for g in 0..ics.num_window_groups {
        let g_len = ics.group_len[g];
        for sfb in 0..ics.max_sfb {
            let idx = g * ics.max_sfb + sfb;
            let bt = ch1.band_type[idx];
            if bt == INTENSITY_BT || bt == INTENSITY_BT2 {
                let mut c = -1.0f32 + 2.0 * (bt as f32 - 14.0);
                if ms_present != 0 {
                    c *= 1.0 - 2.0 * if ch0.ms_mask[idx] { 1.0 } else { 0.0 };
                }
                let scale = c * ch1.sf[idx];
                let start = ics.swb_offset[sfb] as usize;
                let end = ics.swb_offset[sfb + 1] as usize;
                for grp in 0..g_len {
                    for k in start..end {
                        let pos = gbase + grp * 128 + k;
                        ch1.coeffs[pos] = ch0.coeffs[pos] * scale;
                    }
                }
            }
        }
        gbase += g_len * 128;
    }
}

fn apply_tns(ch: &mut Channel) {
    let ics = ch.ics;
    let mmm = ics.tns_max_bands.min(ics.max_sfb);
    if mmm == 0 {
        return;
    }
    for w in 0..ics.num_windows {
        let mut bottom = ics.num_swb;
        for filt in 0..ch.tns.n_filt[w] {
            let top = bottom;
            bottom = top.saturating_sub(ch.tns.length[w][filt]);
            let order = ch.tns.order[w][filt];
            if order == 0 {
                continue;
            }
            let mut lpc = [0f32; 12];
            for i in 0..order {
                let r = -ch.tns.coef[w][filt][i];
                lpc[i] = r;
                for j in 0..(i + 1) / 2 {
                    let f = lpc[j];
                    let b = lpc[i - 1 - j];
                    lpc[j] = f + r * b;
                    lpc[i - 1 - j] = b + r * f;
                }
            }
            let start_off = ics.swb_offset[bottom.min(mmm)] as usize;
            let end_off = ics.swb_offset[top.min(mmm)] as usize;
            if end_off <= start_off {
                continue;
            }
            let size = end_off - start_off;
            let (mut pos, inc) = if ch.tns.direction[w][filt] {
                (end_off as i32 - 1, -1i32)
            } else {
                (start_off as i32, 1i32)
            };
            pos += (w * 128) as i32;
            for m in 0..size {
                for i in 1..=m.min(order) {
                    let prev = ch.coeffs[(pos - i as i32 * inc) as usize];
                    ch.coeffs[pos as usize] -= prev * lpc[i - 1];
                }
                pos += inc;
            }
        }
    }
}

fn synthesize(ch: &mut Channel) {
    let ics = ch.ics;
    let prev_shape = ch.prev_shape;
    let cur_shape = ics.window_shape;
    let mut out = [0f32; 1024];
    let mut overlap = [0f32; 1024];

    if ics.window_sequence == EIGHT_SHORT_SEQUENCE {
        let mut buf = [0f32; 2048];
        for i in 0..8 {
            let mut input = [0f32; 128];
            input.copy_from_slice(&ch.coeffs[i * 128..i * 128 + 128]);
            let mut block = [0f32; 256];
            imdct::imdct_short(&input, &mut block);
            let (left_shape, right_shape) = if i == 0 {
                (prev_shape, cur_shape)
            } else {
                (cur_shape, cur_shape)
            };
            let wa = imdct::window_short(left_shape);
            let wb = imdct::window_short(right_shape);
            for n in 0..128 {
                block[n] *= wa[n];
                block[255 - n] *= wb[n];
            }
            let off = 448 + 128 * i;
            for n in 0..256 {
                buf[off + n] += block[n];
            }
        }
        for n in 0..1024 {
            out[n] = ch.overlap[n] + buf[n];
        }
        overlap.copy_from_slice(&buf[1024..2048]);
    } else {
        let mut input = [0f32; 1024];
        input.copy_from_slice(&ch.coeffs);
        let mut buf = [0f32; 2048];
        imdct::imdct_long(&input, &mut buf);
        let la = imdct::window_long(prev_shape);
        let ra = imdct::window_long(cur_shape);
        let mut w = [0f32; 2048];
        match ics.window_sequence {
            ONLY_LONG_SEQUENCE => {
                for n in 0..1024 {
                    w[n] = la[n];
                    w[2047 - n] = ra[n];
                }
            }
            LONG_START_SEQUENCE => {
                for n in 0..1024 {
                    w[n] = la[n];
                }
                for n in 1024..1472 {
                    w[n] = 1.0;
                }
                let sa = imdct::window_short(cur_shape);
                for n in 0..128 {
                    w[1472 + n] = sa[127 - n];
                }
            }
            LONG_STOP_SEQUENCE => {
                let sa = imdct::window_short(prev_shape);
                for n in 0..128 {
                    w[448 + n] = sa[n];
                }
                for n in 576..1024 {
                    w[n] = 1.0;
                }
                for n in 0..1024 {
                    w[1024 + n] = ra[1023 - n];
                }
            }
            _ => unreachable!(),
        }
        for n in 0..2048 {
            buf[n] *= w[n];
        }
        for n in 0..1024 {
            out[n] = ch.overlap[n] + buf[n];
        }
        overlap.copy_from_slice(&buf[1024..2048]);
    }

    ch.output = out;
    ch.overlap = overlap;
    ch.prev_shape = cur_shape;
}

fn skip_data_stream_element(br: &mut BitReader) -> Result<(), Error> {
    let byte_align = br.read_bool()?;
    let mut count = br.read(8)? as usize;
    if count == 255 {
        count += br.read(8)? as usize;
    }
    if byte_align {
        br.align();
    }
    br.skip(count * 8)?;
    Ok(())
}

fn skip_fill_element(br: &mut BitReader, count: usize, core_only: bool) -> Result<(), Error> {
    let mut count = count;
    if count == 15 {
        // The second count can be 0.
        count = 14 + br.read(8)? as usize;
    }
    if count == 0 {
        return Ok(());
    }
    // The first four bits are the extension type.  SBR (HE-AAC) and
    // SBR+PS ride in a FIL element under an AAC-LC ADTS header, so detect
    // them here and reject rather than decoding the LC core alone, unless that
    // is what the caller asked for.
    let ext = br.read(4)?;
    if !core_only && (ext == 0x0D || ext == 0x0E) {
        return Err(Error::Unsupported("SBR (HE-AAC) is not supported"));
    }
    br.skip(count * 8 - 4)?;
    Ok(())
}

fn skip_program_config_element(br: &mut BitReader) -> Result<(), Error> {
    br.read(2)?; // object_type
    br.read(4)?; // sampling_frequency_index
    let num_front = br.read(4)? as usize;
    let num_side = br.read(4)? as usize;
    let num_back = br.read(4)? as usize;
    let num_lfe = br.read(2)? as usize;
    let num_assoc = br.read(3)? as usize;
    let num_cc = br.read(4)? as usize;
    if br.read_bool()? {
        br.read(4)?;
    }
    if br.read_bool()? {
        br.read(4)?;
    }
    if br.read_bool()? {
        br.read(3)?;
    }
    for _ in 0..num_front + num_side + num_back {
        br.read(1)?;
        br.read(4)?;
    }
    for _ in 0..num_lfe {
        br.read(4)?;
    }
    for _ in 0..num_assoc {
        br.read(4)?;
    }
    for _ in 0..num_cc {
        br.read(1)?;
        br.read(4)?;
    }
    br.align();
    let comment = br.read(8)? as usize;
    br.skip(comment * 8)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adts_header_round_trip() {
        // Mono 44.1 kHz AAC-LC frame with a 7 byte header and 100 byte payload.
        let mut h = [0u8; 7];
        h[0] = 0xff;
        h[1] = 0xf1; // MPEG-4, layer 0, no CRC
        h[2] = (1 << 6) | (4 << 2); // profile LC, 44.1 kHz
        h[3] = (1 << 6) | ((107 >> 11) as u8 & 0x03);
        h[4] = ((107 >> 3) & 0xff) as u8;
        h[5] = (((107 & 0x07) << 5) as u8) | 0x1f;
        h[6] = 0xfc;
        let parsed = parse_adts(&h).unwrap();
        assert_eq!(parsed.frame_length, 107);
        assert_eq!(parsed.header_len, 7);
        assert_eq!(parsed.config.channels, 1);
        assert_eq!(parsed.config.sample_rate, 44100);
    }

    #[test]
    fn rejects_non_lc() {
        assert!(Config::new(1, 4, 2).is_err());
    }

    #[test]
    fn a_fill_element_can_say_twice_how_long_it_is() {
        for (second, length) in [(0u8, 14), (3, 17)] {
            let mut data = vec![0; 1 + length];
            data[0] = second;
            let mut br = BitReader::new(&data);
            skip_fill_element(&mut br, 15, false).unwrap();
            assert_eq!(br.bits_left(), 0);
        }
    }
}
