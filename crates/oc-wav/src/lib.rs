//! A small, dependency-free RIFF/WAVE reader and writer.
//!
//! The reader accepts the formats Windows and FFmpeg produce most often:
//! unsigned 8-bit PCM, signed 16/24/32-bit PCM, 32/64-bit IEEE float, and
//! `WAVE_FORMAT_EXTENSIBLE` wrappers around PCM or float.  Samples are exposed
//! as interleaved `f32` so callers do not have to care which on-disk format
//! was used.  Unsupported encodings are rejected with a precise error instead
//! of being interpreted as noise.

use std::fmt;
use std::io::{Read, Seek, SeekFrom};

const FORMAT_PCM: u16 = 1;
const FORMAT_FLOAT: u16 = 3;
const FORMAT_EXTENSIBLE: u16 = 0xfffe;
/// What follows the format tag in the GUID of every standard sub-format.
const SUBTYPE_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];

/// The sample encoding of a WAVE file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    U8,
    I16,
    I24,
    I32,
    F32,
    F64,
}

impl Format {
    pub fn bits(self) -> u16 {
        match self {
            Format::U8 => 8,
            Format::I16 => 16,
            Format::I24 => 24,
            Format::I32 => 32,
            Format::F32 => 32,
            Format::F64 => 64,
        }
    }

    pub fn bytes(self) -> usize {
        self.bits() as usize / 8
    }

    pub fn is_float(self) -> bool {
        matches!(self, Format::F32 | Format::F64)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wav {
    pub channels: u16,
    pub sample_rate: u32,
    pub format: Format,
    /// Interleaved samples in `[-1, 1]` for integer formats.
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<&str> for Error {
    fn from(value: &str) -> Self {
        Error(value.to_string())
    }
}

impl From<String> for Error {
    fn from(value: String) -> Self {
        Error(value)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(message.into()))
}

fn u16_at(data: &[u8], offset: usize) -> Result<u16> {
    if offset + 2 > data.len() {
        return err("unexpected end of WAVE file");
    }
    Ok(u16::from_le_bytes([data[offset], data[offset + 1]]))
}

fn u32_at(data: &[u8], offset: usize) -> Result<u32> {
    if offset + 4 > data.len() {
        return err("unexpected end of WAVE file");
    }
    Ok(u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ]))
}

fn fourcc(data: &[u8], offset: usize) -> Result<[u8; 4]> {
    if offset + 4 > data.len() {
        return err("unexpected end of WAVE file");
    }
    Ok([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
}

#[derive(Clone, Copy)]
struct Fmt {
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    format: Format,
}

impl Wav {
    /// Parse a complete RIFF/WAVE byte buffer.
    pub fn parse(data: &[u8]) -> Result<Wav> {
        if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
            return err("not a RIFF/WAVE file");
        }
        let riff_size = u32_at(data, 4)? as usize;
        let end = (8 + riff_size).min(data.len());
        if riff_size < 4 || end < 12 {
            return err("invalid RIFF size");
        }

        let mut fmt: Option<Fmt> = None;
        let mut payload: Option<&[u8]> = None;
        let mut pos = 12usize;
        while pos + 8 <= end {
            let id = fourcc(data, pos)?;
            let size = u32_at(data, pos + 4)? as usize;
            let body = pos + 8;
            let next = body
                .checked_add(size)
                .and_then(|v| v.checked_add(size & 1))
                .ok_or_else(|| Error("WAVE chunk size overflows".into()))?;
            if body + size > end {
                return err("WAVE chunk extends past the RIFF payload");
            }
            match &id {
                b"fmt " => fmt = Some(parse_fmt(&data[body..body + size])?),
                b"data" => payload = Some(&data[body..body + size]),
                _ => {}
            }
            pos = next;
        }

        let fmt = fmt.ok_or_else(|| Error("WAVE file has no fmt chunk".into()))?;
        let payload = payload.ok_or_else(|| Error("WAVE file has no data chunk".into()))?;
        if fmt.channels == 0 {
            return err("WAVE file declares zero channels");
        }
        let frame_bytes = fmt.block_align as usize;
        if frame_bytes == 0 {
            return err("WAVE block alignment is zero");
        }
        let expected = fmt.channels as usize * fmt.format.bytes();
        if frame_bytes != expected {
            return err(format!(
                "WAVE block alignment {frame_bytes} does not match {} channels of {}",
                fmt.channels,
                fmt.format.bits()
            ));
        }
        if payload.len() % frame_bytes != 0 {
            return err("WAVE data chunk ends in a partial sample frame");
        }
        let mut samples = Vec::new();
        decode_samples(payload, fmt.format, &mut samples)?;
        Ok(Wav {
            channels: fmt.channels,
            sample_rate: fmt.sample_rate,
            format: fmt.format,
            samples,
        })
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    /// Encode the samples as a RIFF/WAVE file in this value's sample format
    /// (16-bit PCM for `Format::I16`, 32-bit IEEE float for `Format::F32`,
    /// and so on).
    pub fn to_bytes(&self) -> Vec<u8> {
        encode(self.channels, self.sample_rate, &self.samples, self.format)
    }

    /// Encode the samples as a canonical 16-bit PCM WAVE file.
    pub fn to_pcm16_bytes(&self) -> Vec<u8> {
        encode(self.channels, self.sample_rate, &self.samples, Format::I16)
    }

    /// Write a canonical 16-bit PCM WAVE file.
    pub fn write_pcm16(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_pcm16_bytes())
    }

    /// Build a WAVE file from interleaved float samples.
    pub fn from_float(channels: u16, sample_rate: u32, samples: Vec<f32>) -> Wav {
        Wav {
            channels,
            sample_rate,
            format: Format::F32,
            samples,
        }
    }
}

fn parse_fmt(data: &[u8]) -> Result<Fmt> {
    if data.len() < 16 {
        return err("fmt chunk is shorter than 16 bytes");
    }
    let mut tag = u16_at(data, 0)?;
    let channels = u16_at(data, 2)?;
    let sample_rate = u32_at(data, 4)?;
    let block_align = u16_at(data, 12)?;
    let bits = u16_at(data, 14)?;
    if tag == FORMAT_EXTENSIBLE {
        if data.len() < 40 {
            return err("WAVE_FORMAT_EXTENSIBLE fmt chunk is too short");
        }
        let valid_bits = u16_at(data, 18)?;
        if valid_bits != 0 && valid_bits > bits {
            return err("WAVE valid bits exceed the container size");
        }
        // The SubFormat GUID starts at byte 24 and is 16 bytes long.  Only the
        // first little-endian word distinguishes PCM from IEEE float; the
        // remaining 14 bytes are the fixed KSDATAFORMAT_SUBTYPE tail shared by
        // every standard sub-format.
        tag = u16_at(data, 24)?;
        let guid_tail = &data[26..40];
        if guid_tail != SUBTYPE_TAIL {
            return err("unsupported WAVE_FORMAT_EXTENSIBLE sub-format");
        }
    }
    let format = match (tag, bits) {
        (FORMAT_PCM, 8) => Format::U8,
        (FORMAT_PCM, 16) => Format::I16,
        (FORMAT_PCM, 24) => Format::I24,
        (FORMAT_PCM, 32) => Format::I32,
        (FORMAT_FLOAT, 32) => Format::F32,
        (FORMAT_FLOAT, 64) => Format::F64,
        (FORMAT_PCM, other) => {
            return err(format!("unsupported PCM sample width: {other} bits"));
        }
        (FORMAT_FLOAT, other) => {
            return err(format!("unsupported float sample width: {other} bits"));
        }
        (other, _) => return err(format!("unsupported WAVE format tag 0x{other:04x}")),
    };
    if sample_rate == 0 {
        return err("WAVE sample rate is zero");
    }
    Ok(Fmt {
        channels,
        sample_rate,
        block_align,
        format,
    })
}

/// Appends the samples in `data`, as WAVE files have them, in `[-1, 1]` for
/// integer formats.
pub fn decode_samples(data: &[u8], format: Format, out: &mut Vec<f32>) -> Result<()> {
    let width = format.bytes();
    if width == 0 || data.len() % width != 0 {
        return err("WAVE sample data is not a whole number of samples");
    }
    out.reserve(data.len() / width);
    match format {
        Format::U8 => out.extend(data.iter().map(|&v| (v as f32 - 128.0) / 128.0)),
        Format::I16 => {
            for chunk in data.chunks_exact(2) {
                out.push(i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0);
            }
        }
        Format::I24 => {
            for chunk in data.chunks_exact(3) {
                let value = ((chunk[2] as i32) << 24 | (chunk[1] as i32) << 16 | (chunk[0] as i32) << 8)
                    >> 8;
                out.push(value as f32 / 8388608.0);
            }
        }
        Format::I32 => {
            for chunk in data.chunks_exact(4) {
                let value = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(value as f32 / 2147483648.0);
            }
        }
        Format::F32 => {
            for chunk in data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        Format::F64 => {
            for chunk in data.chunks_exact(8) {
                let value = f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(value as f32);
            }
        }
    }
    Ok(())
}

/// Appends integer samples of `bits` bits as WAVE files store them: little
/// endian, in whole bytes, with the unused low bits zero.
pub fn pack_pcm(samples: &[i32], bits: u32, out: &mut Vec<u8>) {
    let bits = bits.clamp(1, 32);
    let bytes = bits.div_ceil(8) as usize;
    let shift = 8 * bytes as u32 - bits;
    let start = out.len();
    out.resize(start + samples.len() * bytes, 0);
    let out = &mut out[start..];
    match bytes {
        // Bytes are unsigned.
        1 => {
            for (to, &s) in out.iter_mut().zip(samples) {
                *to = (s << shift) as u8 ^ 0x80;
            }
        }
        2 => pack::<2>(samples, shift, out),
        3 => pack::<3>(samples, shift, out),
        _ => pack::<4>(samples, shift, out),
    }
}

fn pack<const BYTES: usize>(samples: &[i32], shift: u32, out: &mut [u8]) {
    for (to, &s) in out.chunks_exact_mut(BYTES).zip(samples) {
        to.copy_from_slice(&(s << shift).to_le_bytes()[..BYTES]);
    }
}

/// The header of an integer PCM file: everything before the samples.
///
/// More than 16 bits or two channels, or a depth that is not a whole number of
/// bytes, take `WAVE_FORMAT_EXTENSIBLE`. Only that has the `channel_mask`,
/// which names the speakers.
pub fn pcm_header(
    channels: u16,
    sample_rate: u32,
    bits: u32,
    channel_mask: u32,
    data_len: u64,
) -> Result<Vec<u8>> {
    if channels == 0 || !(1..=32).contains(&bits) {
        return err("WAVE files need channels, and samples of 1 to 32 bits");
    }
    let bytes = bits.div_ceil(8) as u16;
    let extensible = bits > 16 || bits % 8 != 0 || channels > 2;
    let fmt_len: u32 = if extensible { 40 } else { 16 };
    let riff_len = data_len
        .checked_add(4 + 8 + fmt_len as u64 + 8 + (data_len & 1))
        .and_then(|len| u32::try_from(len).ok())
        .ok_or_else(|| Error("the audio is too long for a WAVE file (4 GiB)".into()))?;
    let block_align = channels
        .checked_mul(bytes)
        .ok_or_else(|| Error("too many channels for a WAVE file".into()))?;
    let mut out = Vec::with_capacity(68);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&fmt_len.to_le_bytes());
    let tag = if extensible { FORMAT_EXTENSIBLE } else { FORMAT_PCM };
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&sample_rate.saturating_mul(block_align as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&(8 * bytes).to_le_bytes());
    if extensible {
        out.extend_from_slice(&22u16.to_le_bytes());
        out.extend_from_slice(&(bits as u16).to_le_bytes());
        out.extend_from_slice(&channel_mask.to_le_bytes());
        out.extend_from_slice(&FORMAT_PCM.to_le_bytes());
        out.extend_from_slice(&SUBTYPE_TAIL);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    Ok(out)
}

/// The 16 bits that stand for a sample in `[-1, 1]`.
pub fn to_pcm16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// The header of a canonical 16-bit PCM file, as [`Wav::to_pcm16_bytes`] writes
/// it, for `data_len` bytes of samples.
pub fn canonical_header(channels: u16, sample_rate: u32, data_len: u64) -> Result<Vec<u8>> {
    let too_long = || Error("the audio is too long for a WAVE file (4 GiB)".into());
    let size = u32::try_from(data_len).map_err(|_| too_long())?;
    let riff = size.checked_add(36 + (size & 1)).ok_or_else(too_long)?;
    let mut header = encode(channels, sample_rate, &[], Format::I16);
    header[4..8].copy_from_slice(&riff.to_le_bytes());
    header[40..44].copy_from_slice(&size.to_le_bytes());
    Ok(header)
}

/// The offset and length of the `data` chunk, whatever the format of its samples
/// is, or nothing if this is no WAVE file or has none. A size that is larger than
/// the file, as recorders leave behind, is cut.
pub fn find_data(source: &mut (impl Read + Seek)) -> std::io::Result<Option<(u64, u64)>> {
    let length = source.seek(SeekFrom::End(0))?;
    let mut head = [0; 12];
    if length < 12 {
        return Ok(None);
    }
    source.rewind()?;
    source.read_exact(&mut head)?;
    if !head.starts_with(b"RIFF") || &head[8..] != b"WAVE" {
        return Ok(None);
    }
    let mut pos = 12;
    while pos + 8 <= length {
        source.seek(SeekFrom::Start(pos))?;
        source.read_exact(&mut head[..8])?;
        let size = u64::from(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
        pos += 8;
        if head.starts_with(b"data") {
            return Ok(Some((pos, size.min(length - pos))));
        }
        pos += size + (size & 1);
    }
    Ok(None)
}

/// What a file has, and where its samples are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index {
    pub channels: u16,
    pub sample_rate: u32,
    pub format: Format,
    /// The offset and length of the samples.
    pub data: (u64, u64),
    /// The file ends before its samples do.
    pub cut: bool,
}

impl Index {
    /// Reads everything but the samples.
    pub fn open(source: &mut (impl Read + Seek)) -> Result<Index> {
        let failed = |error: std::io::Error| Error(format!("reading: {error}"));
        let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
        let mut read = |offset: u64, count: u64| -> Result<Vec<u8>> {
            let mut bytes = Vec::new();
            source.seek(SeekFrom::Start(offset)).map_err(failed)?;
            source.take(count).read_to_end(&mut bytes).map_err(failed)?;
            Ok(bytes)
        };
        let head = read(0, 12)?;
        if !head.starts_with(b"RIFF") || head.get(8..12) != Some(b"WAVE") {
            return err("not a RIFF/WAVE file");
        }
        let (mut format, mut data) = (None, None);
        let mut pos = 12u64;
        while pos + 8 <= length && (format.is_none() || data.is_none()) {
            let head = read(pos, 8)?;
            let size = u64::from(u32_at(&head, 4)?);
            pos += 8;
            match &head[..4] {
                // Longer ones have nothing more that is looked at.
                b"fmt " => format = Some(parse_fmt(&read(pos, size.min(1024))?)?),
                b"data" => {
                    // Programs that cannot go back leave all bits set.
                    let cut = size > length - pos && size != u32::MAX.into();
                    data = Some((pos, size.min(length - pos), cut));
                }
                _ => {}
            }
            pos += size + (size & 1);
        }
        let format = format.ok_or_else(|| Error("WAVE file has no fmt chunk".into()))?;
        let (offset, size, cut) =
            data.ok_or_else(|| Error("WAVE file has no data chunk".into()))?;
        if format.channels == 0 {
            return err("WAVE file declares zero channels");
        }
        if format.block_align as usize != format.channels as usize * format.format.bytes() {
            return err(format!(
                "WAVE block alignment {} does not match {} channels of {}",
                format.block_align,
                format.channels,
                format.format.bits()
            ));
        }
        Ok(Index {
            channels: format.channels,
            sample_rate: format.sample_rate,
            format: format.format,
            data: (offset, size),
            cut,
        })
    }
}

fn encode(channels: u16, sample_rate: u32, samples: &[f32], format: Format) -> Vec<u8> {
    let channels = channels.max(1);
    let width = format.bytes();
    let block_align = channels as usize * width;
    let data_len = samples.len() * width;
    let riff_len = 4 + 8 + 16 + 8 + data_len + (data_len & 1);
    let mut out = Vec::with_capacity(8 + riff_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_len as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    let tag = if format.is_float() { FORMAT_FLOAT } else { FORMAT_PCM };
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    let byte_rate = sample_rate as usize * block_align;
    out.extend_from_slice(&(byte_rate as u32).to_le_bytes());
    out.extend_from_slice(&(block_align as u16).to_le_bytes());
    out.extend_from_slice(&(format.bits()).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    match format {
        Format::U8 => out.extend(samples.iter().map(|v| {
            ((v.clamp(-1.0, 1.0) * 127.0 + 128.0).round() as i32).clamp(0, 255) as u8
        })),
        Format::I16 => {
            for &v in samples {
                out.extend_from_slice(&to_pcm16(v).to_le_bytes());
            }
        }
        Format::I24 => {
            for &v in samples {
                let q = (v.clamp(-1.0, 1.0) * 8388607.0).round() as i32;
                out.extend_from_slice(&q.to_le_bytes()[..3]);
            }
        }
        Format::I32 => {
            for &v in samples {
                let q = (v.clamp(-1.0, 1.0) * 2147483647.0).round() as i32;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        Format::F32 => {
            for &v in samples {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Format::F64 => {
            for &v in samples {
                out.extend_from_slice(&(v as f64).to_le_bytes());
            }
        }
    }
    if data_len & 1 != 0 {
        out.push(0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_data_of_any_format() {
        let find = |file: &[u8]| find_data(&mut std::io::Cursor::new(file)).unwrap();
        let mut file = b"RIFF____WAVEfmt \x03\0\0\0abc\0data\x04\0\0\0wxyzLIST".to_vec();
        assert_eq!(find(&file), Some((32, 4)));
        file[28] = 0xff;
        assert_eq!(find(&file), Some((32, 8)));
        assert_eq!((find(&file[..24]), find(b"RIFF")), (None, None));
    }

    #[test]
    fn round_trips_pcm16() {
        let samples: Vec<f32> = vec![0.0, 0.5, -0.5, 1.0, -1.0, 0.25];
        let wav = Wav {
            channels: 2,
            sample_rate: 48000,
            format: Format::I16,
            samples: samples.clone(),
        };
        let bytes = wav.to_pcm16_bytes();
        let parsed = Wav::parse(&bytes).unwrap();
        assert_eq!(parsed.channels, 2);
        assert_eq!(parsed.sample_rate, 48000);
        assert_eq!(parsed.format, Format::I16);
        assert_eq!(parsed.samples.len(), samples.len());
        for (a, b) in parsed.samples.iter().zip(&samples) {
            assert!((a - b).abs() < 1.0 / 32767.0);
        }
    }

    #[test]
    fn reads_extensible_pcm() {
        // Build a 16-bit extensible file by hand.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&64u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&40u32.to_le_bytes());
        bytes.extend_from_slice(&FORMAT_EXTENSIBLE.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&8000u32.to_le_bytes());
        bytes.extend_from_slice(&16000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(&22u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&FORMAT_PCM.to_le_bytes());
        bytes.extend_from_slice(&[
            0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
        ]);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&0x4000i16.to_le_bytes());
        bytes.extend_from_slice(&0xc000u16.to_le_bytes());
        let wav = Wav::parse(&bytes).unwrap();
        assert_eq!(wav.samples, vec![0.5, -0.5]);
    }

    #[test]
    fn integer_files_keep_every_bit() {
        for bits in [8u32, 16, 20, 24, 32] {
            let top = 1i64 << (bits - 1);
            let samples = [0, 1, -1, (top - 1) as i32, -top as i32, 77];
            let mut data = Vec::new();
            pack_pcm(&samples, bits, &mut data);
            let mut file = pcm_header(2, 96000, bits, 3, data.len() as u64).unwrap();
            file.extend_from_slice(&data);
            assert_eq!(file.len() - 8, u32_at(&file, 4).unwrap() as usize);
            let wav = Wav::parse(&file).unwrap();
            assert_eq!((wav.channels, wav.sample_rate), (2, 96000));
            assert_eq!(wav.format.bits() as u32, bits.div_ceil(8) * 8);
            if bits <= 24 {
                let want: Vec<f32> = samples.iter().map(|&s| s as f32 / top as f32).collect();
                assert_eq!(wav.samples, want, "{bits} bits");
            } else {
                let want: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                assert_eq!(data, want);
            }
        }
        // The largest file has a RIFF size that just fits 32 bits.
        let most = u32::MAX as u64 - 60;
        assert!(pcm_header(2, 48000, 24, 3, most - 1).is_ok());
        for len in [most + 1, u32::MAX as u64, u64::MAX] {
            assert!(pcm_header(2, 48000, 24, 3, len).is_err());
        }
    }

    #[test]
    fn rejects_unknown_formats() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&36u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&6u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&8000u32.to_le_bytes());
        bytes.extend_from_slice(&8000u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&8u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert!(Wav::parse(&bytes).is_err());
    }

    #[test]
    fn writes_float_and_reads_it_back() {
        let samples = vec![0.1, -0.25, 0.75];
        let bytes = encode(1, 44100, &samples, Format::F32);
        let parsed = Wav::parse(&bytes).unwrap();
        assert_eq!(parsed.format, Format::F32);
        assert_eq!(parsed.samples, samples);
    }
}
