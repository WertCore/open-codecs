//! Writes FLAC frames with any syntax, so that tests do not depend on what an
//! encoder happens to choose.
#![allow(dead_code)]

use oc_bitstream::BitWriter;

/// A small generator (xorshift64*), so that every run sees the same streams.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A number from 0 to `n - 1`.
    pub fn below(&mut self, n: u32) -> u32 {
        (((self.next() >> 32) * u64::from(n)) >> 32) as u32
    }

    /// A signed number of `bits` bits.
    pub fn signed(&mut self, bits: u32) -> i64 {
        self.next() as i64 >> (64 - bits)
    }
}

/// How a channel is stored. What cannot hold the samples is not for the caller to
/// know: [`Coding::write`] falls back to samples as they are.
#[derive(Clone, Debug)]
pub enum Coding {
    Constant,
    Verbatim,
    Fixed(usize),
    Linear {
        coefs: Vec<i64>,
        precision: u32,
        shift: i32,
    },
}

/// How residuals are stored.
#[derive(Clone, Copy, Debug)]
pub struct Rice {
    /// Five bits for a parameter.
    pub wide: bool,
    pub partitions: u32,
    /// Added to the best parameter.
    pub offset: i32,
    /// Every so many partitions is written out.
    pub escape: u32,
}

const FIXED: [&[i64]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];

fn signed(w: &mut BitWriter, value: i64, bits: u32) {
    let value = value as u64 & (u64::MAX >> (64 - bits));
    if bits > 32 {
        w.u((value >> 32) as u32, bits - 32);
    }
    w.u(value as u32, bits.min(32));
}

fn zeros(w: &mut BitWriter, mut count: u64) {
    while count > 0 {
        let some = count.min(32) as u32;
        w.u(0, some);
        count -= u64::from(some);
    }
}

/// The residuals behind the first `coefs.len()` samples, if they have 32 bits.
fn residuals(samples: &[i64], coefs: &[i64], shift: i32) -> Option<Vec<i64>> {
    let order = coefs.len();
    let residual = |i: usize| {
        let past = samples[i - order..i].iter().rev();
        let sum: i64 = past.zip(coefs).map(|(s, c)| s * c).sum();
        let predicted = if shift < 0 {
            sum << -shift
        } else {
            sum >> shift
        };
        samples[i] - predicted
    };
    let all: Vec<i64> = (order..samples.len()).map(residual).collect();
    let fits = all.iter().all(|r| r.abs() < 1 << 31);
    fits.then_some(all)
}

fn write_residuals(w: &mut BitWriter, rice: &Rice, residuals: &[i64], order: usize) {
    let block = residuals.len() + order;
    let mut partitions = rice.partitions;
    while block & ((1 << partitions) - 1) != 0 || block >> partitions <= order {
        partitions -= 1;
    }
    // Four bits for a parameter would make codes of thousands of bits.
    let wide = rice.wide || residuals.iter().any(|r| r.abs() > 1 << 20);
    w.u(wide as u32, 2);
    w.u(partitions, 4);
    let bits = 4 + wide as u32;
    let most = (1 << bits) - 2;
    let mut rest = residuals;
    for n in 0..1u32 << partitions {
        let length = (block >> partitions) - if n == 0 { order } else { 0 };
        let (part, after) = rest.split_at(length);
        rest = after;
        let folded = |r: i64| (r << 1 ^ r >> 63) as u64;
        let sum: u64 = part.iter().map(|&r| folded(r)).sum();
        let mean = sum / (length as u64).max(1);
        let k = (64 - mean.leading_zeros()) as i32 + rice.offset;
        let k = k.clamp(0, most) as u32;
        // No code should be thousands of bits long.
        let too_long = part.iter().any(|&r| folded(r) >> k > 2000);
        let width = part
            .iter()
            .map(|&r| 65 - (r ^ r >> 63).leading_zeros())
            .max();
        let width = width.filter(|_| part.iter().any(|&r| r != 0)).unwrap_or(0);
        if width < 32 && (too_long || rice.escape > 0 && n % rice.escape == 0) {
            w.u(most as u32 + 1, bits);
            w.u(width, 5);
            part.iter()
                .filter(|_| width > 0)
                .for_each(|&r| signed(w, r, width));
            continue;
        }
        w.u(k, bits);
        for &r in part {
            zeros(w, folded(r) >> k);
            w.u(1, 1);
            w.u((folded(r) & ((1 << k) - 1)) as u32, k);
        }
    }
}

impl Coding {
    /// One subframe of samples with `bits` bits.
    pub fn write(&self, w: &mut BitWriter, samples: &[i64], bits: u32, rice: &Rice) {
        let used = samples.iter().fold(0, |all, s| all | s);
        let wasted = if used == 0 { 0 } else { used.trailing_zeros() };
        let samples: Vec<i64> = samples.iter().map(|s| s >> wasted).collect();
        let width = bits - wasted;
        let mut header = |kind: u32| {
            w.u(kind << 1 | (wasted > 0) as u32, 8);
            if wasted > 0 {
                zeros(w, u64::from(wasted) - 1);
                w.u(1, 1);
            }
        };
        let (kind, coefs, shift) = match self {
            Coding::Constant if samples.iter().all(|&s| s == samples[0]) => {
                header(0);
                signed(w, samples[0], width);
                return;
            }
            Coding::Fixed(order) => (8 + *order as u32, FIXED[*order].to_vec(), 0),
            Coding::Linear { coefs, shift, .. } => (31 + coefs.len() as u32, coefs.clone(), *shift),
            _ => (1, Vec::new(), 0),
        };
        let order = coefs.len();
        let coded = (kind != 1 && samples.len() > order)
            .then(|| residuals(&samples, &coefs, shift))
            .flatten();
        let Some(coded) = coded else {
            header(1);
            samples.iter().for_each(|&s| signed(w, s, width));
            return;
        };
        header(kind);
        samples[..order].iter().for_each(|&s| signed(w, s, width));
        if let Coding::Linear { precision, .. } = self {
            w.u(precision - 1, 4);
            signed(w, shift.into(), 5);
            coefs.iter().for_each(|&c| signed(w, c, *precision));
        }
        write_residuals(w, rice, &coded, order);
    }
}

/// The header of a frame, and how its channels are stored.
#[derive(Clone, Debug)]
pub struct Frame {
    pub variable: bool,
    pub number: u64,
    pub sample_rate: u32,
    pub bits: u32,
    /// The channels bits: 8 to 10 are left-side, side-right and mid-side.
    pub stereo: Option<u32>,
    /// Writes the format even if a code of the header could stand for it.
    pub explicit: bool,
    pub codings: Vec<Coding>,
    pub rice: Rice,
}

fn crc(data: &[u8], polynomial: u32, bits: u32) -> u32 {
    let top = 1 << (bits - 1);
    data.iter().fold(0, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte) << (bits - 8), |crc: u32, _| {
            (crc << 1 ^ if crc & top != 0 { polynomial } else { 0 }) & (2 * top - 1)
        })
    })
}

pub fn finish(mut bytes: Vec<u8>) -> Vec<u8> {
    let sum = crc(&bytes, 0x8005, 16) as u16;
    bytes.extend(sum.to_be_bytes());
    bytes
}

fn number(out: &mut Vec<u8>, n: u64) {
    if n < 0x80 {
        out.push(n as u8);
        return;
    }
    let mut more = 1;
    while more < 6 && n >> (6 * more + 6 - more) != 0 {
        more += 1;
    }
    let marks = 0xff00u32 >> (more + 1);
    out.push(marks as u8 | (n >> (6 * more)) as u8);
    out.extend((0..more).rev().map(|i| 0x80 | (n >> (6 * i)) as u8 & 0x3f));
}

impl Frame {
    pub fn new(bits: u32, channels: usize) -> Frame {
        Frame {
            variable: false,
            number: 0,
            sample_rate: 44100,
            bits,
            stereo: None,
            explicit: false,
            codings: vec![Coding::Fixed(1); channels],
            rice: Rice {
                wide: bits > 16,
                partitions: 0,
                offset: 0,
                escape: 0,
            },
        }
    }

    /// The header of a frame of so many samples.
    pub fn header(&self, block: usize) -> Vec<u8> {
        let common = (8..16).find(|&v| 1 << v == block).or(match block {
            192 => Some(1),
            576 | 1152 | 2304 | 4608 => Some((block / 144).trailing_zeros()),
            _ => None,
        });
        let short = if block <= 256 { 6 } else { 7 };
        let block_bits = common.filter(|_| !self.explicit).unwrap_or(short);
        let rates = [
            0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
        ];
        let rate = self.sample_rate;
        let common = rates.iter().position(|&r| r == rate && r > 0);
        let rate_bits = match common {
            Some(code) if !self.explicit => code as u32,
            _ if rate % 1000 == 0 && rate <= 255_000 => 12,
            _ if rate <= 65535 => 13,
            _ if rate % 10 == 0 && rate <= 655_350 => 14,
            _ => 0,
        };
        let depth = match self.bits {
            8 => 1,
            12 => 2,
            16 => 4,
            20 => 5,
            24 => 6,
            32 => 7,
            _ => 0,
        };
        let channels = self.stereo.unwrap_or(self.codings.len() as u32 - 1);
        let mut out = vec![
            0xff,
            0xf8 | self.variable as u8,
            (block_bits << 4 | rate_bits) as u8,
            (channels << 4 | depth << 1) as u8,
        ];
        number(&mut out, self.number);
        match block_bits {
            6 => out.push((block - 1) as u8),
            7 => out.extend((block as u32 - 1).to_be_bytes()[2..].to_vec()),
            _ => {}
        }
        match rate_bits {
            12 => out.push((rate / 1000) as u8),
            13 => out.extend((rate as u16).to_be_bytes()),
            14 => out.extend((rate / 10).to_be_bytes()[2..].to_vec()),
            _ => {}
        }
        out.push(crc(&out, 0x07, 8) as u8);
        out
    }

    /// The whole frame of interleaved samples.
    pub fn write(&self, samples: &[i32]) -> Vec<u8> {
        let count = self.codings.len();
        let of = |c: usize| samples.iter().skip(c).step_by(count).map(|&s| i64::from(s));
        let mut channels: Vec<Vec<i64>> = (0..count).map(|c| of(c).collect()).collect();
        let mut bits = vec![self.bits; count];
        if let Some(stereo) = self.stereo {
            let side: Vec<i64> = of(0).zip(of(1)).map(|(l, r)| l - r).collect();
            match stereo {
                8 => channels[1] = side,
                9 => channels[0] = side,
                _ => {
                    channels[0] = of(0).zip(of(1)).map(|(l, r)| (l + r) >> 1).collect();
                    channels[1] = side;
                }
            }
            bits[(stereo != 9) as usize] += 1;
        }
        let mut w = BitWriter::new();
        for ((coding, channel), bits) in self.codings.iter().zip(&channels).zip(bits) {
            coding.write(&mut w, channel, bits, &self.rice);
        }
        let header = self.header(samples.len() / count);
        finish([header, w.into_bytes()].concat())
    }
}

/// STREAMINFO of 34 bytes.
pub fn stream_info(
    blocks: (u16, u16),
    sample_rate: u32,
    channels: usize,
    bits: u32,
    total: u64,
    md5: [u8; 16],
) -> Vec<u8> {
    let mut out = [blocks.0.to_be_bytes(), blocks.1.to_be_bytes()].concat();
    out.extend([0; 6]);
    let packed = u64::from(sample_rate) << 44
        | (channels as u64 - 1) << 41
        | (u64::from(bits) - 1) << 36
        | total;
    out.extend(packed.to_be_bytes());
    out.extend(md5);
    out
}

pub fn block(kind: u8, last: bool, contents: &[u8]) -> Vec<u8> {
    let mut out = (contents.len() as u32).to_be_bytes().to_vec();
    out[0] = kind | if last { 0x80 } else { 0 };
    out.extend(contents);
    out
}

pub fn seek_table(points: &[(u64, u64)]) -> Vec<u8> {
    let point = |&(sample, offset): &(u64, u64)| {
        [&sample.to_be_bytes()[..], &offset.to_be_bytes(), &[0, 0]].concat()
    };
    points.iter().flat_map(point).collect()
}
