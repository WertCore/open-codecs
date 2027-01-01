//! Writes packets with any header and any residuals, and puts them in a CAF
//! file, so that tests do not depend on what an encoder happens to choose.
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
        (((self.next() >> 32) * n as u64) >> 32) as u32
    }

    /// A signed number of up to `bits` bits, small ones as likely as large.
    pub fn residual(&mut self, bits: u32) -> i32 {
        let used = self.below(bits + 1);
        if used == 0 {
            return 0;
        }
        (self.next() as i64 >> (64 - used)) as i32
    }
}

#[derive(Clone, Debug)]
pub struct Cookie {
    pub frame_length: u32,
    pub version: u8,
    pub bit_depth: u8,
    pub pb: u8,
    pub mb: u8,
    pub kb: u8,
    pub channels: u8,
    pub sample_rate: u32,
}

impl Cookie {
    pub fn new(bit_depth: u8, channels: u8) -> Cookie {
        Cookie {
            frame_length: 4096,
            version: 0,
            bit_depth,
            pb: 40,
            mb: 10,
            kb: 14,
            channels,
            sample_rate: 44100,
        }
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = self.frame_length.to_be_bytes().to_vec();
        out.extend([
            self.version,
            self.bit_depth,
            self.pb,
            self.mb,
            self.kb,
            self.channels,
            0,
            255,
        ]);
        out.extend([0; 8]);
        out.extend(self.sample_rate.to_be_bytes());
        out
    }
}

/// One channel of a compressed element.
#[derive(Clone, Debug, Default)]
pub struct Channel {
    pub mode: u32,
    pub shift: u32,
    pub rice_modifier: u32,
    pub coefs: Vec<i16>,
    pub residuals: Vec<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct Element {
    pub tag: u32,
    pub low_bytes: u32,
    pub mix_shift: u32,
    pub mix_weight: u32,
    pub channels: Vec<Channel>,
    /// The bytes shifted off, sample by sample.
    pub low: Vec<u32>,
}

pub fn write_verbatim(w: &mut BitWriter, tag: u32, bits: u32, width: usize, samples: &[i32]) {
    write_narrow(w, tag, bits, 0, width, samples);
}

/// Verbatim samples of `bits` bits in an element that says `low_bytes`.
pub fn write_narrow(
    w: &mut BitWriter,
    tag: u32,
    bits: u32,
    low_bytes: u32,
    width: usize,
    samples: &[i32],
) {
    let mask = (((1u64 << bits) - 1) & 0xffff_ffff) as u32;
    w.u(tag, 3);
    w.u(0, 16);
    w.u(0b1001 | low_bytes << 1, 4);
    w.u((samples.len() / width) as u32, 32);
    for &s in samples {
        w.u(s as u32 & mask, bits);
    }
}

impl Element {
    pub fn write(&self, w: &mut BitWriter, cookie: &Cookie) {
        let count = self.channels[0].residuals.len();
        let sample_bits =
            cookie.bit_depth as u32 + self.channels.len() as u32 - 1 - 8 * self.low_bytes;
        w.u(self.tag, 3);
        w.u(0, 16);
        w.u(1, 1);
        w.u(self.low_bytes, 2);
        w.u(0, 1);
        w.u(count as u32, 32);
        w.u(self.mix_shift, 8);
        w.u(self.mix_weight, 8);
        for c in &self.channels {
            w.u(c.mode, 4);
            w.u(c.shift, 4);
            w.u(c.rice_modifier, 3);
            w.u(c.coefs.len() as u32, 5);
            for &coef in &c.coefs {
                w.u(coef as u16 as u32, 16);
            }
        }
        for &low in &self.low {
            w.u(low, 8 * self.low_bytes);
        }
        for c in &self.channels {
            write_residuals(w, cookie, c, sample_bits);
        }
    }
}

fn write_code(w: &mut BitWriter, value: u64, k: u32, unit: u64, escape_bits: u32) {
    let (ones, rest) = match unit {
        0 => (value, 0),
        _ => (value / unit, value % unit),
    };
    if ones > 8 {
        w.u(0x1ff, 9);
        w.u((value >> 32) as u32, escape_bits.saturating_sub(32));
        w.u(value as u32, escape_bits.min(32));
        return;
    }
    w.u(((1 << ones) - 1) << 1, ones as u32 + 1);
    if rest > 0 {
        w.u(rest as u32 + 1, k);
    } else if k > 0 {
        w.u(0, k - 1);
    }
}

fn write_residuals(w: &mut BitWriter, cookie: &Cookie, c: &Channel, bits: u32) {
    let mult = cookie.pb as u64 * c.rice_modifier as u64 / 4;
    let limit = cookie.kb as u32;
    let unit = |k: u32| (1u64 << k.min(limit)) - 1;
    let mut history = cookie.mb as u64;
    let mut after_run = 0;
    let mut i = 0;
    while i < c.residuals.len() {
        let r = c.residuals[i];
        let code = if r < 0 { !(r << 1) } else { r << 1 } as u64;
        let k = (63 - ((history >> 9) + 3).leading_zeros()).min(limit);
        write_code(w, code - after_run, k, unit(k), bits);
        after_run = 0;
        i += 1;
        if code > 0xffff {
            history = 0xffff;
            continue;
        }
        // In 32 bits, like CoreAudio.
        let kept = history as u32 - ((history * mult) as u32 >> 9);
        history = kept.wrapping_add((code * mult) as u32) as u64;
        if history < 128 && i < c.residuals.len() {
            let left = c.residuals[i..].iter().take(0xffff);
            let run = left.take_while(|&&r| r == 0).count();
            let log = match history {
                0 => -1,
                h => 63 - h.leading_zeros() as i32,
            };
            let k = (7 - log) as u32 + (history as u32 + 16) / 64;
            write_code(w, run as u64, if limit == 0 { 0 } else { k }, unit(k), 16);
            i += run;
            history = 0;
            after_run = 1;
        }
    }
}

/// The residuals with which a predictor gives `samples` of `bits` bits, as the
/// format is described, in numbers that do not overflow.
pub fn predict(samples: &[i64], coefs: &[i16], shift: u32, bits: u32) -> Vec<i64> {
    let wrap = |x: i64| x << (64 - bits) >> (64 - bits);
    let order = coefs.len();
    let mut coefs: Vec<i64> = coefs.iter().map(|&c| c as i64).collect();
    let mut out = Vec::new();
    for (i, &sample) in samples.iter().enumerate() {
        if i <= order || order == 31 {
            out.push(wrap(sample - if i > 0 { samples[i - 1] } else { 0 }));
            continue;
        }
        if order == 0 {
            out.push(sample);
            continue;
        }
        let base = samples[i - order - 1];
        let ago = |j: usize| samples[i - 1 - j];
        let sum: i64 = (0..order).map(|j| coefs[j] * (ago(j) - base)).sum();
        let residual = wrap(sample - base - ((sum + (1 << shift >> 1)) >> shift));
        out.push(residual);
        let sign = residual.signum();
        let mut left = residual;
        for j in (0..order).rev() {
            if left * sign <= 0 {
                break;
            }
            let towards = (base - ago(j)).signum() * sign;
            coefs[j] -= towards;
            left -= ((base - ago(j)) * towards >> shift) * (order - j) as i64;
        }
    }
    out
}

pub fn finish(mut w: BitWriter) -> Vec<u8> {
    w.u(7, 3);
    w.into_bytes()
}

/// A CAF file with these packets, all of the cookie's length but the last.
pub fn caf(cookie: &Cookie, packets: &[Vec<u8>], frames: u64) -> Vec<u8> {
    let mut out = b"caff\0\x01\0\0".to_vec();
    let mut chunk = |id: &[u8; 4], body: &[u8]| {
        out.extend(id);
        out.extend((body.len() as u64).to_be_bytes());
        out.extend(body);
    };
    let mut desc = (cookie.sample_rate as f64).to_be_bytes().to_vec();
    desc.extend(b"alac");
    let flags = match cookie.bit_depth {
        16 => 1u32,
        20 => 2,
        24 => 3,
        _ => 4,
    };
    for v in [flags, 0, cookie.frame_length, cookie.channels as u32, 0] {
        desc.extend(v.to_be_bytes());
    }
    chunk(b"desc", &desc);
    chunk(b"kuki", &cookie.bytes());
    let mut pakt = (packets.len() as u64).to_be_bytes().to_vec();
    pakt.extend(frames.to_be_bytes());
    pakt.extend(0u32.to_be_bytes());
    let slots = packets.len() as u64 * cookie.frame_length as u64;
    pakt.extend((slots.saturating_sub(frames) as u32).to_be_bytes());
    let mut data = vec![0u8; 4];
    for packet in packets {
        for shift in [21, 14, 7, 0] {
            let part = packet.len() >> shift;
            if part > 0 || shift == 0 {
                pakt.push((part & 127) as u8 | if shift > 0 { 128 } else { 0 });
            }
        }
        data.extend(packet);
    }
    chunk(b"pakt", &pakt);
    chunk(b"data", &data);
    out
}
