//! The symbol decoder of section 8.2, arranged for speed.
//!
//! The specification keeps a 15-bit `SymbolValue` and pulls in the inverted
//! bits of the tile one renormalisation at a time. Here a 64-bit window holds
//! `SymbolValue` in its top 16 bits with the following inverted bits already
//! below it, so that renormalising is a shift and memory is read once every
//! six bytes or so. Past the end of the tile the specification reads zeros,
//! which are ones in the window.
//!
//! CDFs are stored inverted (`32768 - cdf`), as `read_symbol` uses them, and
//! without the final entry, which is always 32768. The adaptation counter is
//! the last lane. With that a CDF of up to 4, 8 or 16 symbols is one, one or
//! two vector registers and is searched and adapted without branches.

use std::ops::Deref;

use crate::error::{Error, Result};

/// A CDF for at most `M` symbols; see the module documentation.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Cdf<const M: usize>(pub [u16; M]);

const MIN_PROB: u32 = 4;

/// The state is small and can be copied: loops that read many symbols work on
/// a local copy, which the compiler keeps in registers.
#[derive(Clone, Copy)]
pub struct Msac<D> {
    data: D,
    /// Next byte of `data` to load.
    pos: usize,
    window: u64,
    range: u32,
    /// Bits of the window below the top 16 that hold tile data (or the ones
    /// that follow it).
    avail: i32,
    pub adapt: bool,
}

/// `4 * (n - 1 - i)` for lane `i` of a CDF of `n` symbols is a window of this
/// table that starts at `16 - n`.
#[cfg(target_arch = "aarch64")]
static MIN_PROBS: [u16; 32] = [
    60, 56, 52, 48, 44, 40, 36, 32, 28, 24, 20, 16, 12, 8, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0,
];

impl<D: Deref<Target = [u8]>> Msac<D> {
    pub fn new(data: D, adapt: bool) -> Result<Self> {
        if data.is_empty() {
            return Err(Error::UnexpectedEof);
        }
        // 15 bits of value; the 16th, on top, is the zero it can grow into.
        let mut msac = Msac {
            data,
            pos: 0,
            window: 0,
            range: 1 << 15,
            avail: -15,
            adapt,
        };
        msac.refill();
        Ok(msac)
    }

    /// Loads bytes below the `avail` bits still there.
    #[inline(always)]
    fn refill(&mut self) {
        // Bits free at the bottom of the window.
        let free = 48 - self.avail;
        if let Some(bytes) = self.data.get(self.pos..self.pos + 8) {
            let next = !u64::from_be_bytes(bytes.try_into().unwrap());
            let count = free >> 3;
            // `free` is at least 48 here and at most 63.
            self.window |= (next >> (64 - 8 * count)) << (free - 8 * count);
            self.pos += count as usize;
            self.avail += 8 * count;
        } else {
            // By value, as a reference would force the state into memory.
            let (bytes, bits) = last_bytes(&self.data, self.pos, free);
            self.window |= bits;
            self.pos += bytes;
            self.avail += 8 * bytes as i32;
        }
    }

    /// Takes `low` off the value and scales `range` back up to 16 bits.
    #[inline(always)]
    fn renorm(&mut self, low: u32, range: u32) {
        debug_assert!(range != 0 && range <= 0xffff);
        let shift = range.leading_zeros() - 16;
        self.window = (self.window - ((low as u64) << 48)) << shift;
        self.range = range << shift;
        self.avail -= shift as i32;
        if self.avail < 0 {
            self.refill();
        }
    }

    /// `read_bool()`: one bit with even odds.
    #[inline(always)]
    pub fn bit(&mut self) -> bool {
        let split = ((self.range >> 8) << 7) + MIN_PROB;
        let value = (self.window >> 48) as u32;
        let bit = value < split;
        let (low, range) = if bit {
            (0, split)
        } else {
            (split, self.range - split)
        };
        self.renorm(low, range);
        bit
    }

    /// `read_literal(n)`.
    #[inline(always)]
    pub fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |x, _| x << 1 | self.bit() as u32)
    }

    /// `read_symbol()` for two symbols.
    #[inline(always)]
    pub fn bool(&mut self, cdf: &mut Cdf<2>) -> bool {
        let [prob, count] = cdf.0;
        let split = (((self.range >> 8) * (prob as u32 >> 6)) >> 1) + MIN_PROB;
        let value = (self.window >> 48) as u32;
        let bit = value < split;
        let (low, range) = if bit {
            (0, split)
        } else {
            (split, self.range - split)
        };
        self.renorm(low, range);
        if self.adapt {
            let rate = 4 + (count > 15) as u32 + (count > 31) as u32;
            cdf.0 = [
                if bit {
                    prob + ((32768 - prob) >> rate)
                } else {
                    prob - (prob >> rate)
                },
                count + (count < 32) as u16,
            ];
        }
        bit
    }

    /// `read_symbol()` for `n` symbols, `3 <= n <= 4`.
    ///
    /// Each symbol needs the range that the one before it left, so what
    /// counts is the time to the new range. Three multiplications side by
    /// side in integer registers take less than going through vectors.
    /// The CDF is read and written as one word: a load that spans two recent
    /// stores would have to wait for both to reach the cache.
    #[inline(always)]
    pub fn symbol4(&mut self, cdf: &mut Cdf<4>, n: usize) -> usize {
        debug_assert!(n == 3 || n == 4);
        let r = self.range >> 8;
        let value = (self.window >> 48) as u32;
        let least = MIN_PROB * (n as u32 - 1);
        let [l0, l1, l2, l3] = cdf.0.map(u64::from);
        let word = l0 | l1 << 16 | l2 << 32 | l3 << 48;
        // Three symbols have no third entry, which makes the third split 0.
        let split =
            |lane: u32, least: u32| ((r * ((word >> (16 * lane + 6)) as u32 & 0x3ff)) >> 1) + least;
        let (s1, s2, s3) = (split(0, least), split(1, least - 4), split(2, least - 8));
        let symbol = (value < s1) as u32 + (value < s2) as u32 + (value < s3) as u32;
        // All bounds in one register, so that a shift selects. Selections
        // written as such end up as branches that are hard to predict.
        let [w1, w2, w3] = [s1, s2, s3].map(u64::from);
        let low = (w1 | w2 << 16 | w3 << 32) >> (16 * symbol);
        let high = (self.range as u64 | w1 << 16 | w2 << 32 | w3 << 48) >> (16 * symbol);
        let low = low as u32 & 0xffff;
        self.renorm(low, (high as u32 & 0xffff) - low);
        if self.adapt {
            let count = (word >> 48) as u32;
            let rate = 4 + (n > 3) as u32 + (count > 15) as u32 + (count > 31) as u32;
            // The next symbol often has the same CDF and waits for this. So
            // both ways an entry can go are worked out before the symbol is
            // known. Entries are at most 32768, and no lane carries into the
            // next. Mask `rate - 4` keeps shifted lanes apart.
            const LANES: u64 = 0x0001_0001_0001;
            const MASKS: [u64; 4] = [LANES * 0xfff, LANES * 0x7ff, LANES * 0x3ff, LANES * 0x1ff];
            let mask = MASKS[rate as usize & 3];
            let entries = word & (LANES * 0xffff);
            let count = ((count + (count < 32) as u32) as u64) << 48;
            let raised = (entries + (((LANES * 0x8000 - entries) >> rate) & mask)) | count;
            let lowered = (entries - ((entries >> rate) & mask)) | count;
            let up = !(!0u64 << (16 * symbol));
            let word = lowered ^ ((lowered ^ raised) & up);
            cdf.0 = [0, 16, 32, 48].map(|shift| (word >> shift) as u16);
        }
        symbol as usize
    }

    /// `read_symbol()` for `n` symbols, `n <= M`.
    #[inline(always)]
    pub fn symbol<const M: usize>(&mut self, cdf: &mut Cdf<M>, n: usize) -> usize {
        debug_assert!(n >= 2 && n <= M);
        // Splits from the second on; the first is the range itself.
        let mut splits = [0u16; 17];
        splits[0] = self.range as u16;
        let value = (self.window >> 48) as u16;
        #[cfg(target_arch = "aarch64")]
        let symbol = search(&cdf.0, self.range >> 8, value, n, &mut splits);
        #[cfg(not(target_arch = "aarch64"))]
        let symbol = search_plain(&cdf.0, self.range >> 8, value, n, &mut splits);
        let (high, low) = (splits[symbol & 15] as u32, splits[(symbol & 15) + 1] as u32);
        self.renorm(low, high - low);
        if self.adapt {
            let count = cdf.0[M - 1];
            let rate = 4 + (n > 3) as u32 + (count > 15) as u32 + (count > 31) as u32;
            adapt(&mut cdf.0, symbol, rate, count + (count < 32) as u16);
        }
        symbol
    }

    /// `NS(n)` with arithmetic coded bits.
    pub fn non_symmetric(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = 32 - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = self.literal(w - 1);
        if v < m {
            v
        } else {
            (v << 1) - m + self.literal(1)
        }
    }

    /// `decode_signed_subexp_with_ref_bool()` (section 5.11.58).
    pub fn signed_subexp(&mut self, low: i32, high: i32, k: u32, reference: i32) -> i32 {
        let max = high - low;
        let r = reference - low;
        let v = self.subexp(max as u32, k) as i32;
        let recenter = |r: i32, v: i32| {
            if v > 2 * r {
                v
            } else if v & 1 != 0 {
                r - ((v + 1) >> 1)
            } else {
                r + (v >> 1)
            }
        };
        let x = if r << 1 <= max {
            recenter(r, v)
        } else {
            max - 1 - recenter(max - 1 - r, v)
        };
        x + low
    }

    fn subexp(&mut self, symbols: u32, k: u32) -> u32 {
        let (mut i, mut mk) = (0, 0);
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32 << b2;
            if symbols <= mk + 3 * a {
                return self.non_symmetric(symbols - mk) + mk;
            }
            if !self.bit() {
                return self.literal(b2) + mk;
            }
            i += 1;
            mk += a;
        }
    }

    /// `exit_symbol()`: the tile must not have been overrun, and what follows
    /// the last symbol is a one bit and zeros.
    pub fn finish(self) -> Result<()> {
        let size = self.data.len() as i64 * 8;
        // Bits shifted into `SymbolValue` so far.
        let used = self.pos as i64 * 8 - self.avail as i64;
        let max_bits = size - used;
        if max_bits < -14 {
            return Err(Error::Invalid("symbol decoder overran the tile"));
        }
        let trailing = used.min(size) - 15.min(max_bits + 15);
        let bit = |pos: i64| self.data[pos as usize >> 3] >> (7 - (pos & 7)) & 1;
        if trailing >= 0 && trailing < size {
            if bit(trailing) != 1 {
                return Err(Error::Invalid("tile trailing bit is zero"));
            }
            let pos = trailing as usize;
            let rest = self.data[pos >> 3] & (0x7f >> (pos & 7));
            if rest != 0 || self.data[(pos >> 3) + 1..].iter().any(|&b| b != 0) {
                return Err(Error::Invalid("non-zero tile padding bit"));
            }
        }
        Ok(())
    }
}

/// The bytes from `pos` on, inverted, for a window that has `free` bits left at
/// the bottom, and how many they are. Past the end come zeros.
#[cold]
fn last_bytes(data: &[u8], pos: usize, mut free: i32) -> (usize, u64) {
    let (mut count, mut bits) = (0, 0);
    while free >= 8 {
        let byte = data.get(pos + count).copied().unwrap_or(0);
        free -= 8;
        bits |= (!byte as u64) << free;
        count += 1;
    }
    (count, bits)
}

/// Finds the symbol `value` falls in and writes the lower split of every
/// symbol up to it to `splits[1..]`.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn search_plain<const M: usize>(
    cdf: &[u16; M],
    range: u32,
    value: u16,
    n: usize,
    splits: &mut [u16; 17],
) -> usize {
    for i in 0..n - 1 {
        let split = (((range * (cdf[i] as u32 >> 6)) >> 1) + 4 * (n - 1 - i) as u32) as u16;
        splits[i + 1] = split;
        if value >= split {
            return i;
        }
    }
    splits[n] = 0;
    n - 1
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn search<const M: usize>(
    cdf: &[u16; M],
    range: u32,
    value: u16,
    n: usize,
    splits: &mut [u16; 17],
) -> usize {
    if M < 8 {
        return search_plain(cdf, range, value, n, splits);
    }
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of the aarch64 baseline. Loads and stores stay in
    // `cdf` (M is 8 or 16), in `splits` (M + 1 <= 17 lanes) and in
    // `MIN_PROBS` (16 - n + 16 <= 32 lanes).
    unsafe {
        let r = vdup_n_u16(range as u16);
        let v = vdupq_n_u16(value);
        let floor = MIN_PROBS.as_ptr().add(16 - n);
        let mut first = 0;
        loop {
            let p = vshrq_n_u16::<6>(vld1q_u16(cdf.as_ptr().add(first)));
            let lo = vmull_u16(vget_low_u16(p), r);
            let hi = vmull_high_u16(p, vcombine_u16(r, r));
            let split = vshrn_high_n_u32::<1>(vshrn_n_u32::<1>(lo), hi);
            let split = vaddq_u16(split, vld1q_u16(floor.add(first)));
            vst1q_u16(splits.as_mut_ptr().add(first + 1), split);
            let below = vmovn_u16(vcgeq_u16(v, split));
            let mut mask = vget_lane_u64::<0>(vreinterpret_u64_u8(below));
            if n <= first + 8 {
                mask |= 1 << (8 * (n - 1 - first));
            }
            if mask != 0 {
                splits[n] = 0;
                return first + (mask.trailing_zeros() >> 3) as usize;
            }
            first += 8;
        }
    }
}

/// `update_cdf()` on the inverted entries: those before the decoded symbol
/// move towards 32768, the others towards 0. Lanes past the last entry stay 0,
/// and the last one becomes `count`.
#[inline(always)]
fn adapt<const M: usize>(cdf: &mut [u16; M], symbol: usize, rate: u32, count: u16) {
    #[cfg(target_arch = "aarch64")]
    if M >= 8 {
        use std::arch::aarch64::*;
        static LANES: [u16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // SAFETY: NEON is part of the baseline; accesses stay in `cdf`, whose
        // length is 8 or 16 here, and in `LANES`.
        unsafe {
            let shift = vdupq_n_s16(-(rate as i16));
            let top = vdupq_n_u16(32768);
            let s = vdupq_n_u16(symbol as u16);
            for first in (0..M).step_by(8) {
                let p = vld1q_u16(cdf.as_ptr().add(first));
                let up = vcltq_u16(vld1q_u16(LANES.as_ptr().add(first)), s);
                let step = vshlq_u16(vbslq_u16(up, vsubq_u16(top, p), p), shift);
                let mut out = vbslq_u16(up, vaddq_u16(p, step), vsubq_u16(p, step));
                if first + 8 == M {
                    // One store for all lanes, see `symbol4`.
                    out = vsetq_lane_u16::<7>(count, out);
                }
                vst1q_u16(cdf.as_mut_ptr().add(first), out);
            }
        }
        return;
    }
    for (i, p) in cdf.iter_mut().enumerate() {
        *p = if i < symbol {
            *p + ((32768 - *p) >> rate)
        } else {
            *p - (*p >> rate)
        };
    }
    cdf[M - 1] = count;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::SymbolDecoder;

    fn random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Decodes the same random bytes with the transcription of section 8.2.
    #[test]
    fn matches_the_specified_process() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for round in 0..200 {
            let size = 1 + random(&mut seed) as usize % 400;
            let data: Vec<u8> = (0..size).map(|_| random(&mut seed) as u8).collect();
            let mut fast = Msac::new(&data[..], round % 5 != 0).unwrap();
            let mut slow = SymbolDecoder::new(&data).unwrap();
            slow.disable_cdf_update = !fast.adapt;
            // One CDF of each number of symbols.
            let mut plain: Vec<Vec<u16>> = (2..=16usize)
                .map(|n| {
                    let mut cdf: Vec<u16> = (1..n)
                        .map(|i| (32768 * i / n + random(&mut seed) as usize % 900) as u16)
                        .collect();
                    cdf.sort_unstable();
                    cdf.extend([32768, 0]);
                    cdf
                })
                .collect();
            let invert = |cdf: &[u16], out: &mut [u16]| {
                for (o, &c) in out.iter_mut().zip(&cdf[..cdf.len() - 2]) {
                    *o = 32768 - c;
                }
            };
            let mut two = Cdf([0; 2]);
            let (mut four, mut eight, mut wide) =
                ([Cdf([0; 4]); 5], [Cdf([0; 8]); 9], [Cdf([0; 16]); 17]);
            invert(&plain[0], &mut two.0);
            for n in 3..=16 {
                match n {
                    3..=4 => invert(&plain[n - 2], &mut four[n].0),
                    5..=8 => invert(&plain[n - 2], &mut eight[n].0),
                    _ => invert(&plain[n - 2], &mut wide[n].0),
                }
            }
            for step in 0..size * 6 {
                let n = 1 + random(&mut seed) as usize % 16;
                let got = match n {
                    1 => fast.bit() as usize,
                    2 => fast.bool(&mut two) as usize,
                    3..=4 if step % 2 == 0 => fast.symbol4(&mut four[n], n),
                    3..=4 => fast.symbol(&mut four[n], n),
                    5..=8 => fast.symbol(&mut eight[n], n),
                    _ => fast.symbol(&mut wide[n], n),
                };
                let want = match n {
                    1 => slow.read_bool(),
                    _ => slow.read_symbol(&mut plain[n - 2]),
                } as usize;
                assert_eq!(got, want, "round {round} step {step} n {n}");
                if step % 7 == 0 {
                    let n = 1 + (random(&mut seed) >> 8) as u32 % 300;
                    assert_eq!(fast.non_symmetric(n), slow.read_ns(n));
                    let k = (random(&mut seed) >> 8) as u32 % 5;
                    let (low, high) = (
                        -(random(&mut seed) as i32 & 63),
                        1 + (random(&mut seed) as i32 & 63),
                    );
                    let reference = low + (random(&mut seed) % 1000) as i32 * (high - low) / 1000;
                    let reference = reference.clamp(low, high - 1);
                    assert_eq!(
                        fast.signed_subexp(low, high, k, reference),
                        slow.decode_signed_subexp_with_ref_bool(low, high, k, reference)
                    );
                }
            }
            assert_eq!(fast.finish().is_ok(), slow.exit_symbol().is_ok());
        }
    }
}
