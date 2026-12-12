//! Coefficient decoding: DC/AC VLC decoding, dequantisation and
//! reconstruction, derived from the Apple ProRes frame format by
//! black-box probing of oracle (`prores_ks` / `prores` decoder)
//! streams — never from any reference source.
//!
//! Format summary (per slice, per plane segment in Y, Cb, Cr
//! (, alpha) order; alpha segments are rejected by name — see
//! below):
//!
//! - Slice header: byte 0 (bit 6 = alpha-slice flag; bits 5..3
//!   give the first-DC Exp-Golomb order as `clamp((byte>>3)-1,
//!   0, 5)`), byte 1 (quantiser scale for dequantisation), then
//!   big-endian `u16` segment lengths lenY, lenCb (, lenCr for
//!   alpha slices). Non-alpha slices carry their Cr segment as
//!   the remainder of the slice.
//! - DC section (one value per block, cumulative prediction):
//!   first DC is a signed Exp-Golomb of the slice order above;
//!   the first difference is signed Exp-Golomb order 3; later
//!   differences are signed Exp-Golomb order 0 / 1 / 3 for
//!   `|previous difference|` 0 / 1 / >=3, and a dedicated
//!   unary+trail+sign code for magnitude 2 (derived by crafted
//!   oracle probes enumerating every short codeword per
//!   previous-difference value). The decoded difference sign is
//!   inverted when the previous difference was negative.
//! - AC section: a flattened scan-major sequence over
//!   `63 * nblocks` positions (scan positions 1..=63 per the
//!   scan-order table below, blocks in coding order within each
//!   scan). Each code is a run of skipped zero coefficients
//!   followed by a level:
//!   - Run: Exp-Golomb order selected by the previous code's
//!     run length (derived by crafted oracle probes over the
//!     full prevrun x gap grid): first code order 0; previous
//!     run 0-1 -> order -2 (zeros-unary with a truncated
//!     suffix: reads `z` zeros and a terminator, then
//!     `max(z-2, 0)` suffix bits); 2-3 -> order -1; 4 -> order
//!     0; 5-8 -> order 0 with an extra bit read when the value
//!     is 0 (run = extra bit, else value+1); 9-14 -> order 1;
//!     >=15 -> order 2. A run that reaches the end of the
//!     flattened sequence terminates the section. Truncated
//!     segments (EOF inside a run or level), nonzero bits after
//!     a terminating run, and >= 8 excess bits after the
//!     terminating run are hard errors. Termination rules
//!     probed against the oracle decoder: a segment may also
//!     end at a code boundary (byte-aligned, or with only zero
//!     padding bits of any length after the last code) without
//!     a terminating run — the encoder stops after the last
//!     nonzero coefficient — and extra zero bytes are accepted
//!     with identical pixels; a segment ending exactly at a
//!     byte boundary after the DC section (no AC codes) is
//!     valid. (Known residual divergence on mutated streams
//!     only: the oracle decoder reads past the segment end as
//!     zeros and can decode a spurious coefficient from bits
//!     inserted at the very end of a segment; such mutations
//!     are rejected here as truncated instead.)
//!   - Level: a magnitude code selected by `|previous
//!     coefficient|`, plus one sign bit (0 = positive), except
//!     the `|prev| == 3` table whose sign is the last bit of its
//!     suffix field. Magnitude tables:
//!     `|prev|` 0 or 2: Exp-Golomb order -1 for `mag-1`;
//!     1: unary prefix `z` with `mag = z+1` for `z <= 2`, else
//!     `mag = (1<<(z-1)) + read(z-1 bits)`;
//!     3: unary `z`; for `z <= 1`, `mag = z+1` with a separate
//!     sign bit, else a `z-1`-bit field `t` with
//!     `mag = (1<<(z-2)) + 2 + (t>>1)` and sign `t&1`;
//!     4: Exp-Golomb order 0 for `mag-1`;
//!     5..=8: order 1; >= 9: order 2.
//! - Dequantisation (fused): the IDCT input is the full
//!   product `x = coeff * matrix[v*8+u] * byte1` wrapped to
//!   signed 16-bit [-32768, 32767], with no >>2 rounding
//!   (matrices in raster order), where (u, v) is the scan
//!   position's frequency coordinate from the scan-order table.
//!   Verified by a 420-point crafted DC grid (fused fits
//!   420/420; a rounded-F input fits 393/420) and by exact
//!   (0,1)/(1,0) singles with x not divisible by 4.
//! - Reconstruction: separable spec-structured integer inverse
//!   DCT (Cb=15 constants, per-pass rounding stages, pass 1
//!   shared with per-format constants, format-specific pass 2;
//!   identified by black-box oracle probing — exact on
//!   single-coefficient patterns, solids, the DC grid and all
//!   crafted discriminators; a small residual of ±1 errors
//!   remains on dense multi-coefficient blocks, see lib.rs).
//!   The 4:4:4 path produces 12-bit dev values and converts to
//!   10-bit output with a 2x2 ordered dither [[1,2],[3,0]]
//!   indexed [y%2][x%2] (verified by DC checkerboard patterns),
//!   then profile-dependent output saturation ([4,1019] 4:2:2,
//!   [1,1023] 4:4:4).
//! - Scan order (empirically derived from oracle streams; not
//!   plain Morton): the DC block (u<4, v<4) scans in Morton
//!   order (scans 0-15); the (u>=4, v<4) block scans in
//!   diagonal zigzag order (scans 16-31); all remaining
//!   positions (v>=4) scan in one merged global diagonal
//!   zigzag order by u+v (scans 32-63, u descending on odd
//!   diagonals, ascending on even).
//!
//! Named rejections in [`decode_frame`]: frame version > 1;
//! alpha planes (the alpha segment coding is not implemented);
//! frames without embedded matrices, and frames whose byte 27
//! selects profile-default matrices (byte 27 low bits 0/1 —
//! profile-default matrices are not implemented); slice-table
//! header byte whose top five bits are not 8; slice resolutions
//! other than height 1 with width 1/2/4/8 macroblocks.

use crate::error::{Error, Result};
use crate::header::{parse_frame, Chroma, FrameHeader};

/// A decoded ProRes picture.
#[derive(Clone, Debug)]
pub struct DecodedFrame {
    pub header: FrameHeader,
    /// Planar 16-bit samples in Y, Cb, Cr order (alpha frames are
    /// rejected by name), 10-bit samples in the low bits.
    pub planes: Vec<Vec<u16>>,
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    /// True when every remaining bit is zero. Scans only until
    /// the first 1 bit, so the per-code cost is tiny on dense
    /// segments.
    fn remaining_all_zero(&self) -> bool {
        let mut p = self.pos;
        let end = self.data.len() * 8;
        while p < end {
            let byte = self.data[p / 8];
            let mask = 0xFFu8 >> (p % 8);
            if byte & mask != 0 {
                return false;
            }
            p = (p / 8 + 1) * 8;
        }
        true
    }

    fn read_bit(&mut self) -> Result<u32> {
        if self.pos >= self.data.len() * 8 {
            return Err(Error::UnexpectedEof);
        }
        let byte = self.data[self.pos / 8];
        let bit = (byte >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Ok(bit as u32)
    }

    fn read_bits(&mut self, n: usize) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    /// Count leading zero bits up to and including the terminator.
    fn leading_zeros(&mut self) -> Result<usize> {
        let mut z = 0usize;
        loop {
            if self.read_bit()? == 1 {
                return Ok(z);
            }
            z += 1;
            if z > 24 {
                return Err(Error::Decode(
                    "Exp-Golomb prefix too long".to_string(),
                ));
            }
        }
    }

    /// Exp-Golomb code of order `k` (k >= 0).
    fn ue(&mut self, k: usize) -> Result<i64> {
        let z = self.leading_zeros()?;
        if z + k > 24 {
            return Err(Error::Decode(
                "Exp-Golomb code too large".to_string(),
            ));
        }
        let suf = self.read_bits(z + k)? as i64;
        Ok((1i64 << (z + k)) - (1i64 << k) + suf)
    }

    /// Exp-Golomb order -1 codeNum (suffix length z-1 for z >= 1).
    fn ue_neg1(&mut self) -> Result<i64> {
        let z = self.leading_zeros()?;
        if z == 0 {
            return Ok(0);
        }
        if z > 24 {
            return Err(Error::Decode(
                "Exp-Golomb code too large".to_string(),
            ));
        }
        let suf = if z > 1 {
            self.read_bits(z - 1)? as i64
        } else {
            0
        };
        Ok((1i64 << (z - 1)) + suf)
    }

    /// Exp-Golomb order -2 codeNum (suffix length z-2 for z >= 2;
    /// ranges 0 | 1 | 2 | 3-4 | 5-8 | 9-16 ...).
    fn ue_neg2(&mut self) -> Result<i64> {
        let z = self.leading_zeros()?;
        match z {
            0 => Ok(0),
            1 => Ok(1),
            2 => Ok(2),
            _ => {
                if z > 24 {
                    return Err(Error::Decode(
                        "Exp-Golomb code too large".to_string(),
                    ));
                }
                let suf = self.read_bits(z - 2)? as i64;
                Ok((1i64 << (z - 2)) + 1 + suf)
            }
        }
    }

    /// Run code used after a previous run of 5..=8 (derived by
    /// crafted oracle probes): Exp-Golomb order 0; if the value
    /// is 0, read one extra bit as the run (0 or 1), otherwise
    /// the run is the value plus one.
    fn ue_run_fam(&mut self) -> Result<i64> {
        let v = self.ue(0)?;
        if v == 0 {
            Ok(self.read_bit()? as i64)
        } else {
            Ok(v + 1)
        }
    }

    fn unary_zeros(&mut self) -> Result<usize> {
        self.leading_zeros()
    }
}

fn se_map(code_num: i64) -> i64 {
    if code_num == 0 {
        0
    } else if code_num % 2 == 1 {
        -((code_num + 1) / 2)
    } else {
        code_num / 2
    }
}

fn read_sign(br: &mut BitReader) -> Result<i64> {
    Ok(if br.read_bit()? == 1 { -1 } else { 1 })
}

/// Decode one AC level given the previous coefficient value.
fn decode_level(br: &mut BitReader, prev: i64) -> Result<i64> {
    let ap = prev.unsigned_abs();
    let mag: i64 = match ap {
        0 | 2 => br.ue_neg1()? + 1,
        1 => {
            let z = br.unary_zeros()?;
            if z <= 2 {
                z as i64 + 1
            } else {
                let size = z - 1;
                if size > 24 {
                    return Err(Error::Decode("AC magnitude too large".to_string()));
                }
                (1i64 << size) + br.read_bits(size)? as i64
            }
        }
        3 => {
            let z = br.unary_zeros()?;
            if z <= 1 {
                let mag = z as i64 + 1;
                return Ok(mag * read_sign(br)?);
            }
            if z > 24 {
                return Err(Error::Decode("AC magnitude too large".to_string()));
            }
            let t = br.read_bits(z - 1)? as i64;
            let mag = (1i64 << (z - 2)) + 2 + (t >> 1);
            return Ok(if t & 1 == 1 { -mag } else { mag });
        }
        4 => br.ue(0)? + 1,
        5..=8 => br.ue(1)? + 1,
        _ => br.ue(2)? + 1,
    };
    Ok(mag * read_sign(br)?)
}

const fn morton_uv(m: usize) -> (usize, usize) {
    let mut u = 0usize;
    let mut v = 0usize;
    let mut i = 0;
    while i < 3 {
        u |= ((m >> (2 * i)) & 1) << i;
        v |= ((m >> (2 * i + 1)) & 1) << i;
        i += 1;
    }
    (u, v)
}

/// AC scan order: index 0 is DC (0,0); indices 1..=15 are the
/// remaining (u<4, v<4) positions in Morton order; indices
/// 16..=31 are the (u>=4, v<4) block in diagonal zigzag order
/// (by du+dv ascending, du descending on odd diagonals,
/// ascending on even); indices 32..=63 are all (v>=4) positions
/// in global diagonal zigzag order (by u+v ascending, u
/// descending on odd diagonals, ascending on even). Derived by
/// matching oracle-decoded coefficients per scan for every
/// scan position 1..=63.
const SCAN_ORDER: [(u8, u8); 64] = {
    let mut order = [(0u8, 0u8); 64];
    let mut i = 1usize;
    while i < 16 {
        let (u, v) = morton_uv(i);
        order[i] = (u as u8, v as u8);
        i += 1;
    }
    // Block (u>=4, v<4) at indices 16..=31.
    {
        let bu = 4u8;
        let bv = 0u8;
        let mut pos = 0usize;
        let mut s = 0usize;
        while s < 7 {
            let du_min = if s > 3 { s - 3 } else { 0 };
            let du_max = if s < 4 { s } else { 3 };
            if s % 2 == 1 {
                let mut du = du_max + 1;
                while du > du_min {
                    du -= 1;
                    order[16 + pos] = (bu + du as u8, bv + (s - du) as u8);
                    pos += 1;
                }
            } else {
                let mut du = du_min;
                while du <= du_max {
                    order[16 + pos] = (bu + du as u8, bv + (s - du) as u8);
                    pos += 1;
                    du += 1;
                }
            }
            s += 1;
        }
    }
    // Lower half (v>=4) at indices 32..=63, global diagonals.
    {
        let mut pos = 32usize;
        let mut s = 4usize;
        while s <= 14 {
            let u_min = if s > 7 { s - 7 } else { 0 };
            let u_max = if s >= 4 && s - 4 < 7 { s - 4 } else { 7 };
            if s % 2 == 1 {
                let mut u = u_max + 1;
                while u > u_min {
                    u -= 1;
                    order[pos] = (u as u8, (s - u) as u8);
                    pos += 1;
                }
            } else {
                let mut u = u_min;
                while u <= u_max {
                    order[pos] = (u as u8, (s - u) as u8);
                    pos += 1;
                    u += 1;
                }
            }
            s += 1;
        }
    }
    order
};

/// Read one AC run code; the Exp-Golomb order is selected by
/// the previous code's run length (see module docs).
fn read_run(br: &mut BitReader, prevrun: Option<i64>) -> Result<i64> {
    match prevrun {
        None => br.ue(0),
        Some(pr) if pr >= 15 => br.ue(2),
        Some(pr) if pr >= 9 => br.ue(1),
        Some(pr) if pr >= 5 => br.ue_run_fam(),
        Some(pr) if pr >= 4 => br.ue(0),
        Some(pr) if pr >= 2 => br.ue_neg1(),
        _ => br.ue_neg2(),
    }
}

/// Decode one plane segment into per-block coefficient arrays
/// (Morton order, index 0 = DC).
fn decode_segment(
    seg: &[u8],
    nblocks: usize,
    dcabs_order: usize,
) -> Result<Vec<[i64; 64]>> {
    let mut br = BitReader::new(seg);
    let mut coeffs = vec![[0i64; 64]; nblocks];
    if nblocks == 0 {
        return Ok(coeffs);
    }
    // DC section.
    let first = se_map(br.ue(dcabs_order)?);
    coeffs[0][0] = first;
    let mut prevdiff: i64 = 0;
    for i in 1..nblocks {
        // DC difference coding by previous-difference magnitude
        // (derived by crafted oracle probes, see module docs):
        // first difference: Exp-Golomb order 3 signed;
        // |prevdiff| 0: order 0; 1: order 1; >=3: order 3;
        // 2: [unary z][trail max(1,z) bits][sign] with
        // mag = (z==0 ? 0 : 1<<z) + trail + signbit.
        // The decoded sign is inverted when prevdiff < 0.
        let mut diff = if i == 1 {
            se_map(br.ue(3)?)
        } else {
            match prevdiff.unsigned_abs() {
                0 => se_map(br.ue(0)?),
                1 => se_map(br.ue(1)?),
                2 => {
                    let z = br.unary_zeros()?;
                    let tl = z.max(1);
                    if tl > 24 || z > 24 {
                        return Err(Error::Decode(
                            "DC difference code too large".to_string(),
                        ));
                    }
                    let trail = br.read_bits(tl)? as i64;
                    let signbit = br.read_bit()? as i64;
                    let base: i64 = if z == 0 { 0 } else { 1i64 << z };
                    let mag = base + trail + signbit;
                    if signbit == 1 { -mag } else { mag }
                }
                _ => se_map(br.ue(3)?),
            }
        };
        if i > 1 && prevdiff < 0 {
            diff = -diff;
        }
        coeffs[i][0] = coeffs[i - 1][0] + diff;
        prevdiff = diff;
    }
    // AC section.
    let total = 63 * nblocks;
    let mut idx: i64 = 0;
    let mut prev: i64 = 0;
    let mut prevrun: Option<i64> = None;
    let mut ended_by_eob = false;
    while (idx as usize) < total {
        if br.remaining() == 0 {
            // Segment ends exactly after the DC section (or after a
            // code ending on a byte boundary): clean termination
            // only when no AC code is half-read (we are at a code
            // boundary here).
            break;
        }
        if br.remaining_all_zero() {
            // All remaining bits are zero padding (any length):
            // clean end. Every run code contains a terminating
            // 1 bit, so a zero tail cannot contain a code. The
            // oracle decoder likewise ends cleanly here (probed:
            // extra zero bytes appended to a segment are
            // accepted with identical pixels). A nonzero tail
            // with < 8 bits is decoded normally below (complete
            // final code, terminating run, or EOF error).
            br.pos = br.data.len() * 8;
            break;
        }
        let run = read_run(&mut br, prevrun).map_err(|e| match e {
            Error::UnexpectedEof => {
                Error::Decode("truncated AC segment (EOF in run code)".to_string())
            }
            other => other,
        })?;
        idx += run;
        if idx as usize >= total {
            ended_by_eob = true;
            break;
        }
        let coeff = decode_level(&mut br, prev).map_err(|e| match e {
            Error::UnexpectedEof => {
                Error::Decode("truncated AC segment (EOF in level code)".to_string())
            }
            other => other,
        })?;
        let scan = (idx as usize) / nblocks + 1;
        let blk = (idx as usize) % nblocks;
        if scan < 64 {
            coeffs[blk][scan] = coeff;
        }
        prev = coeff;
        prevrun = Some(run);
        idx += 1;
    }
    if ended_by_eob && (br.remaining() >= 8 || !br.remaining_all_zero()) {
        // After a terminating run only zero byte-alignment
        // padding (< 8 bits) may remain (probed: a nonzero extra
        // byte after the terminating run is rejected by the
        // oracle decoder; a whole extra byte or more is excess
        // either way). Hard error.
        return Err(Error::Decode(format!(
            "excess bytes in segment after terminating run ({} bits left)",
            br.remaining()
        )));
    }
    Ok(coeffs)
}

/// Rounding modes for fixed-point descales in the spec IDCT
/// stages below (identified by black-box oracle probing).
#[derive(Clone, Copy, PartialEq)]
enum DsMode {
    /// (v + 2^(sh-1)) >> sh
    Half,
    /// (v + 2^(sh-1) - 1) >> sh
    HalfMinus1,
    /// v >> sh (arithmetic, toward -inf)
    Floor,
    /// round half away from zero
    Away,
    /// -((-v) >> sh)
    Ceil,
}

fn ds(v: i64, sh: u32, mode: DsMode) -> i64 {
    if sh == 0 {
        return v;
    }
    match mode {
        DsMode::Half => (v + (1i64 << (sh - 1))) >> sh,
        DsMode::HalfMinus1 => (v + (1i64 << (sh - 1)) - 1) >> sh,
        DsMode::Floor => v >> sh,
        DsMode::Away => {
            let a = (v.abs() + (1i64 << (sh - 1))) >> sh;
            if v < 0 { -a } else { a }
        }
        DsMode::Ceil => -((-v) >> sh),
    }
}

/// Spec integer IDCT path 1 (shared structure for both formats;
/// identified by black-box probing, review 6314968029 §2 plus
/// round-16 fused-dequant probes): Cb=15 constants (E truncated,
/// A/B rounded, sqrt(2) sum-then-descale >>11 ceil), even direct
/// with descale-after-sum >>2 away (retained exp 13), odd
/// rotations undescaled, align odd parts to exp 13 (>>2 / >>6,
/// half-1), then the tmp descale >>15 half (both formats, on
/// the fused dequant input). Per-format constant adjustments
/// identified on the 4:4:4 path: A high 27245 for 4:2:2 (27246
/// else), B high 32139 for 4:4:4 (32138 else), sqrt(2) constants
/// (46341, 46340) for 4:4:4 ((46341, 46341) else). The 4:2:2
/// adjustments were probed separately (10-bit singles identical
/// either way; dense streams prefer the plain 4:2:2 constants).
/// Input/outputs in `i64` (no overflow for any wrapped input).
fn idct_pass1(x: &[i64; 8], profile4444: bool) -> [i64; 8] {
    let a_hi: i64 = if profile4444 { 27246 } else { 27245 };
    let b_hi: i64 = if profile4444 { 32139 } else { 32138 };
    let csq1: i64 = 46341;
    let csq3: i64 = if profile4444 { 46340 } else { 46341 };
    // Even part (pair sums P0=y0+y7, P2=y4+y3, P1=y2+y5, P3=y6+y1).
    let s0 = (x[0] + x[4]) << 13;
    let s1 = (x[0] - x[4]) << 13;
    let p = x[2] + x[6];
    let q = x[2] - x[6];
    let r1 = ds(p * 60547 + q * 25079, 2, DsMode::Away);
    let r2 = ds(p * 25079 - q * 60547, 2, DsMode::Away);
    let pp0 = 2 * s0 + r1;
    let pp2 = 2 * s0 - r1;
    let pp1 = 2 * s1 + r2;
    let pp3 = 2 * s1 - r2;
    // Odd part (pair differences D0=y0-y7, D2=y4-y3, D1=y2-y5, D3=y6-y1),
    // rotations at full precision (no descale).
    let (sa, da) = (x[1] + x[7], x[1] - x[7]);
    let a1 = sa * a_hi + da * 18205;
    let a2 = sa * 18205 - da * a_hi;
    let (sb, db) = (x[3] + x[5], x[3] - x[5]);
    let b1 = sb * b_hi + db * 6393;
    let b2 = sb * 6393 - db * b_hi;
    let dd0 = 2 * (a1 + b1);
    let dd2 = 2 * (a2 - b2);
    let m1 = a1 - b1;
    let m2 = a2 + b2;
    // sqrt(2) sum-then-descale >>11 ceil (retained exp 19), with
    // per-output constants csq1 (for D1) and csq3 (for D3).
    let dd1 = ds((m1 + m2) * csq1, 11, DsMode::Ceil);
    let dd3 = ds((m2 - m1) * csq3, 11, DsMode::Ceil);
    // Align odd parts to exp 13 (half-1): D0/D2 >>2, D1/D3 >>6.
    let dd0 = ds(dd0, 2, DsMode::HalfMinus1);
    let dd2 = ds(dd2, 2, DsMode::HalfMinus1);
    let dd1 = ds(dd1, 6, DsMode::HalfMinus1);
    let dd3 = ds(dd3, 6, DsMode::HalfMinus1);
    let y = [
        pp0 + dd0,  // y0
        pp3 - dd3,  // y1
        pp1 + dd1,  // y2
        pp2 - dd2,  // y3
        pp2 + dd2,  // y4
        pp1 - dd1,  // y5
        pp3 + dd3,  // y6
        pp0 - dd0,  // y7
    ];
    // Tmp descale >>15 half (both formats, fused input units).
    y.map(|v| ds(v, 15, DsMode::Half))
}

/// Spec IDCT path 2 for 4:4:4 profiles (12-bit): derived even
/// (descale-at-combine >>14 away), odd rotations undescaled
/// (A constants adjusted to (27245, 18206), sqrt(2)=46342),
/// Db_m=1 floor, sqrt(2) per-product >>14 half, align >>15
/// away, final descale >>3 half-1. Returns dev12 values.
fn idct_pass2_4444(x: &[i64; 8]) -> [i64; 8] {
    // Even derived form (retained exp 0).
    let tmp0 = (x[0] + x[4]) << 15;
    let tmp1 = (x[0] - x[4]) << 15;
    let z1 = (x[2] + x[6]) * 17734;
    let z2 = (x[2] - x[6]) * 17734;
    let pp0 = ds(tmp0 + z1 + x[2] * 25080, 14, DsMode::Away);
    let pp1 = ds(tmp1 - z2 + x[6] * 25080, 14, DsMode::Away);
    let pp2 = ds(tmp0 - z1 - x[2] * 25080, 14, DsMode::Away);
    let pp3 = ds(tmp1 + z2 - x[6] * 25080, 14, DsMode::Away);
    // Odd rotations (undescaled), A=(27245,18206), B=(32138,6393).
    let (sa, da) = (x[1] + x[7], x[1] - x[7]);
    let a1 = sa * 27245 + da * 18206;
    let a2 = sa * 18206 - da * 27245;
    let (sb, db) = (x[3] + x[5], x[3] - x[5]);
    let b1 = sb * 32138 + db * 6393;
    let b2 = sb * 6393 - db * 32138;
    let dd0 = 2 * (a1 + b1);
    let dd2 = 2 * (a2 - b2);
    // Db_m=1 floor on m1/m2.
    let m1 = ds(a1 - b1, 1, DsMode::Floor);
    let m2 = ds(a2 + b2, 1, DsMode::Floor);
    // sqrt(2) per-product >>14 half (retained exp 15).
    let dd1 = ds(m1 * 46342, 14, DsMode::Half) + ds(m2 * 46342, 14, DsMode::Half);
    let dd3 = ds(m2 * 46342, 14, DsMode::Half) - ds(m1 * 46342, 14, DsMode::Half);
    // Align odd parts >>15 away to exp 0.
    let dd0 = ds(dd0, 15, DsMode::Away);
    let dd2 = ds(dd2, 15, DsMode::Away);
    let dd1 = ds(dd1, 15, DsMode::Away);
    let dd3 = ds(dd3, 15, DsMode::Away);
    let y = [
        pp0 + dd0,
        pp3 - dd3,
        pp1 + dd1,
        pp2 - dd2,
        pp2 + dd2,
        pp1 - dd1,
        pp3 + dd3,
        pp0 - dd0,
    ];
    y.map(|v| ds(v, 3, DsMode::HalfMinus1))
}

/// Spec IDCT path 2 for 4:2:2 profiles (10-bit): direct even
/// per-product >>3 away (retained exp 12), odd rotations
/// undescaled, Db_s=2/Db_m=3 half-1, sqrt(2) per-product
/// >>12 ceil, align to exp 12 (D0/D2 >>1 away, D1/D3 >>3
/// away), final descale >>17 half in retained units
/// (>>5 past exp 12). Returns dev10 values.
fn idct_pass2_422(x: &[i64; 8]) -> [i64; 8] {
    // Even direct per-product (retained exp 12).
    let s0 = (x[0] + x[4]) << 12;
    let s1 = (x[0] - x[4]) << 12;
    let p = x[2] + x[6];
    let q = x[2] - x[6];
    let r1 = ds(p * 60548, 3, DsMode::Away) + ds(q * 25080, 3, DsMode::Away);
    let r2 = ds(p * 25080, 3, DsMode::Away) - ds(q * 60548, 3, DsMode::Away);
    let pp0 = 2 * s0 + r1;
    let pp2 = 2 * s0 - r1;
    let pp1 = 2 * s1 + r2;
    let pp3 = 2 * s1 - r2;
    // Odd rotations (undescaled), plain round constants.
    let (sa, da) = (x[1] + x[7], x[1] - x[7]);
    let a1 = sa * 27246 + da * 18205;
    let a2 = sa * 18205 - da * 27246;
    let (sb, db) = (x[3] + x[5], x[3] - x[5]);
    let b1 = sb * 32138 + db * 6393;
    let b2 = sb * 6393 - db * 32138;
    // Db_s=2 / Db_m=3, half-1.
    let dd0 = 2 * ds(a1 + b1, 2, DsMode::HalfMinus1);
    let dd2 = 2 * ds(a2 - b2, 2, DsMode::HalfMinus1);
    let m1 = ds(a1 - b1, 3, DsMode::HalfMinus1);
    let m2 = ds(a2 + b2, 3, DsMode::HalfMinus1);
    // sqrt(2) per-product >>12 ceil (retained exp 15).
    let dd1 = ds(m1 * 46341, 12, DsMode::Ceil) + ds(m2 * 46341, 12, DsMode::Ceil);
    let dd3 = ds(m2 * 46341, 12, DsMode::Ceil) - ds(m1 * 46341, 12, DsMode::Ceil);
    // Align to exp 12: D0/D2 >>1 away, D1/D3 >>3 away.
    let dd0 = ds(dd0, 1, DsMode::Away);
    let dd2 = ds(dd2, 1, DsMode::Away);
    let dd1 = ds(dd1, 3, DsMode::Away);
    let dd3 = ds(dd3, 3, DsMode::Away);
    let y = [
        pp0 + dd0,
        pp3 - dd3,
        pp1 + dd1,
        pp2 - dd2,
        pp2 + dd2,
        pp1 - dd1,
        pp3 + dd3,
        pp0 - dd0,
    ];
    y.map(|v| ds(v, 17, DsMode::Half))
}

fn idct_block(
    coeffs: &[i64; 64],
    matrix: &[u8; 64],
    byte1: u8,
    profile4444: bool,
    out: &mut [u16; 64],
) {
    // Fused dequantisation (identified by round-16 oracle
    // probes): the IDCT input is the full dequant product
    // x = coeff * matrix * byte1 wrapped to signed 16-bit
    // [-32768, 32767], with no >>2 rounding anywhere. Evidence:
    // a 420-point DC grid fits the fused input 420/420 (a
    // rounded F=(x+2)>>2 input fits only 393/420, and the
    // ceil variant (x+3)>>2 fits the DC grid but fails AC
    // singles and dense streams); (0,1) and (1,0) singles with
    // x not divisible by 4 are reproduced exactly only by the
    // fused input. The wrap subsumes the earlier signed-14
    // F-wrap observations (coeff 8193 at matrix 4: x=32772
    // wraps to -32764, identical to coeff -8191; coeff 16384:
    // x=65536 wraps to 0). No between-pass clip is modeled.
    let mut f = [[0i64; 8]; 8];
    for scan in 0..64 {
        let (u, v) = SCAN_ORDER[scan];
        let (u, v) = (u as usize, v as usize);
        let x = coeffs[scan] * matrix[v * 8 + u] as i64 * byte1 as i64;
        f[v][u] = ((x + 32768).rem_euclid(65536)) - 32768;
    }
    // The 4:4:4 oracle path converts its 12-bit dev output to
    // 10-bit with a 2x2 ordered dither (verified by DC
    // checkerboard patterns: DC input x=8 gives dev12 = 1 at
    // odd rows / even cols only, i.e. dither [1,2;3,0] indexed
    // [y%2][x%2]).
    // Pass 1 over rows (u) with the shared spec pass-1 (incl.
    // format tmp descale).
    let mut tmp = [[0i64; 8]; 8];
    for v in 0..8 {
        tmp[v] = idct_pass1(&f[v], profile4444);
    }
    // Pass 2 over columns (v) with the per-format spec pass-2.
    const DITHER: [[i64; 2]; 2] = [[1, 2], [3, 0]];
    for x in 0..8 {
        let col: [i64; 8] = [tmp[0][x], tmp[1][x], tmp[2][x], tmp[3][x], tmp[4][x], tmp[5][x], tmp[6][x], tmp[7][x]];
        if profile4444 {
            let dev12 = idct_pass2_4444(&col);
            for yy in 0..8 {
                // 12-bit dev (output offset 2048) + ordered
                // dither, converted to 10-bit; saturates to
                // [1, 1023].
                let val = ((2048 + dev12[yy] + DITHER[yy % 2][x % 2]) >> 2).clamp(1, 1023);
                out[yy * 8 + x] = val as u16;
            }
        } else {
            let dev10 = idct_pass2_422(&col);
            for yy in 0..8 {
                // The oracle decoder saturates 4:2:2 output to
                // [4, 1019] (verified by crafted extreme-DC
                // frames).
                out[yy * 8 + x] = (512 + dev10[yy]).clamp(4, 1019) as u16;
            }
        }
    }
}

/// Parse one frame and decode it to planar Y/Cb/Cr samples.
///
/// Header-level problems are reported by [`parse_frame`].
/// Well-formed frames that use unimplemented features (alpha
/// planes, profile-default quantisation matrices, unsupported
/// slice resolutions) are rejected by name.
///
/// The oracle decoder saturates IDCT output to a
/// container-profile-dependent range ([4, 1019] for the 4:2:2
/// profiles, [1, 1023] for the 4:4:4 profiles, verified by
/// crafted extreme-DC frames under each profile tag). This
/// entry point derives the bounds from the frame chroma format
/// (4:2:2 -> [4, 1019], 4:4:4 -> [1, 1023]); callers that know
/// the container profile should use
/// [`decode_frame_with_clamp`] with the profile's bounds.
pub fn decode_frame(data: &[u8]) -> Result<DecodedFrame> {
    decode_frame_inner(data, None)
}

/// Decode one frame with explicit IDCT output clamp bounds
/// (see [`decode_frame`] for how the oracle's bounds depend on
/// the container profile). A `clamp_hi` of 1023 selects the
/// 4:4:4 profile path (12-bit intermediate with ordered-dither
/// conversion to 10-bit); any other bound selects the 4:2:2
/// path.
pub fn decode_frame_with_clamp(
    data: &[u8],
    clamp_lo: i64,
    clamp_hi: i64,
) -> Result<DecodedFrame> {
    decode_frame_inner(data, Some((clamp_lo, clamp_hi)))
}

fn decode_frame_inner(
    data: &[u8],
    clamp: Option<(i64, i64)>,
) -> Result<DecodedFrame> {
    let header = parse_frame(data)?;
    if header.header_word_at_10 > 1 {
        return Err(Error::Unsupported(format!(
            "frame version {} (only versions 0 and 1 are supported)",
            header.header_word_at_10
        )));
    }
    if header.has_alpha() {
        return Err(Error::Unsupported(
            "alpha planes (alpha channel type is not supported)".to_string(),
        ));
    }
    if !header.has_matrices() {
        return Err(Error::Unsupported(
            "quantization matrices are not embedded in the frame header \
             (headerSize=20); profile-default matrices are not supported"
                .to_string(),
        ));
    }
    if header.byte_27 & 0x03 < 2 {
        return Err(Error::Unsupported(
            "quantization matrices are not embedded for decoding \
             (frame byte 27 low bits select profile-default matrices, \
             which are not supported)"
                .to_string(),
        ));
    }
    if (header.slice_table_header_byte >> 3) != 8 {
        return Err(Error::Unsupported(format!(
            "slice table header byte 0x{:02x} (top five bits must be 8)",
            header.slice_table_header_byte
        )));
    }
    let res_w_mb = 1usize << (header.slice_resolution >> 4);
    let slice_h_mb = 1usize << (header.slice_resolution & 0x0f);
    if slice_h_mb != 1 || !matches!(res_w_mb, 1 | 2 | 4 | 8) {
        return Err(Error::Unsupported(format!(
            "unsupported slice resolution {res_w_mb}x{slice_h_mb} macroblocks \
             (only height 1 with width 1, 2, 4 or 8 is supported)"
        )));
    }

    let frame = &data[..header.frame_size];
    let luma = header.luma_matrix.unwrap();
    let chroma_m = header.chroma_matrix.unwrap();
    let width = header.width as usize;
    let height = header.height as usize;
    let (cw, ch) = match header.chroma {
        Chroma::Yuv422 => ((width + 1) / 2, height),
        Chroma::Yuv444 => (width, height),
    };
    let mbcols = width.div_ceil(16);
    let mbrows = height.div_ceil(16);
    // Slice tiling (derived by oracle probing): each macroblock
    // row is split into slices whose widths are greedy powers of
    // two (largest power of two <= remaining columns, capped at the
    // resolution byte's width 8), e.g. 7 columns -> 4+2+1, 5 -> 4+1,
    // 3 -> 2+1. The slice table count must match that tiling.
    let mut row_widths: Vec<usize> = Vec::new();
    {
        let mut remaining = mbcols;
        while remaining > 0 {
            let mut w = 1usize;
            while w * 2 <= remaining.min(res_w_mb) {
                w *= 2;
            }
            row_widths.push(w);
            remaining -= w;
        }
    }
    let slices_per_row = row_widths.len();
    if header.slices.len() != slices_per_row * mbrows {
        return Err(Error::Decode(format!(
            "slice count {} does not match {} expected for {}x{} macroblocks at {}x{} resolution",
            header.slices.len(),
            slices_per_row * mbrows,
            mbcols,
            mbrows,
            res_w_mb,
            slice_h_mb
        )));
    }

    // Allocation gate: the frame must be at least large enough to
    // contain the minimum DC-section bits for its declared geometry
    // (each plane segment needs at least its DC codes, byte-aligned)
    // plus slice headers and the slice table. This bounds plane
    // allocation amplification from tiny crafted frames before any
    // large allocation happens.
    {
        fn dc_min_bits(nb: usize, dcabs_order: usize) -> usize {
            if nb == 0 {
                0
            } else if nb == 1 {
                dcabs_order + 1
            } else {
                (dcabs_order + 1) + 4 + (nb - 2)
            }
        }
        let mut min_total = 8 + header.header_size + 8 + 2 * header.slices.len();
        for (si, slice) in header.slices.iter().enumerate() {
            let sdata = &frame[slice.offset..slice.offset + slice.size];
            if sdata.len() < 6 {
                return Err(Error::UnexpectedEof);
            }
            min_total += 6;
            let dcabs_order = ((sdata[0] >> 3) as i32 - 1).clamp(0, 5) as usize;
            let srow = si / slices_per_row;
            let sw = row_widths[si % slices_per_row];
            let scol: usize = row_widths[..si % slices_per_row].iter().sum();
            let mut nmb = 0usize;
            for dy in 0..slice_h_mb {
                for dx in 0..sw {
                    if scol + dx < mbcols && srow * slice_h_mb + dy < mbrows {
                        nmb += 1;
                    }
                }
            }
            let y_nb = nmb * 4;
            let c_nb = if header.chroma == Chroma::Yuv422 {
                nmb * 2
            } else {
                nmb * 4
            };
            for nb in [y_nb, c_nb, c_nb] {
                min_total += dc_min_bits(nb, dcabs_order).div_ceil(8);
            }
        }
        if header.frame_size < min_total {
            return Err(Error::Decode(format!(
                "frame size {} is too small for {}x{} geometry (needs at least {} bytes)",
                header.frame_size, width, height, min_total
            )));
        }
    }

    // IDCT path selection: caller-supplied container profile
    // (via the clamp bounds the CLI derives from the MOV fourcc:
    // hi == 1023 identifies a 4:4:4 profile) or, by default, the
    // frame chroma format. The 4:4:4 path saturates to [1, 1023]
    // via its dithered conversion; the 4:2:2 path to [4, 1019].
    let profile4444 = match clamp {
        Some((_, hi)) => hi == 1023,
        None => header.chroma == Chroma::Yuv444,
    };

    let mut planes: Vec<Vec<u16>> = vec![
        vec![512; width * height],
        vec![512; cw * ch],
        vec![512; cw * ch],
    ];

    for (si, slice) in header.slices.iter().enumerate() {
        let sdata = &frame[slice.offset..slice.offset + slice.size];
        if sdata.len() < 6 {
            return Err(Error::UnexpectedEof);
        }
        let b0 = sdata[0];
        if b0 & 0x40 != 0 {
            return Err(Error::Unsupported(
                "alpha slices (alpha channel type is not supported)".to_string(),
            ));
        }
        let byte1 = sdata[1];
        let dcabs_order = ((b0 >> 3) as i32 - 1).clamp(0, 5) as usize;
        let be16 = |o: usize| -> usize {
            u16::from_be_bytes([sdata[o], sdata[o + 1]]) as usize
        };
        let len_y = be16(2);
        let len_cb = be16(4);
        if 6 + len_y + len_cb > sdata.len() {
            return Err(Error::Decode(format!(
                "slice {si} segment lengths run past the slice"
            )));
        }
        let len_cr = sdata.len() - 6 - len_y - len_cb;
        let segs: [&[u8]; 3] = [
            &sdata[6..6 + len_y],
            &sdata[6 + len_y..6 + len_y + len_cb],
            &sdata[6 + len_y + len_cb..6 + len_y + len_cb + len_cr],
        ];
        let srow = si / slices_per_row;
        let sw = row_widths[si % slices_per_row];
        let scol: usize = row_widths[..si % slices_per_row].iter().sum();
        let mut mbs: Vec<(usize, usize)> = Vec::new();
        for dy in 0..slice_h_mb {
            for dx in 0..sw {
                let (mbx, mby) = (scol + dx, srow * slice_h_mb + dy);
                if mbx < mbcols && mby < mbrows {
                    mbs.push((mbx, mby));
                }
            }
        }
        for (pi, seg) in segs.iter().enumerate() {
            let is_chroma_422 = pi > 0 && header.chroma == Chroma::Yuv422;
            let blocks_per_mb = if is_chroma_422 { 2 } else { 4 };
            let nb = mbs.len() * blocks_per_mb;
            let coeffs = decode_segment(seg, nb, dcabs_order)?;
            let matrix = if pi == 0 { &luma } else { &chroma_m };
            let (pw, ph) = if pi == 0 {
                (width, height)
            } else {
                (cw, ch)
            };
            let mut pixels = [0u16; 64];
            let mut bi = 0usize;
            for &(mbx, mby) in &mbs {
                // Block order within a macroblock (derived by
                // oracle probing): luma is row-major
                // (TL, TR, BL, BR); 4:4:4 chroma is column-major
                // (TL, BL, TR, BR); 4:2:2 chroma stacks the two
                // half-width blocks vertically.
                let block_positions: Vec<(usize, usize)> = if is_chroma_422 {
                    vec![(mbx, 2 * mby), (mbx, 2 * mby + 1)]
                } else if pi > 0 && header.chroma == Chroma::Yuv444 {
                    vec![
                        (2 * mbx, 2 * mby),
                        (2 * mbx, 2 * mby + 1),
                        (2 * mbx + 1, 2 * mby),
                        (2 * mbx + 1, 2 * mby + 1),
                    ]
                } else {
                    vec![
                        (2 * mbx, 2 * mby),
                        (2 * mbx + 1, 2 * mby),
                        (2 * mbx, 2 * mby + 1),
                        (2 * mbx + 1, 2 * mby + 1),
                    ]
                };
                for (bx, by) in block_positions {
                    idct_block(&coeffs[bi], matrix, byte1, profile4444, &mut pixels);
                    bi += 1;
                    for yy in 0..8 {
                        let py = by * 8 + yy;
                        if py >= ph {
                            continue;
                        }
                        for xx in 0..8 {
                            let px = bx * 8 + xx;
                            if px >= pw {
                                continue;
                            }
                            planes[pi][py * pw + px] = pixels[yy * 8 + xx];
                        }
                    }
                }
            }
        }
    }

    Ok(DecodedFrame { header, planes })
}
