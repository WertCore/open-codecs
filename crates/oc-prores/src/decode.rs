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
//! - Dequantisation (fused): the transform input is the full
//!   product `x = coeff * matrix[v*8+u] * qscale` wrapped to
//!   signed 16-bit [-32768, 32767], with no >>2 rounding
//!   (matrices in raster order), where (u, v) is the scan
//!   position's frequency coordinate from the scan-order table
//!   and `qscale` is the slice quantiser byte clamped to
//!   [1, 224], rescaled as `(q - 96) * 4` above 128.
//! - Reconstruction: exact integer inverse DCT. The row pass
//!   uses the even/odd term equations with a rounding term on
//!   the even base (DC-only rows take a dedicated DC descale),
//!   a +8192 bias is added to the first intermediate row, and
//!   the column pass folds its rounding into the top entry's
//!   addend; constants and descale shifts are per-format
//!   (10-bit: shifts 13+2 / 18; 12-bit: shifts 16 / 17), with
//!   32-bit wrapping accumulators and signed-16-bit storage.
//!   The 4:4:4 path produces 12-bit values (clamped to
//!   [4, 4091]) converted to 10-bit output with a 2x2 ordered
//!   dither [[1,2],[3,0]] indexed [y%2][x%2] (verified by DC
//!   checkerboard patterns), then profile-dependent output
//!   saturation ([4,1019] 4:2:2, [1,1023] 4:4:4).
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

/// Fixed-point wrap helpers for the 8-point inverse DCT below:
/// intermediate sums are evaluated modulo 2^32 (matching the
/// transform's 32-bit accumulators) and stored intermediates
/// wrap to signed 16-bit.
fn wrap32(v: i64) -> i32 {
    v as u32 as i32
}
fn wrap16(v: i64) -> i64 {
    (v as u16 as i16) as i64
}

/// 8-point inverse DCT row equations: even terms a0..a3 and odd
/// terms b0..b3 built from the format constants `w`, with a
/// rounding term of 2^(shift-1) added to the even base; outputs
/// are arithmetic descales by `shift` (= row_shift + extra)
/// with signed-16-bit storage. Rows whose only nonzero entry is
/// the first take the dedicated DC descale branch instead.
fn idct_row(x: &[i64; 8], w: &[i64; 7], row_shift: u32, extra: u32, dc_shift: i32) -> [i64; 8] {
    if x[1..].iter().all(|&v| v == 0) {
        let t = if dc_shift >= extra as i32 {
            x[0] << (dc_shift - extra as i32) as u32
        } else {
            let es = (extra as i32 - dc_shift) as u32;
            (x[0] + (1i64 << (es - 1))) >> es
        };
        return [wrap16(t); 8];
    }
    let s = row_shift + extra;
    let mut a0 = w[3] * x[0] + (1i64 << (s - 1));
    let (mut a1, mut a2, mut a3) = (a0, a0, a0);
    a0 += w[1] * x[2];
    a1 += w[5] * x[2];
    a2 -= w[5] * x[2];
    a3 -= w[1] * x[2];
    let mut b0 = w[0] * x[1] + w[2] * x[3];
    let mut b1 = w[2] * x[1] - w[6] * x[3];
    let mut b2 = w[4] * x[1] - w[0] * x[3];
    let mut b3 = w[6] * x[1] - w[4] * x[3];
    a0 += w[3] * x[4] + w[5] * x[6];
    a1 += -w[3] * x[4] - w[1] * x[6];
    a2 += -w[3] * x[4] + w[1] * x[6];
    a3 += w[3] * x[4] - w[5] * x[6];
    b0 += w[4] * x[5] + w[6] * x[7];
    b1 += -w[0] * x[5] - w[4] * x[7];
    b2 += w[6] * x[5] + w[2] * x[7];
    b3 += w[2] * x[5] - w[0] * x[7];
    let out = |a: i64, b: i64| wrap16((wrap32(a + b) >> s) as i64);
    [
        out(a0, b0),
        out(a1, b1),
        out(a2, b2),
        out(a3, b3),
        out(a3, -b3),
        out(a2, -b2),
        out(a1, -b1),
        out(a0, -b0),
    ]
}

/// 8-point inverse DCT column equations: same even/odd term
/// structure as the row transform, with the descale rounding
/// folded into the first even term as a constant addend
/// `2^(col_shift-1) / W4` (integer division) on the top entry.
/// Outputs are arithmetic descales by `col_shift` with
/// signed-16-bit storage.
fn idct_col(x: &[i64; 8], w: &[i64; 7], col_shift: u32) -> [i64; 8] {
    let add = (1i64 << (col_shift - 1)) / w[3];
    let mut a0 = w[3] * (x[0] + add);
    let (mut a1, mut a2, mut a3) = (a0, a0, a0);
    a0 += w[1] * x[2];
    a1 += w[5] * x[2];
    a2 -= w[5] * x[2];
    a3 -= w[1] * x[2];
    let mut b0 = w[0] * x[1] + w[2] * x[3];
    let mut b1 = w[2] * x[1] - w[6] * x[3];
    let mut b2 = w[4] * x[1] - w[0] * x[3];
    let mut b3 = w[6] * x[1] - w[4] * x[3];
    a0 += w[3] * x[4];
    a1 -= w[3] * x[4];
    a2 -= w[3] * x[4];
    a3 += w[3] * x[4];
    b0 += w[4] * x[5];
    b1 -= w[0] * x[5];
    b2 += w[6] * x[5];
    b3 += w[2] * x[5];
    a0 += w[5] * x[6];
    a1 -= w[1] * x[6];
    a2 += w[1] * x[6];
    a3 -= w[5] * x[6];
    b0 += w[6] * x[7];
    b1 -= w[4] * x[7];
    b2 += w[2] * x[7];
    b3 -= w[0] * x[7];
    let out = |a: i64, b: i64| wrap16((wrap32(a + b) >> col_shift) as i64);
    [
        out(a0, b0),
        out(a1, b1),
        out(a2, b2),
        out(a3, b3),
        out(a3, -b3),
        out(a2, -b2),
        out(a1, -b1),
        out(a0, -b0),
    ]
}

/// Transform constants per output depth (cosine table scaled
/// values W1..W7 for the even/odd term equations above).
const W_10BIT: [i64; 7] = [22725, 21407, 19265, 16384, 12873, 8867, 4520];
const W_12BIT: [i64; 7] = [45451, 42813, 38531, 32767, 25746, 17734, 9041];

fn idct_block(
    coeffs: &[i64; 64],
    matrix: &[u8; 64],
    byte1: u8,
    profile4444: bool,
    out: &mut [u16; 64],
) {
    // Fused dequantisation: the transform input is the full
    // dequant product coeff * matrix * qscale wrapped to signed
    // 16-bit, with no >>2 rounding anywhere. The slice quantiser
    // byte maps to qscale = clip(byte, 1, 224), with values above
    // 128 rescaled as (q - 96) * 4. The wrap subsumes the earlier
    // signed-14 observations (coeff 8193 at matrix 4: product
    // 32772 wraps to -32764, identical to coeff -8191; coeff
    // 16384: product 65536 wraps to 0).
    let q = (byte1 as i64).clamp(1, 224);
    let qscale = if q > 128 { (q - 96) * 4 } else { q };
    let mut f = [[0i64; 8]; 8];
    for scan in 0..64 {
        let (u, v) = SCAN_ORDER[scan];
        let (u, v) = (u as usize, v as usize);
        f[v][u] = wrap16(coeffs[scan] * matrix[v * 8 + u] as i64 * qscale);
    }
    // Exact integer inverse DCT: row pass with the format
    // constants/shifts and DC-only shortcut, a +8192 bias on the
    // first intermediate row, then the column pass. Per-format
    // parameters: 10-bit rows descale by 2^(13+2) (DC shift 1),
    // columns by 2^18, bias addend 8; 12-bit rows by 2^16 (DC
    // shift -1), columns by 2^17, bias addend 2.
    let (w, row_shift, extra, dc_shift, col_shift): (&[i64; 7], u32, u32, i32, u32) =
        if profile4444 {
            (&W_12BIT, 16, 0, -1, 17)
        } else {
            (&W_10BIT, 13, 2, 1, 18)
        };
    let mut tmp = [[0i64; 8]; 8];
    for v in 0..8 {
        tmp[v] = idct_row(&f[v], w, row_shift, extra, dc_shift);
    }
    for x in 0..8 {
        tmp[0][x] = wrap16(tmp[0][x] + 8192);
    }
    // 4:4:4 output is 12-bit (clamped to [4, 4091]) converted to
    // 10-bit with a 2x2 ordered dither [[1,2],[3,0]] indexed
    // [y%2][x%2] (verified by DC checkerboard patterns), then
    // saturated to [1, 1023]. 4:2:2 output is 10-bit, saturated
    // to [4, 1019].
    const DITHER: [[i64; 2]; 2] = [[1, 2], [3, 0]];
    for x in 0..8 {
        let col: [i64; 8] = [
            tmp[0][x], tmp[1][x], tmp[2][x], tmp[3][x], tmp[4][x], tmp[5][x], tmp[6][x], tmp[7][x],
        ];
        let vals = idct_col(&col, w, col_shift);
        for yy in 0..8 {
            out[yy * 8 + x] = if profile4444 {
                let v12 = vals[yy].clamp(4, 4091);
                ((v12 + DITHER[yy % 2][x % 2]) >> 2).clamp(1, 1023) as u16
            } else {
                vals[yy].clamp(4, 1019) as u16
            };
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
