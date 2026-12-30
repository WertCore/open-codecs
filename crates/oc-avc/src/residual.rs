//! Residual blocks (H.264 7.3.5.3, 9.2, 9.3): each level goes straight to
//! its place in the transform's input, already scaled (8.5.12.1, 8.5.13.1).
//! Scaling touches only the coefficients that exist, and the blocks never
//! have to be cleared or copied.

use crate::bitreader::BitReader;
use crate::cabac::{Cabac, Engine};
use crate::error::{Error, Result};
use crate::mbinfo::{flag, EdgeCtx, MbInfo, ZORDER_TO_RASTER};
use crate::slice::{cell, cell_of, SliceDecoder, CELLS, GRID, MAX_LEVEL};
use crate::transform::{scale, ZIGZAG_4X4, ZIGZAG_4X4_T, ZIGZAG_8X8_T};
use crate::versions::versions;
use crate::vlc;

const LEVEL_RANGE: Error = Error::Invalid("coefficient level out of range");

/// Significance / last context increments for 8x8 frame blocks (Table 9-43).
const SIG8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];
const LAST8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// Context index offsets of a ctxBlockCat: coded_block_flag,
/// significant_coeff_flag, last_significant_coeff_flag and
/// coeff_abs_level_minus1 (Tables 9-34 and 9-40), and maxNumCoeff.
struct Cat {
    cbf: usize,
    sig: usize,
    last: usize,
    abs: usize,
    max: usize,
}

const fn cat(cbf: usize, map: usize, abs: usize, max: usize) -> Cat {
    Cat {
        cbf: 85 + cbf,
        sig: 105 + map,
        last: 166 + map,
        abs: 227 + abs,
        max,
    }
}

const LUMA_DC: Cat = cat(0, 0, 0, 16);
const LUMA_AC: Cat = cat(4, 15, 10, 15);
const LUMA_4X4: Cat = cat(8, 29, 20, 16);
const CHROMA_DC: Cat = cat(12, 44, 30, 4);
const CHROMA_AC: Cat = cat(16, 47, 39, 15);
const LUMA_8X8: Cat = Cat {
    cbf: 0, // not coded for this category
    sig: 402,
    last: 417,
    abs: 426,
    max: 64,
};

/// Which increment the contexts of a coefficient's significance use.
#[derive(Clone, Copy, PartialEq)]
enum Map {
    /// The coefficient's index.
    Index,
    /// The same, but at most 2.
    ChromaDc,
    /// Tables, for 8x8 blocks.
    Block8,
}

/// The levels of a block known to be coded (7.3.5.3.3): calls `emit` with
/// the index and value of each, highest index first. Returns the highest.
#[inline(always)]
fn levels(c: &mut Cabac, cat: &Cat, map: Map, mut emit: impl FnMut(usize, i32)) -> Result<usize> {
    // In registers while the loops run.
    let mut e: Engine = c.engine;
    let ctx = &mut c.ctx;
    let mut index = [0u8; 64];
    let mut n = 0;
    let mut i = 0;
    loop {
        if i == cat.max - 1 {
            // Not coded, but the only possibility left.
            index[n & 63] = i as u8;
            n += 1;
            break;
        }
        let (sig, last) = match map {
            Map::Index => (i, i),
            Map::ChromaDc => (i.min(2), i.min(2)),
            Map::Block8 => (SIG8[i] as usize, LAST8[i] as usize),
        };
        // For both decisions.
        e.ensure(16);
        if e.decision_ready(&mut ctx[(cat.sig + sig) & 511]) == 1 {
            index[n & 63] = i as u8;
            n += 1;
            if e.decision_ready(&mut ctx[(cat.last + last) & 511]) == 1 {
                break;
            }
        }
        i += 1;
    }
    // ctxIdxInc of the first bin counts levels equal to 1 until one is
    // greater; that of the others counts the greater ones (9.3.3.1.3).
    let mut first = 1usize;
    let mut rest = 5usize;
    let rest_max = if map == Map::ChromaDc { 8 } else { 9 };
    for &i in index[..n].iter().rev() {
        let mut abs = 1i32;
        e.ensure(16);
        if e.decision_ready(&mut ctx[(cat.abs + first) & 511]) == 0 {
            first += (first != 0 && first < 4) as usize;
        } else {
            abs = 2;
            let state = &mut ctx[(cat.abs + rest) & 511];
            while abs < 15 && e.decision(state) == 1 {
                abs += 1;
            }
            if abs == 15 {
                // By way of a copy, or `e` would have to stay in memory.
                let mut long = e;
                let suffix = long.exp_golomb(0);
                e = long;
                abs += suffix.ok_or(Error::Invalid("coeff_abs_level suffix too long"))?;
                if abs > MAX_LEVEL + 1 {
                    return Err(LEVEL_RANGE);
                }
            }
            first = 0;
            rest = (rest + 1).min(rest_max);
        }
        let level = e.bypass_sign(abs);
        // The magnitude 2^15 is legal only as a negative level.
        if level > MAX_LEVEL {
            return Err(LEVEL_RANGE);
        }
        emit(i as usize, level);
    }
    c.engine = e;
    Ok(index[(n - 1) & 63] as usize)
}

/// A function for blocks of one size, compiled with the instructions every CPU
/// has or, for `AVX2`, with those that came with it: the shifts and the count
/// of leading zeros between one bin and the next take less time there.
macro_rules! block {
    ($(#[$meta:meta])* $name:ident / $body:ident / $size:literal) => {
        $(#[$meta])*
        #[inline(always)]
        fn $name<const AVX2: bool>(
            c: &mut Cabac,
            cat: &Cat,
            out: &mut [i16; $size],
            ls: &[i32; $size],
            qp_per: u32,
        ) -> Result<usize> {
            #[inline(never)]
            fn any(
                c: &mut Cabac,
                cat: &Cat,
                out: &mut [i16; $size],
                ls: &[i32; $size],
                qp_per: u32,
            ) -> Result<usize> {
                $body(c, cat, out, ls, qp_per)
            }
            #[cfg(target_arch = "x86_64")]
            {
                /// # Safety
                /// The CPU has the features.
                #[inline(never)]
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
                unsafe fn with_avx2(
                    c: &mut Cabac,
                    cat: &Cat,
                    out: &mut [i16; $size],
                    ls: &[i32; $size],
                    qp_per: u32,
                ) -> Result<usize> {
                    $body(c, cat, out, ls, qp_per)
                }
                if AVX2 {
                    // SAFETY: `AVX2` is only set if the CPU has them.
                    return unsafe { with_avx2(c, cat, out, ls, qp_per) };
                }
            }
            any(c, cat, out, ls, qp_per)
        }
    };
}

block!(block_4x4 / levels_4x4 / 16);
block!(block_8x8 / levels_8x8 / 64);

#[inline(always)]
fn levels_4x4(
    c: &mut Cabac,
    cat: &Cat,
    out: &mut [i16; 16],
    ls: &[i32; 16],
    qp_per: u32,
) -> Result<usize> {
    let skip = 16 - cat.max;
    levels(c, cat, Map::Index, |i, level| {
        let at = ZIGZAG_4X4_T[(i + skip) & 15] as usize & 15;
        out[at] = scale::<4>(level, ls[at], qp_per);
    })
}

/// All 8x8 blocks are of one category, so the one given is not needed.
#[inline(always)]
fn levels_8x8(
    c: &mut Cabac,
    _: &Cat,
    out: &mut [i16; 64],
    ls: &[i32; 64],
    qp_per: u32,
) -> Result<usize> {
    levels(c, &LUMA_8X8, Map::Block8, |i, level| {
        let at = ZIGZAG_8X8_T[i & 63] as usize & 63;
        out[at] = scale::<6>(level, ls[at], qp_per);
    })
}

/// Neighbour value of an unavailable block for the CAVLC grid. Sums with it
/// tell apart how many neighbours there are.
const NZ_UNAVAILABLE: u8 = 64;

/// nC (9.2.1) from the grid values of blocks A and B.
#[inline(always)]
fn nc(a: u8, b: u8) -> usize {
    let sum = (a + b) as usize;
    if sum < NZ_UNAVAILABLE as usize {
        (sum + 1) >> 1
    } else {
        sum & (NZ_UNAVAILABLE as usize - 1)
    }
}

impl SliceDecoder<'_> {
    /// Put the neighbours' coefficient counts around the macroblock, with
    /// `none` for those of unavailable macroblocks, and clear its own.
    fn load_nz(&mut self, chroma_ac: bool, none: u8) {
        let missing = EdgeCtx {
            nz: [none; 4],
            nz_c: [[none; 2]; 2],
            ..EdgeCtx::NONE
        };
        let a = if self.nb.flags_a == 0 {
            &missing
        } else {
            &self.left
        };
        let b = if self.nb.flags_b == 0 {
            &missing
        } else {
            &self.cur.top[self.mb_x]
        };
        let mb = &mut *self.mb;
        mb.nz = [0; CELLS];
        mb.nz[cell(0, -1)..][..4].copy_from_slice(&b.nz);
        for k in 0..4 {
            mb.nz[cell(-1, k as isize)] = a.nz[k];
        }
        if chroma_ac {
            for (grid, (a, b)) in mb.nz_c.iter_mut().zip(a.nz_c.iter().zip(&b.nz_c)) {
                *grid = [0, b[0], b[1], 0, a[0], 0, 0, 0, a[1], 0, 0, 0];
            }
        }
    }

    #[inline(always)]
    pub(crate) fn residual_cabac<const AVX2: bool>(
        &mut self,
        c: &mut Cabac,
        info: &mut MbInfo,
    ) -> Result<()> {
        let intra = info.is(flag::INTRA);
        let intra16 = info.is(flag::INTRA16);
        let cbp_chroma = info.cbp >> 4;
        self.load_nz(cbp_chroma == 2, intra as u8);
        // coded_block_flag of the neighbours' DC blocks (9.3.3.1.1.9).
        let cbf_dc = |flags: u16, a: usize| {
            if flags == 0 {
                -(intra as i8) as u8
            } else {
                self.cur.mb_infos[a].cbf_dc
            }
        };
        let dc_a = cbf_dc(self.nb.flags_a, self.nb.a);
        let dc_b = cbf_dc(self.nb.flags_b, self.nb.b);
        let dc_inc = |bit: u8| ((dc_a >> bit & 1) + 2 * (dc_b >> bit & 1)) as usize;
        let mb = &mut *self.mb;
        let (qp_rem, qp_per) = (self.qp as usize % 6, self.qp as u32 / 6);

        if intra16 {
            mb.dc = [0; 16];
            if c.decision(LUMA_DC.cbf + dc_inc(0)) == 1 {
                info.cbf_dc |= 1;
                levels(c, &LUMA_DC, Map::Index, |i, level| {
                    mb.dc[ZIGZAG_4X4[i & 15]] = level;
                })?;
            }
        }
        if info.is(flag::TRANSFORM8) {
            let ls = &self.ls.ls8[!intra as usize][qp_rem];
            for q in 0..4 {
                if info.cbp >> q & 1 != 0 {
                    let out = (&mut mb.luma[q * 64..][..64])
                        .try_into()
                        .expect("64 values");
                    let last = block_8x8::<AVX2>(c, &LUMA_8X8, out, ls, qp_per)?;
                    let b = ZORDER_TO_RASTER[q * 4];
                    mb.coded |= 1 << b;
                    mb.dc_only |= ((last == 0) as u32) << b;
                    crate::slice::fill(&mut mb.nz, cell_of(b), 2, 2, 1);
                }
            }
        } else {
            let ls = &self.ls.ls4[if intra { 0 } else { 3 }][qp_rem];
            let cat = if intra16 { &LUMA_AC } else { &LUMA_4X4 };
            for (z, b) in ZORDER_TO_RASTER.into_iter().enumerate() {
                if info.cbp >> (z / 4) & 1 == 0 {
                    continue;
                }
                let at = cell_of(b);
                let inc = (mb.nz[at - 1] != 0) as usize + 2 * (mb.nz[at - GRID] != 0) as usize;
                if c.decision(cat.cbf + inc) == 1 {
                    let out = (&mut mb.luma[z * 16..][..16])
                        .try_into()
                        .expect("16 values");
                    let last = block_4x4::<AVX2>(c, cat, out, ls, qp_per)?;
                    mb.nz[at] = 1;
                    mb.coded |= 1 << b;
                    mb.dc_only |= ((last == 0) as u32) << b;
                }
            }
        }
        if self.chroma && cbp_chroma != 0 {
            for comp in 0..2 {
                mb.cdc[comp] = [0; 4];
                if c.decision(CHROMA_DC.cbf + dc_inc(comp as u8 + 1)) == 1 {
                    info.cbf_dc |= 2 << comp;
                    levels(c, &CHROMA_DC, Map::ChromaDc, |i, level| {
                        mb.cdc[comp][i & 3] = level;
                    })?;
                }
            }
        }
        if self.chroma && cbp_chroma == 2 {
            for comp in 0..2 {
                let qpc = self.qpc[comp];
                let ls = &self.ls.ls4[comp + if intra { 1 } else { 4 }][qpc % 6];
                for b in 0..4 {
                    let at = 5 + 4 * (b / 2) + b % 2;
                    let nz = &mut mb.nz_c[comp];
                    let inc = (nz[at - 1] != 0) as usize + 2 * (nz[at - 4] != 0) as usize;
                    if c.decision(CHROMA_AC.cbf + inc) == 1 {
                        nz[at] = 1;
                        let out = &mut mb.chroma[comp][b * 16..][..16];
                        let out = out.try_into().expect("16 values");
                        block_4x4::<AVX2>(c, &CHROMA_AC, out, ls, qpc as u32 / 6)?;
                        mb.coded |= 1 << (16 + 4 * comp + b);
                    }
                }
            }
        }
        Ok(())
    }

    versions! {
        pub(crate) fn residual_cavlc / residual_cavlc_as(&mut self, r: &mut BitReader, info: &mut MbInfo) -> Result<()>
    }

    #[inline(always)]
    fn residual_cavlc_as<const AVX2: bool>(
        &mut self,
        r: &mut BitReader,
        info: &mut MbInfo,
    ) -> Result<()> {
        let intra = info.is(flag::INTRA);
        let intra16 = info.is(flag::INTRA16);
        let cbp_chroma = info.cbp >> 4;
        self.load_nz(cbp_chroma == 2, NZ_UNAVAILABLE);
        let mb = &mut *self.mb;
        let (qp_rem, qp_per) = (self.qp as usize % 6, self.qp as u32 / 6);
        if intra16 {
            mb.dc = [0; 16];
            let at = cell(0, 0);
            let table = vlc::CoeffToken::Nc(nc(mb.nz[at - 1], mb.nz[at - GRID]));
            vlc::residual_block::<AVX2>(r, table, 16, |i, level| {
                mb.dc[ZIGZAG_4X4[i & 15]] = level;
            })?;
        }
        let ls4 = &self.ls.ls4[if intra { 0 } else { 3 }][qp_rem];
        let ls8 = &self.ls.ls8[!intra as usize][qp_rem];
        for z in 0..16 {
            if info.cbp >> (z / 4) & 1 == 0 {
                continue;
            }
            let b = ZORDER_TO_RASTER[z];
            let at = cell_of(b);
            let table = vlc::CoeffToken::Nc(nc(mb.nz[at - 1], mb.nz[at - GRID]));
            let mut last = 0;
            let total = if info.is(flag::TRANSFORM8) {
                // The four blocks interleave the coefficients of the 8x8.
                let out = &mut mb.luma[z / 4 * 64..][..64];
                vlc::residual_block::<AVX2>(r, table, 16, |i, level| {
                    let at = ZIGZAG_8X8_T[(4 * i + z % 4) & 63] as usize & 63;
                    out[at] = scale::<6>(level, ls8[at], qp_per);
                    last |= 4 * i + z % 4;
                })?
            } else {
                let out = &mut mb.luma[z * 16..][..16];
                let skip = intra16 as usize;
                vlc::residual_block::<AVX2>(r, table, 16 - skip, |i, level| {
                    let at = ZIGZAG_4X4_T[(i + skip) & 15] as usize & 15;
                    out[at] = scale::<4>(level, ls4[at], qp_per);
                    last |= i;
                })?
            };
            mb.nz[at] = total;
            if total != 0 {
                mb.coded |= 1 << b;
                mb.dc_only |= ((last == 0) as u32) << b;
            }
        }
        if self.chroma && cbp_chroma != 0 {
            for dc in &mut mb.cdc {
                *dc = [0; 4];
                vlc::residual_block::<AVX2>(r, vlc::CoeffToken::ChromaDc, 4, |i, level| {
                    dc[i & 3] = level;
                })?;
            }
        }
        if self.chroma && cbp_chroma == 2 {
            for comp in 0..2 {
                let qpc = self.qpc[comp];
                let ls = &self.ls.ls4[comp + if intra { 1 } else { 4 }][qpc % 6];
                for b in 0..4 {
                    let at = 5 + 4 * (b / 2) + b % 2;
                    let nz = &mut mb.nz_c[comp];
                    let table = vlc::CoeffToken::Nc(nc(nz[at - 1], nz[at - 4]));
                    let out = &mut mb.chroma[comp][b * 16..][..16];
                    nz[at] = vlc::residual_block::<AVX2>(r, table, 15, |i, level| {
                        let at = ZIGZAG_4X4_T[(i + 1) & 15] as usize & 15;
                        out[at] = scale::<4>(level, ls[at], qpc as u32 / 6);
                    })?;
                    mb.coded |= ((nz[at] != 0) as u32) << (16 + 4 * comp + b);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec_tables::{RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS};

    #[test]
    fn nc_follows_9_2_1() {
        const NONE: u8 = NZ_UNAVAILABLE;
        for (a, b, want) in [
            (0, 0, 0),
            (3, 4, 4),
            (16, 16, 16),
            (NONE, 5, 5),
            (7, NONE, 7),
        ] {
            assert_eq!(nc(a, b), want);
        }
        assert_eq!(nc(NONE, NONE), 0);
    }

    /// The encoder of 9.3.4.2, with the contexts of a decoder that starts.
    struct Encoder {
        low: u32,
        range: u32,
        outstanding: u32,
        first: bool,
        bits: Vec<u8>,
        ctx: [u8; 512],
    }

    impl Encoder {
        fn put(&mut self, bit: u8) {
            if !std::mem::take(&mut self.first) {
                self.bits.push(bit);
            }
            for _ in 0..std::mem::take(&mut self.outstanding) {
                self.bits.push(1 - bit);
            }
        }
        fn renorm(&mut self) {
            while self.range < 256 {
                self.shift();
                self.range <<= 1;
                self.low <<= 1;
            }
        }
        /// Outputs a bit of `low`, or notes that it is not known yet.
        fn shift(&mut self) {
            if self.low < 256 {
                self.put(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put(1);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
        }
        fn decision(&mut self, at: usize, bin: u8) {
            let (state, mps) = ((self.ctx[at] >> 1) as usize, self.ctx[at] & 1);
            let lps = RANGE_TAB_LPS[state][(self.range >> 6 & 3) as usize] as u32;
            self.range -= lps;
            self.ctx[at] = if bin == mps {
                TRANS_IDX_MPS[state] << 1 | mps
            } else {
                self.low += self.range;
                self.range = lps;
                TRANS_IDX_LPS[state] << 1 | if state == 0 { bin } else { mps }
            };
            self.renorm();
        }
        fn bypass(&mut self, bin: u8) {
            // As 9.3.4.4, but doubling after the choice of the bit.
            self.low = 2 * self.low + bin as u32 * self.range;
            if self.low >= 1024 {
                self.put(1);
                self.low -= 1024;
            } else if self.low < 512 {
                self.put(0);
            } else {
                self.low -= 512;
                self.outstanding += 1;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            for _ in 0..10 {
                self.shift();
                self.low <<= 1;
            }
            let byte = |bits: &[u8]| (0..8).fold(0, |v, i| v << 1 | bits.get(i).unwrap_or(&0));
            let mut out: Vec<u8> = self.bits.chunks(8).map(byte).collect();
            out.extend([0; 16]);
            out
        }
    }

    /// A block with nothing but this level at index 0.
    fn one_level(cat: &Cat, level: i32) -> Vec<u8> {
        let ctx = Cabac::new(&[0; 16], 0, 26, 0).unwrap().ctx;
        let mut e = Encoder {
            low: 0,
            range: 510,
            outstanding: 0,
            first: true,
            bits: Vec::new(),
            ctx: std::array::from_fn(|i| ctx[i]),
        };
        e.decision(cat.sig, 1);
        e.decision(cat.last, 1);
        // coeff_abs_level_minus1: 14 ones, then Exp-Golomb of order 0.
        let rest = level.unsigned_abs() - 1 - 14;
        e.decision(cat.abs + 1, 1);
        (0..13).for_each(|_| e.decision(cat.abs + 5, 1));
        let k = (rest + 1).ilog2();
        (0..k).for_each(|_| e.bypass(1));
        e.bypass(0);
        (0..k)
            .rev()
            .for_each(|i| e.bypass((rest + 1 >> i & 1) as u8));
        e.bypass((level < 0) as u8);
        e.finish()
    }

    #[test]
    fn levels_end_where_16_bits_do() {
        let cat = &LUMA_4X4;
        for (level, ok) in [
            (15, true),
            (-300, true),
            (MAX_LEVEL, true),
            (-MAX_LEVEL - 1, true),
            (MAX_LEVEL + 1, false),
            (MAX_LEVEL + 2, false),
            (-MAX_LEVEL - 2, false),
        ] {
            let data = one_level(cat, level);
            let mut c = Cabac::new(&data, 0, 26, 0).unwrap();
            let mut got = Vec::new();
            let result = levels(&mut c, cat, Map::Index, |i, v| got.push((i, v)));
            if ok {
                assert_eq!((result.ok(), got), (Some(0), vec![(0, level)]));
            } else {
                assert_eq!((result.err(), got), (Some(LEVEL_RANGE), vec![]), "{level}");
            }
        }
    }
}
