//! Coefficient tokens (RFC 6386 section 13).

use crate::booldec::BoolDecoder;
use crate::probs::{BT_UV, BT_Y2, BT_Y_AC, BT_Y_NOY2};
use crate::tables::{
    CATEGORY_BASE, COEF_BANDS, PCAT1, PCAT2, PCAT3, PCAT4, PCAT5, PCAT6, ZIGZAG,
};

/// Where the blocks of a macroblock are: 16 Y, 4 U, 4 V, and Y2.
pub const U: usize = 16;
pub const V: usize = 20;
pub const Y2: usize = 24;

/// Whether the last blocks of a macroblock had any token but their end: four of
/// Y, two each of U and V, and Y2. RFC 6386 asks for a coefficient that is not
/// zero, and says that a block with tokens has one. In blocks with nothing but
/// zeros, up to the last place, libvpx goes by the tokens.
pub type Context = [u8; 9];

pub type CoeffProbs = [[[[u8; 11]; 3]; 8]; 4];

/// The levels of one macroblock, before dequantisation.
#[derive(Default)]
pub struct Levels {
    /// In raster order within each block. All zero between macroblocks.
    pub levels: [[i16; 16]; 25],
    /// Blocks with a coefficient that is not zero.
    pub coded: u32,
    /// Those with one that is not the first.
    pub ac: u32,
    /// Largest sum of the absolute levels of a block, for luma and chroma.
    pub sum: [u32; 2],
}

impl Levels {
    /// Forgets the last macroblock.
    #[inline(always)]
    pub fn clear(&mut self) {
        let mut coded = self.coded;
        while coded != 0 {
            self.levels[coded.trailing_zeros() as usize] = [0; 16];
            coded &= coded - 1;
        }
        self.coded = 0;
        self.ac = 0;
        self.sum = [0; 2];
    }

    /// Reads all blocks of a macroblock (section 13.3), given the contexts
    /// from above and from the left, and leaves those for the next ones.
    /// Returns whether there was any token but the ends of the blocks, which
    /// the loop filter wants to know (section 15.1).
    #[inline(never)]
    pub fn read(
        &mut self,
        dec: &mut BoolDecoder,
        probs: &CoeffProbs,
        has_y2: bool,
        above: &mut Context,
        left: &mut Context,
    ) -> bool {
        // A copy can stay in registers.
        let mut d = dec.clone();
        let (mut coded, mut ac, mut any) = (0, 0, false);
        let mut luma = 0;
        let (kind, first) = if has_y2 {
            let ctx = (above[8] + left[8]) as usize;
            let (end, sum) = read_block(&mut d, &probs[BT_Y2], 0, ctx, &mut self.levels[Y2]);
            let some = sum != 0;
            any = end > 0;
            (above[8], left[8]) = (any as u8, any as u8);
            coded |= (some as u32) << Y2;
            ac |= ((some && end > 1) as u32) << Y2;
            (BT_Y_AC, 1)
        } else {
            (BT_Y_NOY2, 0)
        };
        let probs_y = &probs[kind];
        for y in 0..4 {
            let mut l = left[y];
            for x in 0..4 {
                let i = 4 * y + x;
                let ctx = (above[x] + l) as usize;
                let (end, sum) = read_block(&mut d, probs_y, first, ctx, &mut self.levels[i]);
                let some = sum != 0;
                l = (end > first) as u8;
                above[x] = l;
                coded |= (some as u32) << i;
                ac |= ((some && end > 1) as u32) << i;
                any |= end > first;
                luma = sum.max(luma);
            }
            left[y] = l;
        }
        let mut chroma = 0;
        for y in 0..4 {
            // Two rows of U and two of V.
            let (row, at) = (4 + y, 4 + y / 2 * 2);
            let mut l = left[row];
            for x in 0..2 {
                let i = U + 2 * y + x;
                let ctx = (above[at + x] + l) as usize;
                let (end, sum) = read_block(&mut d, &probs[BT_UV], 0, ctx, &mut self.levels[i]);
                let some = sum != 0;
                l = (end > 0) as u8;
                above[at + x] = l;
                coded |= (some as u32) << i;
                ac |= ((some && end > 1) as u32) << i;
                any |= end > 0;
                chroma = sum.max(chroma);
            }
            left[row] = l;
        }
        *dec = d;
        (self.coded, self.ac, self.sum) = (coded, ac, [luma, chroma]);
        any
    }
}

/// Reads one block (section 13.3) from coefficient `first` on, which is not in
/// place yet. Returns where its tokens end and the sum of its absolute levels.
/// These do not exceed 2114, the largest of the last category.
#[inline(always)]
fn read_block(
    dec: &mut BoolDecoder,
    probs: &[[[u8; 11]; 3]; 8],
    first: usize,
    ctx: usize,
    levels: &mut [i16; 16],
) -> (usize, u32) {
    let mut sum = 0;
    let mut pos = first;
    let mut p = &probs[COEF_BANDS[pos & 15]][ctx];
    // The tree of section 13.2, where no end can follow a zero.
    'block: while dec.read(p[0]) {
        while !dec.read(p[1]) {
            pos += 1;
            if pos == 16 {
                break 'block;
            }
            p = &probs[COEF_BANDS[pos & 15]][0];
        }
        let level = if !dec.read(p[2]) {
            1
        } else {
            large_level(dec, p)
        };
        sum += level as u32;
        let negative = dec.read(128);
        levels[ZIGZAG[pos & 15] & 15] = if negative { -level } else { level };
        pos += 1;
        if pos == 16 {
            break;
        }
        p = &probs[COEF_BANDS[pos & 15]][if level == 1 { 1 } else { 2 }];
    }
    (pos, sum)
}

/// The rest of a token for a level above one, and its extra bits.
#[inline(always)]
fn large_level(dec: &mut BoolDecoder, p: &[u8; 11]) -> i16 {
    if !dec.read(p[3]) {
        return if !dec.read(p[4]) {
            2
        } else {
            3 + dec.read(p[5]) as i16
        };
    }
    let (category, extra): (usize, &[u8]) = if !dec.read(p[6]) {
        [(0, &PCAT1[..]), (1, &PCAT2[..])][dec.read(p[7]) as usize]
    } else if !dec.read(p[8]) {
        [(2, &PCAT3[..]), (3, &PCAT4[..])][dec.read(p[9]) as usize]
    } else {
        [(4, &PCAT5[..]), (5, &PCAT6[..])][dec.read(p[10]) as usize]
    };
    let bits = extra
        .iter()
        .fold(0, |bits, &prob| 2 * bits + dec.read(prob) as i16);
    CATEGORY_BASE[category] as i16 + bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::booldec::treed_read;
    use crate::spec_tables::DEFAULT_COEFF_PROBS;

    /// The token tree of section 13.2. Values: 0..=4 = DCT_0..DCT_4,
    /// 5..=10 = cat1..cat6, 11 = EOB.
    const COEFF_TREE: [i32; 22] = [
        -11, 2, 0, 4, -1, 6, 8, 12, -2, 10, -3, -4, 14, 16, -5, -6, 18, 20, -7, -8, -9, -10,
    ];

    /// The same with that tree, as section 13.3 describes it.
    fn by_the_tree(
        dec: &mut BoolDecoder,
        probs: &[[[u8; 11]; 3]; 8],
        first: usize,
        mut ctx: usize,
    ) -> (usize, [i16; 16]) {
        let mut out = [0; 16];
        let mut pos = first;
        let mut after_zero = false;
        while pos < 16 {
            let p = &probs[COEF_BANDS[pos]][ctx];
            let token = if after_zero {
                // Without the branch to the end: a tree that starts at 2.
                let tree: Vec<i32> = COEFF_TREE[2..]
                    .iter()
                    .map(|&v| if v > 0 { v - 2 } else { v })
                    .collect();
                treed_read(dec, &tree, &p[1..])
            } else {
                treed_read(dec, &COEFF_TREE, p)
            };
            if token == 11 {
                break;
            }
            let extra: &[u8] = match token {
                5 => &PCAT1,
                6 => &PCAT2,
                7 => &PCAT3,
                8 => &PCAT4,
                9 => &PCAT5,
                10 => &PCAT6,
                _ => &[],
            };
            let bits = extra.iter().fold(0, |v, &p| 2 * v + dec.read_bool(p) as i32);
            let level = match token {
                0..=4 => token as i32,
                _ => CATEGORY_BASE[token as usize - 5] + bits,
            };
            let negative = level != 0 && dec.read_bool(128) == 1;
            out[ZIGZAG[pos]] = if negative { -level } else { level } as i16;
            after_zero = level == 0;
            ctx = level.min(2) as usize;
            pos += 1;
        }
        (pos, out)
    }

    #[test]
    fn blocks_match_the_token_tree() {
        let mut x = 9u32;
        let mut random = || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        };
        let mut ends = [0; 17];
        for round in 0..20_000 {
            let data: Vec<u8> = (0..random() % 60).map(|_| random()).collect();
            let mut probs = DEFAULT_COEFF_PROBS[round % 4];
            if round % 3 == 0 {
                probs = probs.map(|v| v.map(|v| v.map(|_| random())));
            }
            let (first, ctx) = (round / 4 % 2, round % 3);
            let (mut a, mut b) = (BoolDecoder::new(&data), BoolDecoder::new(&data));
            for _ in 0..4 {
                let mut levels = [0; 16];
                let (end, sum) = read_block(&mut a, &probs, first, ctx, &mut levels);
                let expected = by_the_tree(&mut b, &probs, first, ctx);
                assert_eq!((end, levels), expected);
                assert_eq!(sum, levels.iter().map(|v| v.unsigned_abs() as u32).sum::<u32>());
                assert_eq!(a.read_literal(8), b.read_literal(8));
                ends[end] += 1;
            }
        }
        assert!(ends[1..].iter().all(|&n| n > 10), "{ends:?}");
    }
}
