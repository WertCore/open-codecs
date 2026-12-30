//! Coefficient reading (section 5.11.39) with dequantisation (section 7.12.3).

use std::ops::Deref;

use crate::cdfs::Cdfs;
use crate::constants::*;
use crate::error::{Error, Result};
use crate::geom::*;
use crate::msac::Msac;
use crate::scan::{scan, Step, LEVEL_STRIDE};
use crate::syntax::{Params, Transform};
use crate::tables::*;

/// Levels go up to this before the Golomb coded rest.
const MOST: usize = NUM_BASE_LEVELS + COEFF_BASE_RANGE + 1;

pub struct Residual {
    /// Levels of the coefficients read so far, two in one: capped at 15 in
    /// the lower byte and at 3 in the upper one, so that the sums for both
    /// contexts take the same additions. Four rows and columns more than a
    /// block has stay zero.
    levels: Box<[u16; LEVEL_STRIDE * 36]>,
    /// Coefficients that are not zero, last one first: place in
    /// [`crate::itx::Coefs`] in the low ten bits, level above, and the sign on
    /// top.
    found: Box<[u32; 1024]>,
    /// DC and AC quantiser of each plane.
    quantiser: [[u32; 2]; 3],
    matrix: [usize; 3],
    /// What the quantisers were made for.
    key: Option<(usize, i32)>,
    limit: u32,
}

impl Residual {
    pub fn new() -> Self {
        Residual {
            levels: Box::new([0; LEVEL_STRIDE * 36]),
            found: Box::new([0; 1024]),
            quantiser: [[0; 2]; 3],
            matrix: [15; 3],
            key: None,
            limit: 0,
        }
    }

    /// Dequantisation functions (section 7.12.2) for a segment and
    /// `CurrentQIndex`.
    pub fn set_quantiser(&mut self, params: &Params, segment: usize, qindex: i32) {
        if self.key == Some((segment, qindex)) {
            return;
        }
        self.key = Some((segment, qindex));
        self.limit = 1 << (7 + params.bit_depth);
        let hdr = &params.hdr;
        let qindex = qindex + params.segment_feature(segment, SEG_LVL_ALT_Q).unwrap_or(0);
        let qindex = qindex.clamp(0, 255);
        let dc = [hdr.delta_q_y_dc, hdr.delta_q_u_dc, hdr.delta_q_v_dc];
        let ac = [0, hdr.delta_q_u_ac, hdr.delta_q_v_ac];
        let depth = (params.bit_depth as usize - 8) >> 1;
        for plane in 0..3 {
            let at = |delta: i32| (qindex + delta).clamp(0, 255) as usize;
            self.quantiser[plane] = [
                DC_QLOOKUP[depth][at(dc[plane])] as u32,
                AC_QLOOKUP[depth][at(ac[plane])] as u32,
            ];
            self.matrix[plane] = if !hdr.using_qmatrix || params.lossless[segment] {
                15
            } else {
                [hdr.qm_y, hdr.qm_u, hdr.qm_v][plane] as usize
            };
        }
    }

    /// Reads the coefficients of a block that has some, and appends them to
    /// `out`. Fills in the rest of `record`. Returns the context byte that the
    /// block leaves.
    pub fn read<D: Deref<Target = [u8]> + Copy>(
        &mut self,
        state: &mut Msac<D>,
        cdf: &mut Cdfs,
        record: &mut Transform,
        size_ctx: usize,
        sign_ctx: usize,
        out: &mut Vec<u32>,
    ) -> Result<u8> {
        let msac = &mut { *state };
        let (size, kind) = (record.size as usize, record.kind as usize);
        let chroma = (record.plane > 0) as usize;
        let class = match kind {
            V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
            H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
            _ => TX_CLASS_2D,
        };
        let eob = read_eob(msac, cdf, size, size_ctx, chroma, class);
        let steps = &scan(size, class)[..eob];
        let count = match class {
            TX_CLASS_2D => self.levels::<D, TX_CLASS_2D>(msac, cdf, steps, size, size_ctx, chroma),
            TX_CLASS_HORIZ => {
                self.levels::<D, TX_CLASS_HORIZ>(msac, cdf, steps, size, size_ctx, chroma)
            }
            _ => self.levels::<D, TX_CLASS_VERT>(msac, cdf, steps, size, size_ctx, chroma),
        };
        let last = steps[eob - 1];
        (record.rows, record.cols) = (last.rows, last.cols);
        for row in self
            .levels
            .chunks_exact_mut(LEVEL_STRIDE)
            .take(last.rows as usize)
        {
            // The whole row, since its length is known.
            row.copy_from_slice(&[0; LEVEL_STRIDE]);
        }

        let plane = record.plane as usize;
        let shift = match size {
            TX_64X64 | TX_32X64 | TX_64X32 => 2,
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
            _ => 0,
        };
        let matrix = (self.matrix[plane] < 15 && kind < IDTX)
            .then(|| &QUANTIZER_MATRIX[self.matrix[plane]][chroma][QM_OFFSET[size]..]);
        // Signs, and what is left of the levels. The coefficient at 0, if there
        // is one, comes first.
        let found = &mut self.found[..count];
        let mut sign_bits = 0;
        let mut rest = found.len();
        if found.last().is_some_and(|coef| coef & 1023 == 0) {
            rest -= 1;
            let negative = msac.bool(&mut cdf.dc_sign[chroma][sign_ctx]);
            sign_bits = if negative { 1 } else { 2 };
            found[rest] |= (negative as u32) << 31;
            if found[rest] << 1 >> 11 == MOST as u32 {
                let level = (golomb(msac)? + MOST as u32 - 1) & 0xF_FFFF;
                found[rest] = (negative as u32) << 31 | level << 10;
                // A level can come out as 0, which has no sign.
                sign_bits = if level > 0 { sign_bits } else { 0 };
            }
        }
        for coef in found[..rest].iter_mut().rev() {
            let negative = msac.bit() as u32;
            if *coef >> 10 == MOST as u32 {
                let level = (golomb(msac)? + MOST as u32 - 1) & 0xF_FFFF;
                *coef = *coef & 1023 | level << 10;
            }
            *coef |= negative << 31;
        }
        *state = *msac;

        let start = out.len();
        out.resize(start + count, 0);
        let (ac, dc) = out[start..].split_at_mut(rest);
        let [dc_quantiser, quantiser] = self.quantiser[plane];
        let sums = if let Some(matrix) = matrix {
            let log2 = tx_w_log2(adjusted_tx_size(size));
            let weigh = |quantiser: u32| {
                move |place: u32| {
                    let raster = (place as usize & 31) << log2 | place as usize >> 5;
                    (quantiser * matrix[raster] as u32 + 16) >> 5
                }
            };
            [
                dequantise(&found[..rest], ac, weigh(quantiser), shift, self.limit),
                dequantise(&found[rest..], dc, weigh(dc_quantiser), shift, self.limit),
            ]
        } else {
            [
                dequantise(&found[..rest], ac, |_| quantiser, shift, self.limit),
                dequantise(&found[rest..], dc, |_| dc_quantiser, shift, self.limit),
            ]
        };
        record.coefs = count as u16;
        record.sum = (sums[0].1 + sums[1].1).min(u16::MAX as u32) as u16;
        Ok((sums[0].0 + sums[1].0).min(63) as u8 | sign_bits << 6)
    }

    /// Reads the levels of all coefficients, last one first, up to [`MOST`].
    /// Returns how many are not zero.
    #[inline(always)]
    fn levels<D: Deref<Target = [u8]>, const CLASS: usize>(
        &mut self,
        msac: &mut Msac<D>,
        cdf: &mut Cdfs,
        steps: &[Step],
        size: usize,
        size_ctx: usize,
        chroma: usize,
    ) -> usize {
        // The first three neighbours count for both contexts. In one-dimensional
        // transforms, the first one is what was just read, if it exists. It is
        // kept in a register, as every step waits for it.
        let near = Near::<CLASS>::PLACES;
        let base_cdfs = &mut cdf.coeff_base[size_ctx][chroma];
        let range_cdfs = &mut cdf.coeff_br[size_ctx.min(TX_32X32)][chroma];
        let last = steps.len() - 1;
        let area = tx_w(adjusted_tx_size(size)) * tx_h(adjusted_tx_size(size));
        let (mut count, mut previous) = (0, 0u16);
        for (index, step) in steps.iter().enumerate().rev() {
            let place = step.at as usize;
            let window: &[u16; REACH] = self.levels[place..place + REACH]
                .try_into()
                .expect("the length is constant");
            let first = if CLASS == TX_CLASS_2D {
                window[near[0]]
            } else {
                previous & step.follows
            };
            let three = window[near[1]] + window[near[2]] + first;
            let mut level = if index == last {
                let ctx = match index {
                    0 => 0,
                    i if i <= area / 8 => 1,
                    i if i <= area / 4 => 2,
                    _ => 3,
                };
                1 + msac.symbol4(&mut cdf.coeff_base_eob[size_ctx][chroma][ctx], 3)
            } else {
                let sum = (window[near[3]] + window[near[4]] + three) >> 8;
                let ctx = if CLASS == TX_CLASS_2D && index == 0 {
                    0
                } else {
                    step.base as usize + ((sum as usize + 1) >> 1).min(4)
                };
                msac.symbol4(&mut base_cdfs[ctx], 4)
            };
            if level > NUM_BASE_LEVELS {
                let ctx = step.range as usize + (((three & 0xff) as usize + 1) >> 1).min(6);
                let cdf = &mut range_cdfs[ctx];
                for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
                    let more = msac.symbol4(cdf, 4);
                    level += more;
                    if more < BR_CDF_SIZE - 1 {
                        break;
                    }
                }
            }
            previous = (level | level.min(3) << 8) as u16;
            self.levels[place] = previous;
            // Whether a level is zero is hard to predict, so there is no branch
            // on it: a zero is overwritten by what comes next.
            self.found[count & 1023] = step.place as u32 | (level as u32) << 10;
            count += (level != 0) as usize;
        }
        count
    }
}

/// Dequantises coefficients into the form of [`Records::coefs`]. Returns the
/// sums of their levels and of the magnitudes of the results.
///
/// [`Records::coefs`]: crate::syntax::Records::coefs
#[inline(always)]
fn dequantise(
    found: &[u32],
    out: &mut [u32],
    quantiser: impl Fn(u32) -> u32,
    shift: u32,
    limit: u32,
) -> (u32, u32) {
    let (mut levels, mut sum) = (0u32, 0u32);
    for (out, &coef) in out.iter_mut().zip(found) {
        let (place, level, negative) = (coef & 1023, coef << 1 >> 11, coef >> 31);
        // There are at most 1024 levels of 20 bits, and values of 20.
        levels = levels.wrapping_add(level);
        // Of the product, the lower 24 bits count.
        let value = (level.wrapping_mul(quantiser(place)) & 0xFF_FFFF) >> shift;
        let value = value.min(limit - 1 + negative);
        sum = sum.wrapping_add(value);
        *out = ((value ^ negative.wrapping_neg()).wrapping_add(negative)) << 10 | place;
    }
    (levels, sum)
}

/// Where the neighbours of a level are that its contexts depend on.
struct Near<const CLASS: usize>;

impl<const CLASS: usize> Near<CLASS> {
    const PLACES: [usize; 5] = {
        const fn at(row: usize, col: usize) -> usize {
            row * LEVEL_STRIDE + col
        }
        match CLASS {
            TX_CLASS_2D => [at(0, 1), at(1, 0), at(1, 1), at(0, 2), at(2, 0)],
            TX_CLASS_HORIZ => [at(1, 0), at(0, 1), at(0, 2), at(0, 3), at(0, 4)],
            _ => [at(0, 1), at(1, 0), at(2, 0), at(3, 0), at(4, 0)],
        }
    };
}

/// From a level to past the furthest of its neighbours.
const REACH: usize = 4 * LEVEL_STRIDE + 1;

/// `eob_pt` and what follows it: the number of coefficients up to the last
/// one that is not zero.
#[inline(always)]
fn read_eob<D: Deref<Target = [u8]>>(
    msac: &mut Msac<D>,
    cdf: &mut Cdfs,
    size: usize,
    size_ctx: usize,
    chroma: usize,
    class: usize,
) -> usize {
    let one = (class != TX_CLASS_2D) as usize;
    let bits = match tx_w_log2(size).min(5) + tx_h_log2(size).min(5) - 4 {
        0 => msac.symbol(&mut cdf.eob_pt_16[chroma][one], 5),
        1 => msac.symbol(&mut cdf.eob_pt_32[chroma][one], 6),
        2 => msac.symbol(&mut cdf.eob_pt_64[chroma][one], 7),
        3 => msac.symbol(&mut cdf.eob_pt_128[chroma][one], 8),
        4 => msac.symbol(&mut cdf.eob_pt_256[chroma][one], 9),
        5 => msac.symbol(&mut cdf.eob_pt_512[chroma], 10),
        _ => msac.symbol(&mut cdf.eob_pt_1024[chroma], 11),
    };
    if bits < 2 {
        return bits + 1;
    }
    // 2^(bits - 1) + 1 and more, with the highest bit of the rest adapted.
    let high = msac.bool(&mut cdf.eob_extra[size_ctx][chroma][bits - 2]) as usize;
    let rest = msac.literal(bits as u32 - 2) as usize;
    (1 << (bits - 1)) + 1 + (high << (bits - 2)) + rest
}

/// `read_golomb()`, plus one.
#[inline(always)]
fn golomb<D: Deref<Target = [u8]>>(msac: &mut Msac<D>) -> Result<u32> {
    let mut length = 0;
    while !msac.bit() {
        length += 1;
        // Levels keep 20 bits, so a longer code has no meaning.
        if length == 20 {
            return Err(Error::Invalid("coefficient level overflow"));
        }
    }
    Ok(1 << length | msac.literal(length))
}
