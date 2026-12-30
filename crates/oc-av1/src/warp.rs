//! Warped motion models (sections 7.11.3.6, 7.11.3.8 and 7.10.4).

use crate::constants::*;
use crate::syntax::Mv;
use crate::tables::DIV_LUT;

const ONE: i32 = 1 << WARPEDMODEL_PREC_BITS;

pub fn round2_signed(x: i64, n: u32) -> i64 {
    let half = (1i64 << n) >> 1;
    if x < 0 {
        -((half - x) >> n)
    } else {
        (x + half) >> n
    }
}

/// `resolve_divisor()`: a shift and a factor that stand for `1 / d`.
fn resolve_divisor(d: i64) -> (u32, i64) {
    let magnitude = d.unsigned_abs() as i64;
    let n = 63 - magnitude.max(1).leading_zeros();
    let e = magnitude - (1i64 << n);
    let f = if n > DIV_LUT_BITS {
        (e + (1i64 << (n - DIV_LUT_BITS - 1))) >> (n - DIV_LUT_BITS)
    } else {
        e << (DIV_LUT_BITS - n)
    };
    let factor = DIV_LUT[(f as usize).min(256)] as i64;
    (n + DIV_LUT_PREC_BITS, if d < 0 { -factor } else { factor })
}

/// `setup_shear()`: alpha, beta, gamma and delta, or `None` if the model is
/// not a valid warp.
pub fn shear(params: &[i32; 6]) -> Option<[i32; 4]> {
    let clamp = |v: i64| v.clamp(i16::MIN as i64, i16::MAX as i64);
    let (shift, factor) = resolve_divisor(params[2] as i64);
    let v = (params[4] as i64) << WARPEDMODEL_PREC_BITS;
    let w = params[3] as i64 * params[4] as i64;
    // The specification keeps these in 32 bits.
    let gamma = round2_signed(v.wrapping_mul(factor), shift) as i32;
    let delta = params[5]
        .wrapping_sub(round2_signed(w.wrapping_mul(factor), shift) as i32)
        .wrapping_sub(ONE);
    let exact = [
        (params[2] as i64) - ONE as i64,
        params[3] as i64,
        gamma as i64,
        delta as i64,
    ];
    let reduced = exact.map(|v| {
        (round2_signed(clamp(v), WARP_PARAM_REDUCE_BITS) as i32) << WARP_PARAM_REDUCE_BITS
    });
    let [alpha, beta, gamma, delta] = reduced;
    let valid = 4 * alpha.abs() + 7 * beta.abs() < ONE && 4 * gamma.abs() + 4 * delta.abs() < ONE;
    valid.then_some(reduced)
}

/// A pair of positions, in eighths of a sample: in this frame and, moved by
/// the vector of the block there, in the reference.
#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub y: i32,
    pub x: i32,
    pub mv: Mv,
}

/// `warp_estimation()`: the model that fits the samples best, for the block
/// with its middle at (`mid_x`, `mid_y`) and vector `mv`.
pub fn estimate(samples: &[Sample], mid_y: i32, mid_x: i32, mv: Mv) -> Option<[i32; 6]> {
    let product = |a: i64, b: i64| ((a * b) >> 2) + (a + b);
    let (mut a00, mut a01, mut a11) = (0i64, 0i64, 0i64);
    let (mut bx0, mut bx1, mut by0, mut by1) = (0i64, 0i64, 0i64, 0i64);
    for sample in samples {
        let sy = (sample.y - mid_y * 8) as i64;
        let sx = (sample.x - mid_x * 8) as i64;
        let dy = sy + sample.mv.y as i64 - mv.y as i64;
        let dx = sx + sample.mv.x as i64 - mv.x as i64;
        if (sx - dx).abs() < LS_MV_MAX as i64 && (sy - dy).abs() < LS_MV_MAX as i64 {
            a00 += product(sx, sx) + 8;
            a01 += product(sx, sy) + 4;
            a11 += product(sy, sy) + 8;
            bx0 += product(sx, dx) + 8;
            bx1 += product(sy, dx) + 4;
            by0 += product(sx, dy) + 4;
            by1 += product(sy, dy) + 8;
        }
    }
    let det = a00 * a11 - a01 * a01;
    if det == 0 {
        return None;
    }
    let (shift, mut factor) = resolve_divisor(det);
    let mut shift = shift as i32 - WARPEDMODEL_PREC_BITS as i32;
    if shift < 0 {
        factor <<= -shift;
        shift = 0;
    }
    let limit = WARPEDMODEL_NONDIAGAFFINE_CLAMP - 1;
    let solve = |v: i64, middle: i32| {
        (round2_signed(v.wrapping_mul(factor), shift as u32) as i32)
            .clamp(middle - limit, middle + limit)
    };
    let p2 = solve(a11 * bx0 - a01 * bx1, ONE);
    let p3 = solve(-a01 * bx0 + a00 * bx1, 0);
    let p4 = solve(a11 * by0 - a01 * by1, 0);
    let p5 = solve(-a01 * by0 + a00 * by1, ONE);
    let (mx, my) = (mid_x as i64, mid_y as i64);
    let offset = |mv: i16, a: i32, b: i32| {
        let v = mv as i64 * (1 << (WARPEDMODEL_PREC_BITS - 3)) - (mx * a as i64 + my * b as i64);
        v.clamp(-WARPEDMODEL_TRANS_CLAMP, WARPEDMODEL_TRANS_CLAMP - 1) as i32
    };
    Some([
        offset(mv.x, p2 - ONE, p3),
        offset(mv.y, p4, p5 - ONE),
        p2,
        p3,
        p4,
        p5,
    ])
}
