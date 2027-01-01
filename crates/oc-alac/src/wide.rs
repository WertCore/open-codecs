//! The decoder for what the fast one is not made for: samples of 33 bits, which
//! the difference of two 32-bit channels takes, samples of no bits, and a Rice
//! limit of 0. Nothing is known to write these, so this is only as the format
//! is described, one thing after the other, in numbers that cannot overflow.

use oc_bitstream::BitReader;

use crate::predict::{Predictor, DELTA_ORDER};
use crate::residual::{Params, ESCAPE, RUN_BELOW};
use crate::{Error, Result};

/// `value` in the two's complement of `bits` bits, 0 to 33.
pub fn wrap(value: i64, bits: u32) -> i64 {
    if bits == 0 {
        return 0;
    }
    value << (64 - bits) >> (64 - bits)
}

fn code(bits: &mut BitReader, k: u32, unit: u64, escape_bits: u32) -> Result<u64> {
    let mut ones = 0;
    while ones < ESCAPE && bits.flag()? {
        ones += 1;
    }
    if ones == ESCAPE {
        return Ok(bits.u64(escape_bits)?);
    }
    let whole = u64::from(ones) * unit;
    if k == 0 {
        return Ok(u64::from(ones));
    }
    // A remainder of 0 has one bit less than the others.
    if bits.u(k - 1)? == 0 {
        return Ok(whole);
    }
    bits.set_bit_pos(bits.bit_pos() - (k as usize - 1));
    Ok(whole + u64::from(bits.u(k)?) - 1)
}

/// Reads the residuals of a channel. See `residual::read`.
pub fn read(bits: &mut BitReader, params: &Params, out: &mut [i64]) -> Result<()> {
    let mult = params.history_mult;
    let limit = params.max_rice.min(16);
    let mut history = params.initial_history;
    let mut after_run = 0;
    let mut i = 0;
    while i < out.len() {
        let k = ((history >> 9) + 3).ilog2().min(limit);
        let value = code(bits, k, (1 << k) - 1, params.escape_bits)? + after_run;
        after_run = 0;
        out[i] = (value >> 1) as i64 ^ -((value & 1) as i64);
        i += 1;
        if value > 0xffff {
            history = 0xffff;
            continue;
        }
        // In 32 bits, as in `residual`.
        history = history
            .wrapping_sub(history.wrapping_mul(mult) >> 9)
            .wrapping_add((value as u32).wrapping_mul(mult));
        if history < RUN_BELOW && i < out.len() {
            let k = history.leading_zeros() - 24 + ((history + 16) >> 6);
            let unit = (1 << k.min(limit)) - 1;
            // Without a limit there is no remainder either.
            let run = code(bits, if limit == 0 { 0 } else { k }, unit, 16)?;
            let zeros = out.get_mut(i..i + run as usize);
            zeros
                .ok_or(Error::Malformed("a run of zeros goes past the packet"))?
                .fill(0);
            i += run as usize;
            history = 0;
            after_run = 1;
        }
    }
    Ok(())
}

/// Turns residuals into samples of `bits` bits.
pub fn restore(p: &Predictor, x: &mut [i64], bits: u32) {
    if p.order == 0 {
        return;
    }
    let mut coefs = p.coefs;
    for i in 1..x.len() {
        let residual = x[i];
        if i <= p.order || p.order == DELTA_ORDER {
            x[i] = wrap(x[i - 1] + residual, bits);
            continue;
        }
        let base = x[i - p.order - 1];
        let past = &x[i - p.order..i];
        // The coefficients start with that of the last sample.
        let pairs = past.iter().rev().zip(&coefs);
        let sum: i64 = pairs.map(|(s, &c)| i64::from(c) * (s - base)).sum();
        let sample = (sum + (1 << p.shift >> 1) >> p.shift) + residual + base;
        let direction = residual.signum();
        let mut left = residual;
        for (weight, s) in (1..).zip(past) {
            if left * direction <= 0 {
                break;
            }
            let diff = base - s;
            let sign = diff.signum() * direction;
            let coef = &mut coefs[p.order - weight];
            *coef = (*coef - sign as i32) as i16 as i32;
            left -= (diff * sign >> p.shift) * weight as i64;
        }
        x[i] = wrap(sample, bits);
    }
}
