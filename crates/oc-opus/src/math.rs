//! Functions whose results are the same on every platform, which those of the
//! system's library are not. They are exact to the precision of `f32`.

use std::f64::consts::{FRAC_PI_2, LN_2};

/// The sum of x^n / n! for every second n from `first`, with alternating signs.
fn series(x: f64, first: u32) -> f64 {
    let square = x * x;
    let mut term = if first == 0 { 1.0 } else { x };
    let mut sum = term;
    for n in 1..10 {
        let at = f64::from(2 * n + first);
        term *= -square / (at * (at - 1.0));
        sum += term;
    }
    sum
}

/// The sine of an angle in radians, for angles that are not large.
pub fn sin(x: f64) -> f64 {
    cos(x - FRAC_PI_2)
}

pub fn cos(x: f64) -> f64 {
    let quarters = (x / FRAC_PI_2).round();
    let rest = x - quarters * FRAC_PI_2;
    match quarters.rem_euclid(4.0) as u32 {
        0 => series(rest, 0),
        1 => -series(rest, 1),
        2 => -series(rest, 0),
        _ => series(rest, 1),
    }
}

/// 2 to the power of `x`.
pub fn exp2(x: f32) -> f32 {
    let x = f64::from(x).clamp(-200.0, 200.0);
    let whole = x.round();
    let rest = (x - whole) * LN_2;
    let (mut term, mut sum) = (1.0, 1.0);
    for n in 1..12 {
        term *= rest / f64::from(n);
        sum += term;
    }
    (sum * f64::from_bits(((1023 + whole as i64) as u64) << 52)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearly_the_same_as_the_library() {
        for n in -4000..4000 {
            let x = f64::from(n) * 0.01;
            assert!((sin(x) - x.sin()).abs() < 1e-13);
            assert!((cos(x) - x.cos()).abs() < 1e-13);
            let (ours, exact) = (f64::from(exp2(x as f32)), f64::from(x as f32).exp2());
            assert!((ours / exact - 1.0).abs() < 6.1e-8, "{x}");
        }
        assert_eq!(exp2(-1000.0), 0.0);
        assert_eq!((exp2(3.0), exp2(-2.0)), (8.0, 0.25));
    }
}
