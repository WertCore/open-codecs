//! The adaptive linear predictor.
//!
//! Every residual is added to a prediction from the samples before it, and its
//! sign then moves the coefficients by one. A sample depends on the one before,
//! so a single channel cannot be spread over a vector. The kernels in `simd`
//! instead do all coefficients of a sample at once, and two channels in turns.

mod simd;

/// The order that stands for "the sample before" instead of coefficients.
pub const DELTA_ORDER: usize = 31;

/// What a channel's header says about its predictor.
#[derive(Clone, Copy, Debug, Default)]
pub struct Predictor {
    pub shift: u32,
    pub order: usize,
    /// The weight of the last sample first.
    pub coefs: [i32; DELTA_ORDER],
}

/// `value` in the two's complement of `bits` bits, 1 to 32.
#[inline(always)]
pub fn wrap(value: i32, bits: u32) -> i32 {
    let unused = 32 - bits;
    (value << unused) >> unused
}

/// Undoes a first order difference, in place.
pub fn accumulate(x: &mut [i32], bits: u32) {
    let mut last = 0;
    for x in x {
        last = wrap(x.wrapping_add(last), bits);
        *x = last;
    }
}

/// Turns the residuals of one channel into samples of `bits` bits, in place.
pub fn restore(predictor: &Predictor, x: &mut [i32], bits: u32, simd: bool) {
    let Some(start) = warm_up(predictor, x, bits) else {
        return;
    };
    if !(simd && simd::restore(predictor, x, start, bits)) {
        restore_scalar(predictor, x, start, bits);
    }
}

/// [`restore`] for two channels of the same length.
pub fn restore_pair(
    predictors: &[Predictor; 2],
    x: &mut [i32],
    y: &mut [i32],
    bits: u32,
    simd: bool,
) {
    let [p, q] = predictors;
    match (warm_up(p, x, bits), warm_up(q, y, bits)) {
        (Some(from), Some(other))
            if simd && simd::restore_pair(predictors, x, y, [from, other], bits) => {}
        (start, other) => {
            for (predictor, x, start) in [(p, x, start), (q, y, other)] {
                let Some(start) = start else { continue };
                if !(simd && simd::restore(predictor, x, start, bits)) {
                    restore_scalar(predictor, x, start, bits);
                }
            }
        }
    }
}

/// Restores the samples before the predictor has enough of them. Returns
/// where it starts, or `None` if it has nothing to do.
fn warm_up(predictor: &Predictor, x: &mut [i32], bits: u32) -> Option<usize> {
    let start = match predictor.order {
        0 => return None,
        DELTA_ORDER => x.len(),
        order => x.len().min(order + 1),
    };
    // The first residual is the sample itself.
    let mut last = 0;
    for (i, x) in x[..start].iter_mut().enumerate() {
        last = if i == 0 {
            *x
        } else {
            wrap(x.wrapping_add(last), bits)
        };
        *x = last;
    }
    (start < x.len()).then_some(start)
}

fn restore_scalar(predictor: &Predictor, x: &mut [i32], start: usize, bits: u32) {
    let Predictor { shift, order, .. } = *predictor;
    let mut store = predictor.coefs;
    // Oldest sample first from here on.
    store[..order].reverse();
    let coefs = &mut store[..order];
    let round = (1 << shift) >> 1;
    for i in start..x.len() {
        let residual = x[i];
        let base = x[i - order - 1];
        let past = &x[i - order..i];
        let sum = past.iter().zip(coefs.iter()).fold(0i32, |sum, (&s, &c)| {
            sum.wrapping_add(c.wrapping_mul(s.wrapping_sub(base)))
        });
        adapt(coefs, past, base, residual, shift);
        let predicted = sum.wrapping_add(round) >> shift;
        x[i] = wrap(predicted.wrapping_add(residual).wrapping_add(base), bits);
    }
}

/// Moves the coefficients, oldest sample first, one step towards what would
/// have made the residual smaller, until that makes up for the residual.
#[inline(always)]
fn adapt(coefs: &mut [i32], past: &[i32], base: i32, residual: i32, shift: u32) {
    let direction = residual.signum();
    if direction == 0 {
        return;
    }
    let mut left = residual;
    for (weight, (&s, coef)) in (1..).zip(past.iter().zip(coefs)) {
        let diff = base.wrapping_sub(s);
        let sign = diff.signum() * direction;
        *coef = (*coef - sign) as i16 as i32;
        let step = diff.wrapping_mul(sign) >> shift;
        left = left.wrapping_sub(step.wrapping_mul(weight));
        if left.wrapping_mul(direction) <= 0 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worked example of the format description.
    #[test]
    fn adapts_as_the_example_does() {
        let mut p = Predictor {
            shift: 9,
            order: 4,
            ..Default::default()
        };
        p.coefs[..4].copy_from_slice(&[1446, -1725, 1072, -305]);
        let residuals = [32, 7, 4, 2, -1, -1, -1, -4, -1, -4, -2];
        let samples = [32, 39, 43, 45, 44, 40, 34, 25, 15, 4, -7];
        let mut x = residuals;
        restore(&p, &mut x, 17, true);
        assert_eq!(x, samples);
        let mut x = residuals;
        warm_up(&p, &mut x, 17);
        restore_scalar(&p, &mut x, 5, 17);
        assert_eq!(x, samples);
    }

    struct Rng(u64);
    impl Rng {
        fn bits(&mut self, n: u32) -> i32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 as i64) >> (64 - n)) as i32
        }
    }

    /// Every kernel against the scalar code: all orders, shifts and widths,
    /// small and extreme residuals and coefficients.
    #[test]
    fn kernels_match_the_scalar_code() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let runs = if cfg!(debug_assertions) { 3000 } else { 30000 };
        for run in 0..runs {
            let bits = [16, 17, 20, 21, 24, 25, 31, 32][rng.bits(4) as usize & 7];
            let len = 1 + (rng.bits(12) & if run % 8 == 0 { 511 } else { 63 }) as usize;
            let size = 1 + rng.bits(12) as u32 % bits;
            let weight = 1 + rng.bits(12) as u32 % 16;
            let mut one = || {
                let mut p = Predictor {
                    shift: rng.bits(8) as u32 & 15,
                    order: match rng.bits(9) as usize & 7 {
                        0 => rng.bits(9) as usize & 31,
                        1 | 2 => 8,
                        3 | 4 => 4,
                        n => n,
                    },
                    ..Default::default()
                };
                for c in &mut p.coefs[..p.order] {
                    *c = rng.bits(weight);
                }
                let x: Vec<i32> = (0..len).map(|_| rng.bits(size)).collect();
                (p, x)
            };
            let ((p, x), (q, y)) = (one(), one());
            let expect = |p: &Predictor, x: &[i32]| {
                let mut x = x.to_vec();
                if let Some(start) = warm_up(p, &mut x, bits) {
                    restore_scalar(p, &mut x, start, bits);
                }
                x
            };
            let (want_x, want_y) = (expect(&p, &x), expect(&q, &y));
            let mut got = x.clone();
            restore(&p, &mut got, bits, true);
            assert_eq!(
                got, want_x,
                "order {} shift {} bits {bits}",
                p.order, p.shift
            );
            let (mut x, mut y) = (x, y);
            restore_pair(&[p, q], &mut x, &mut y, bits, true);
            assert!(
                x == want_x && y == want_y,
                "orders {} {} bits {bits}",
                p.order,
                q.order
            );
        }
    }
}
