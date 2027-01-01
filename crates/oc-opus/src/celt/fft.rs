//! Complex Fourier transforms of 60, 120, 240 and 480 points.
//!
//! A transform of 4 m points is four of m points, whose inputs are interleaved,
//! and a last step that joins them. The four are calculated at once, one in each
//! lane of a vector.

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

use crate::math::{cos, sin};

/// The most points.
pub const MOST: usize = 480;

/// Four numbers that go through the same steps.
#[derive(Clone, Copy, Default)]
#[repr(align(16))]
struct Lanes([f32; 4]);

macro_rules! each_lane {
    ($name:ident, $method:ident, $operator:tt) => {
        impl $name for Lanes {
            type Output = Lanes;
            #[inline(always)]
            fn $method(self, other: Lanes) -> Lanes {
                let (a, b) = (self.0, other.0);
                Lanes([a[0] $operator b[0], a[1] $operator b[1], a[2] $operator b[2], a[3] $operator b[3]])
            }
        }
    };
}
each_lane!(Add, add, +);
each_lane!(Sub, sub, -);
each_lane!(Mul, mul, *);

impl Mul<f32> for Lanes {
    type Output = Lanes;
    #[inline(always)]
    fn mul(self, factor: f32) -> Lanes {
        self * Lanes([factor; 4])
    }
}

/// A complex number in each lane.
#[derive(Clone, Copy, Default)]
struct Complex {
    re: Lanes,
    im: Lanes,
}

impl Complex {
    #[inline(always)]
    fn plus(self, other: Complex) -> Complex {
        Complex {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline(always)]
    fn minus(self, other: Complex) -> Complex {
        Complex {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline(always)]
    fn scaled(self, factor: f32) -> Complex {
        Complex {
            re: self.re * factor,
            im: self.im * factor,
        }
    }

    /// Times -i.
    #[inline(always)]
    fn turned(self) -> Complex {
        Complex {
            re: self.im,
            im: Lanes([0.0; 4]) - self.re,
        }
    }

    #[inline(always)]
    fn times(self, (re, im): (f32, f32)) -> Complex {
        Complex {
            re: self.re * re - self.im * im,
            im: self.re * im + self.im * re,
        }
    }
}

/// The transforms of 2, 3, 4 and 5 points.
trait Radix<const R: usize> {
    fn transform(x: [Complex; R]) -> [Complex; R];
}

struct Small;

impl Radix<2> for Small {
    #[inline(always)]
    fn transform([a, b]: [Complex; 2]) -> [Complex; 2] {
        [a.plus(b), a.minus(b)]
    }
}

impl Radix<3> for Small {
    #[inline(always)]
    fn transform([a, b, c]: [Complex; 3]) -> [Complex; 3] {
        const SINE: f32 = 0.866_025_4;
        let sum = b.plus(c);
        let middle = a.minus(sum.scaled(0.5));
        let turned = b.minus(c).scaled(SINE).turned();
        [a.plus(sum), middle.plus(turned), middle.minus(turned)]
    }
}

impl Radix<4> for Small {
    #[inline(always)]
    fn transform([a, b, c, d]: [Complex; 4]) -> [Complex; 4] {
        let (even, odd) = (a.plus(c), b.plus(d));
        let (even_difference, turned) = (a.minus(c), b.minus(d).turned());
        [
            even.plus(odd),
            even_difference.plus(turned),
            even.minus(odd),
            even_difference.minus(turned),
        ]
    }
}

impl Radix<5> for Small {
    #[inline(always)]
    fn transform([a, b, c, d, e]: [Complex; 5]) -> [Complex; 5] {
        // Of 72 and 144 degrees.
        const COSINES: [f32; 2] = [0.309_017, -0.809_017];
        const SINES: [f32; 2] = [0.951_056_5, 0.587_785_25];
        let (outer, inner) = (b.plus(e), c.plus(d));
        let (outer_d, inner_d) = (b.minus(e), c.minus(d));
        let first = a
            .plus(outer.scaled(COSINES[0]))
            .plus(inner.scaled(COSINES[1]));
        let second = a
            .plus(outer.scaled(COSINES[1]))
            .plus(inner.scaled(COSINES[0]));
        let first_t = outer_d
            .scaled(SINES[0])
            .plus(inner_d.scaled(SINES[1]))
            .turned();
        let second_t = outer_d
            .scaled(SINES[1])
            .minus(inner_d.scaled(SINES[0]))
            .turned();
        [
            a.plus(outer).plus(inner),
            first.plus(first_t),
            second.plus(second_t),
            second.minus(second_t),
            first.minus(first_t),
        ]
    }
}

pub struct Fft {
    points: usize,
    /// The powers of the root of unity that each step needs: `R - 1` for each
    /// group of it.
    steps: Vec<(usize, Vec<(f32, f32)>)>,
    /// Those of the last step, for three of the lanes.
    last: Vec<[(f32, f32); 3]>,
}

fn root(part: usize, of: usize) -> (f32, f32) {
    let angle = -TAU * part as f64 / of as f64;
    (cos(angle) as f32, sin(angle) as f32)
}

/// Room for the steps.
pub struct Space {
    a: [Complex; MOST / 4],
    b: [Complex; MOST / 4],
}

impl Default for Space {
    fn default() -> Space {
        Space {
            a: [Complex::default(); MOST / 4],
            b: [Complex::default(); MOST / 4],
        }
    }
}

impl Fft {
    pub fn new(points: usize) -> Fft {
        let mut left = points / 4;
        let mut steps = Vec::new();
        for radix in [5, 3, 4, 2] {
            if left % radix == 0 {
                let groups = left / radix;
                let roots = (0..groups)
                    .flat_map(|group| (1..radix).map(move |k| root(group * k, groups * radix)));
                steps.push((radix, roots.collect()));
                left = groups;
            }
        }
        debug_assert_eq!(left, 1);
        let last = (0..points / 4).map(|k| [1, 2, 3].map(|lane| root(k * lane, points)));
        Fft {
            points,
            steps,
            last: last.collect(),
        }
    }

    /// Transforms `re` and `im` in place.
    #[inline(always)]
    pub fn transform(&self, re: &mut [f32], im: &mut [f32], space: &mut Space) {
        let quarter = self.points / 4;
        let (re, im) = (&mut re[..4 * quarter], &mut im[..4 * quarter]);
        let (mut from, mut to) = (&mut space.a[..quarter], &mut space.b[..quarter]);
        let parts = re.chunks_exact(4).zip(im.chunks_exact(4));
        for (x, (re, im)) in from.iter_mut().zip(parts) {
            x.re.0.copy_from_slice(re);
            x.im.0.copy_from_slice(im);
        }
        let mut stride = 1;
        for (radix, roots) in &self.steps {
            match radix {
                5 => step::<5>(from, to, stride, roots),
                4 => step::<4>(from, to, stride, roots),
                3 => step::<3>(from, to, stride, roots),
                _ => step::<2>(from, to, stride, roots),
            }
            stride *= radix;
            std::mem::swap(&mut from, &mut to);
        }
        let (re0, re1, re2, re3) = quarters(re, quarter);
        let (im0, im1, im2, im3) = quarters(im, quarter);
        for (k, (x, &[w1, w2, w3])) in from.iter().zip(&self.last).enumerate() {
            let factors_re = Lanes([1.0, w1.0, w2.0, w3.0]);
            let factors_im = Lanes([0.0, w1.1, w2.1, w3.1]);
            let [a, b, c, d] = (x.re * factors_re - x.im * factors_im).0;
            let [e, f, g, h] = (x.re * factors_im + x.im * factors_re).0;
            let (even, odd) = ((a + c, e + g), (b + d, f + h));
            let (even_d, odd_d) = ((a - c, e - g), (b - d, f - h));
            (re0[k], im0[k]) = (even.0 + odd.0, even.1 + odd.1);
            (re1[k], im1[k]) = (even_d.0 + odd_d.1, even_d.1 - odd_d.0);
            (re2[k], im2[k]) = (even.0 - odd.0, even.1 - odd.1);
            (re3[k], im3[k]) = (even_d.0 - odd_d.1, even_d.1 + odd_d.0);
        }
    }
}

type Quarters<'a> = (&'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32]);

#[inline(always)]
fn quarters(x: &mut [f32], size: usize) -> Quarters<'_> {
    let (low, high) = x.split_at_mut(2 * size);
    let ((a, b), (c, d)) = (low.split_at_mut(size), high.split_at_mut(size));
    (a, b, c, d)
}

/// A step that sorts its results, so that none has to be at the end (Stockham).
#[inline(always)]
fn step<const R: usize>(from: &[Complex], to: &mut [Complex], stride: usize, roots: &[(f32, f32)])
where
    Small: Radix<R>,
{
    let apart = from.len() / R;
    let groups = to
        .chunks_exact_mut(R * stride)
        .zip(roots.chunks_exact(R - 1));
    for (group, (out, roots)) in groups.enumerate() {
        for q in 0..stride {
            let at = group * stride + q;
            let x = Small::transform(std::array::from_fn(|k| from[at + k * apart]));
            for (k, x) in x.into_iter().enumerate() {
                out[k * stride + q] = if k == 0 { x } else { x.times(roots[k - 1]) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_are_those_of_the_definition() {
        for points in [60, 120, 240, 480] {
            let value = |i: usize, k: usize| ((i * k) % 101) as f32 / 50.0 - 1.0;
            let mut re: Vec<f32> = (0..points).map(|i| value(i, 37)).collect();
            let mut im: Vec<f32> = (0..points).map(|i| value(i, 59)).collect();
            let (x, y) = (re.clone(), im.clone());
            Fft::new(points).transform(&mut re, &mut im, &mut Space::default());
            for k in 0..points {
                let (mut a, mut b) = (0.0, 0.0);
                for i in 0..points {
                    let (sin, cos) = (-TAU * (i * k % points) as f64 / points as f64).sin_cos();
                    a += f64::from(x[i]) * cos - f64::from(y[i]) * sin;
                    b += f64::from(x[i]) * sin + f64::from(y[i]) * cos;
                }
                assert!((f64::from(re[k]) - a).abs() < 1e-4, "{points} {k}");
                assert!((f64::from(im[k]) - b).abs() < 1e-4, "{points} {k}");
            }
        }
    }
}
