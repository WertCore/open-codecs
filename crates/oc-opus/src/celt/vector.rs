//! Operations on the vectors of a band.

use std::f32::consts::FRAC_1_SQRT_2;
use std::f64::consts::FRAC_PI_2;

use crate::math::cos;

/// One level of the Hadamard transform between blocks that are `stride` apart.
pub fn haar(x: &mut [f32], stride: usize) {
    for pair in x.chunks_exact_mut(2 * stride) {
        let (a, b) = pair.split_at_mut(stride);
        for (a, b) in a.iter_mut().zip(b) {
            let (first, second) = (FRAC_1_SQRT_2 * *a, FRAC_1_SQRT_2 * *b);
            *a = first + second;
            *b = first - second;
        }
    }
}

/// Where the blocks of a Hadamard transform go, in the order of the number of
/// times that they change their sign (section 4.3.4.5), the most first.
fn sequency(blocks: usize) -> &'static [u8] {
    match blocks {
        2 => &[1, 0],
        4 => &[3, 0, 2, 1],
        8 => &[7, 0, 4, 3, 6, 1, 5, 2],
        _ => &[15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5],
    }
}

fn place(block: usize, blocks: usize, ordered: bool) -> usize {
    match ordered {
        true => sequency(blocks)[block].into(),
        false => block,
    }
}

/// Puts the bins of each block together. Blocks that come from a Hadamard
/// transform are sorted too.
pub fn deinterleave(x: &mut [f32], blocks: usize, hadamard: bool, space: &mut [f32]) {
    let size = x.len() / blocks;
    let space = &mut space[..x.len()];
    for block in 0..blocks {
        let to = &mut space[place(block, blocks, hadamard) * size..][..size];
        for (to, &from) in to.iter_mut().zip(x[block..].iter().step_by(blocks)) {
            *to = from;
        }
    }
    x.copy_from_slice(space);
}

/// The inverse of [`deinterleave`].
pub fn interleave(x: &mut [f32], blocks: usize, hadamard: bool, space: &mut [f32]) {
    let size = x.len() / blocks;
    let space = &mut space[..x.len()];
    for block in 0..blocks {
        let from = &x[place(block, blocks, hadamard) * size..][..size];
        for (to, &from) in space[block..].iter_mut().step_by(blocks).zip(from) {
            *to = from;
        }
    }
    x.copy_from_slice(space);
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Makes the length of a vector `gain`.
pub fn normalize(x: &mut [f32], gain: f32) {
    let factor = gain / (1e-15 + dot(x, x)).sqrt();
    for x in x {
        *x *= factor;
    }
}

pub fn scale(x: &[f32], factor: f32, out: &mut [f32]) {
    for (out, &x) in out.iter_mut().zip(x) {
        *out = factor * x;
    }
}

/// Left and right from a mid that still needs its factor, and a side. Both get the
/// length 1 back.
pub fn unmix(x: &mut [f32], y: &mut [f32], mid: f32) {
    let (cross, side) = (mid * dot(x, y), dot(y, y));
    let left = mid * mid + side - 2.0 * cross;
    let right = mid * mid + side + 2.0 * cross;
    if left < 6e-4 || right < 6e-4 {
        y.copy_from_slice(x);
        return;
    }
    let (left, right) = (1.0 / left.sqrt(), 1.0 / right.sqrt());
    for (x, y) in x.iter_mut().zip(y) {
        let (m, s) = (mid * *x, *y);
        *x = left * (m - s);
        *y = right * (m + s);
    }
}

/// Spreads the pulses in each block by rotations between neighbours
/// (section 4.3.4.3).
pub fn rotate_back(x: &mut [f32], blocks: usize, pulses: usize, spread: usize) {
    let n = x.len();
    if spread == 0 || 2 * pulses >= n {
        return;
    }
    let factor = [15, 10, 5][spread - 1];
    let gain = n as f32 / (n + factor * pulses) as f32;
    let angle = 0.5 * gain * gain;
    // Of an angle in units of a right one.
    let cosine_of = |angle: f32| cos(FRAC_PI_2 * f64::from(angle)) as f32;
    let (cosine, sine) = (cosine_of(angle), cosine_of(1.0 - angle));
    let size = n / blocks;
    let mut stride = 0;
    if size >= 8 {
        // sqrt(size), rounded.
        stride = 1;
        while (stride * stride + stride) * blocks + blocks / 4 < n {
            stride += 1;
        }
    }
    for block in x.chunks_exact_mut(size) {
        if stride > 0 {
            rotate(block, stride, sine, cosine);
        }
        rotate(block, 1, cosine, sine);
    }
}

fn rotate(x: &mut [f32], stride: usize, cosine: f32, sine: f32) {
    let n = x.len();
    let mut turn = |i: usize| {
        let (a, b) = (x[i], x[i + stride]);
        x[i] = cosine * a - sine * b;
        x[i + stride] = cosine * b + sine * a;
    };
    for i in 0..n - stride {
        turn(i);
    }
    for i in (0..n.saturating_sub(2 * stride)).rev() {
        turn(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_sorted_by_their_sign_changes() {
        for blocks in [2, 4, 8, 16] {
            for block in 0..blocks {
                // The signs of a row of the Hadamard matrix.
                let sign = |column: usize| (block & column).count_ones() % 2;
                let changes = (1..blocks).filter(|&c| sign(c) != sign(c - 1)).count();
                assert_eq!(place(block, blocks, true), blocks - 1 - changes);
            }
        }
    }

    #[test]
    fn interleaving_has_an_inverse() {
        let original: Vec<f32> = (0..48).map(|i| i as f32).collect();
        let mut space = [0.0; 48];
        for blocks in [2, 4, 8, 16] {
            for hadamard in [false, true] {
                let mut x = original.clone();
                deinterleave(&mut x, blocks, hadamard, &mut space);
                assert_ne!(x, original);
                interleave(&mut x, blocks, hadamard, &mut space);
                assert_eq!(x, original);
            }
        }
    }

    #[test]
    fn rotations_keep_the_length() {
        for (n, blocks) in [(16, 1), (176, 8), (8, 8), (12, 2), (96, 1)] {
            let mut x: Vec<f32> = (0..n).map(|i| ((i * 37) % 11) as f32 - 5.0).collect();
            let before = dot(&x, &x);
            rotate_back(&mut x, blocks, 2, 2);
            assert!((dot(&x, &x) / before - 1.0).abs() < 1e-5);
        }
    }
}
