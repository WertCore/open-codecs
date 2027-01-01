//! Explicit weights for prediction (H.265 7.4.7.3 and 8.5.3.3.4.3), for fades.

use super::encoder::{Inner, Known};
use super::motion::MAX_REFS;
use super::plan::Plan;
use super::Random;
use crate::kernels::Pixel;
use crate::video::Plane;

/// Explicit weights of a slice (7.4.7.3): a factor and an offset for each list,
/// picture and component.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    /// Logarithms of the denominators for luma and chroma.
    pub denominator: [u32; 2],
    /// With offsets in the depth of the samples.
    pub values: [[[(i32, i32); 3]; MAX_REFS]; 2],
}

impl Weights {
    /// What changes nothing.
    #[allow(non_snake_case)]
    pub fn NEUTRAL(denominator: u32) -> (i32, i32) {
        (1 << denominator, 0)
    }

    pub fn of(&self, list: usize, index: usize, c: usize) -> (i32, i32) {
        self.values[list][index][c]
    }

    /// Any weights that can be told.
    pub fn any(random: &mut Random, depth: u32) -> Weights {
        let mut weights = Weights { denominator: [random.below(8) as u32, random.below(8) as u32], ..Weights::default() };
        for values in weights.values.iter_mut().flatten() {
            for (c, value) in values.iter_mut().enumerate() {
                let denominator = weights.denominator[(c > 0) as usize];
                let one = 1 << denominator;
                let offset = random.below(256) as i32 - 128;
                let weight = (one + random.below(256) as i32 - 128).clamp(-128, 255).min(one + 127);
                // Offsets of chroma are told relative to the weight.
                let fits = c == 0 || (-512..512).contains(&(offset - 128 + ((128 * weight) >> denominator)));
                *value = if random.below(3) > 0 && fits { (weight, offset << (depth - 8)) } else { (one, 0) };
            }
        }
        weights
    }
}

impl Default for Weights {
    fn default() -> Self {
        Weights { denominator: [0; 2], values: [[[(1, 0); 3]; MAX_REFS]; 2] }
    }
}

impl<T: Pixel> Inner<T> {
    /// Finds weights for the references of a picture whose brightness is another
    /// one, as in a fade: those that make mean and spread the same.
    pub fn weights(&self, plan: &Plan<T>, known: &[Vec<&Known<T>>; 2]) -> Option<Weights> {
        let depth = self.stream.depth;
        let scale = (1 << (depth - 8)) as f64;
        let here = &plan.picture.look;
        // Exact weights by list, picture and component.
        let mut exact: [Vec<[Option<f64>; 3]>; 2] = Default::default();
        for l in 0..2 {
            for (i, other) in known[l].iter().enumerate() {
                let mut found = [None; 3];
                for c in 0..3 {
                    let there = &other.look;
                    let weight = if there.spread[c] < 0.5 * scale { 1.0 } else { (here.spread[c] / there.spread[c]).clamp(0.02, 8.0) };
                    let offset = here.mean[c] - weight * there.mean[c];
                    if (weight - 1.0).abs() < 0.01 && offset.abs() < 0.5 * scale {
                        continue;
                    }
                    let better = if c == 0 {
                        let Some(moves) = plan.moves[l].get(i).and_then(|m| m.as_ref()) else { continue };
                        let (before, after) = (moves.total(), here.weighted(there, moves, weight, offset, depth));
                        after * 100 < before * 95
                    } else {
                        let (before, after) = compare(&plan.picture.source[c], &other.source[c], weight, offset);
                        after * 100 < before * 90
                    };
                    found[c] = better.then_some(weight);
                }
                exact[l].push(found);
            }
        }
        let all = || exact.iter().flatten();
        if all().flatten().all(Option::is_none) {
            return None;
        }
        // The finest denominators for which the largest weight can be told.
        let denominator = [0..1, 1..3].map(|of| {
            let largest = all().flat_map(|w| &w[of.clone()]).flatten().fold(0.0, |m: f64, &w| m.max(w));
            (0..=6).rev().find(|&d| largest * (1 << d) as f64 <= ((1 << d) + 127) as f64).unwrap_or(0)
        });
        let mut weights = Weights { denominator, ..Weights::default() };
        for l in 0..2 {
            for i in 0..MAX_REFS {
                for c in 0..3 {
                    let one = 1 << denominator[(c > 0) as usize];
                    let value = &mut weights.values[l][i][c];
                    *value = (one, 0);
                    let Some(weight) = exact[l].get(i).and_then(|w| w[c]) else { continue };
                    let weight = (weight * one as f64).round() as i32;
                    let there = known[l][i].look.mean[c];
                    let offset = (here.mean[c] - weight as f64 / one as f64 * there) / scale;
                    let offset = offset.round().clamp(-128.0, 127.0) as i32;
                    // 7.4.7.3 tells offsets of chroma relative to the weight.
                    if c == 0 || (-512..512).contains(&(offset - 128 + 128 * weight / one)) {
                        *value = (weight, offset * scale as i32);
                    }
                }
            }
        }
        Some(weights)
    }
}

/// A plane with an explicit weight, as prediction makes it from whole samples.
pub fn weigh<T: Pixel>(plane: &Plane<T>, weight: i32, denominator: u32, offset: i32, depth: u32) -> Plane<T> {
    let most = (1i32 << depth) - 1;
    let round = 1 << denominator >> 1;
    let table: Vec<T> = (0..=most).map(|v| T::narrow((((v * weight + round) >> denominator) + offset).clamp(0, most) as u16)).collect();
    let data = plane.data.iter().map(|v| table[v.wide() as usize & (table.len() - 1)]).collect();
    Plane { data, ..*plane }
}

/// The difference of two planes without motion, as they are and with a weight, for
/// some of their samples.
fn compare<T: Pixel>(a: &Plane<T>, b: &Plane<T>, weight: f64, offset: f64) -> (u64, u64) {
    let (mut before, mut after) = (0.0, 0.0);
    for y in (0..a.height).step_by(4) {
        let row = |p: &Plane<T>| p.at(0, y as isize)..p.at(p.width as isize, y as isize);
        for (a, b) in a.data[row(a)].iter().zip(&b.data[row(b)]).step_by(3) {
            let (a, b) = (a.wide() as f64, b.wide() as f64);
            before += (a - b).abs();
            after += (a - (b * weight + offset)).abs();
        }
    }
    (before as u64, after as u64)
}
