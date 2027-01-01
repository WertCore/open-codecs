//! Joins the two frequency bands of lossless audio above 96 kHz.
//!
//! The standard says that there are two bands and what each has (8.2.5), but
//! not how they make one signal. The constants and the order of rounding here
//! were measured; docs/dts.md says how. The bands come from a pair of
//! orthogonal filters of 16 taps, made of eight rotations with a delay
//! between them and a change of level by the root of two. All of it is lifting
//! steps, which the encoder can do backwards without loss.

use crate::xll::HISTORY;

/// Lifting steps that multiply the low band by the root of two and divide the
/// high band by it, in Q23 like the others. The largest has 24 bits and so
/// ends in a zero.
const LEVEL: [i64; 4] = [-1_737_338, 11_863_284, 2_456_966, -8_388_608];

/// The tangent of half the angle and the sine for each rotation.
const ROTATIONS: [[i64; 2]; 8] = [
    [-20_577, -41_153],
    [122_631, 245_210],
    [-393_647, -785_564],
    [904_476, 1_788_164],
    [-1_696_305, -3_259_333],
    [2_825_313, 5_074_941],
    [-4_430_736, -6_928_550],
    [6_791_313, 8_204_883],
];

/// `out += from * factor`, rounded.
#[inline(always)]
fn lift(out: &mut [i32], from: &[i32], factor: i64) {
    for (v, &s) in out.iter_mut().zip(from) {
        *v = v.wrapping_add(((s as i64 * factor + (1 << 22)) >> 23) as i32);
    }
}

/// What a channel keeps between frames: the last sample of the low band before
/// each delay, in the order of [`crate::xll::UpperBand::history`].
pub type Delays = [i32; HISTORY];

/// Returns samples at twice the rate of `low` and `high`, not yet limited.
pub fn join(mut low: Vec<i32>, mut high: Vec<i32>, delays: &mut Delays) -> Vec<i32> {
    lift(&mut low, &high, LEVEL[0]);
    lift(&mut high, &low, LEVEL[1]);
    lift(&mut low, &high, LEVEL[2]);
    lift(&mut high, &low, LEVEL[3]);
    for (stage, [half, sine]) in ROTATIONS.into_iter().enumerate() {
        if let Some(delay) = stage.checked_sub(1).map(|n| &mut delays[HISTORY - 1 - n]) {
            if let Some(last) = low.last_mut() {
                std::mem::swap(last, delay);
                low.rotate_right(1);
            }
        }
        lift(&mut low, &high, -half);
        lift(&mut high, &low, sine);
        lift(&mut low, &high, -half);
    }
    high.iter().zip(&low).flat_map(|(&a, &b)| [a, b]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The steps of [`join`] backwards.
    fn split(samples: &[i32], delays: &mut Delays) -> (Vec<i32>, Vec<i32>) {
        let mut high: Vec<i32> = samples.iter().step_by(2).copied().collect();
        let mut low: Vec<i32> = samples.iter().skip(1).step_by(2).copied().collect();
        for (stage, [half, sine]) in ROTATIONS.into_iter().enumerate().rev() {
            lift(&mut low, &high, half);
            lift(&mut high, &low, -sine);
            lift(&mut low, &high, half);
            if stage > 0 {
                // An advance in place of the delay: the high band is late here.
                high.rotate_right(1);
                std::mem::swap(&mut high[0], &mut delays[stage - 1]);
            }
        }
        lift(&mut high, &low, -LEVEL[3]);
        lift(&mut low, &high, -LEVEL[2]);
        lift(&mut high, &low, -LEVEL[1]);
        lift(&mut low, &high, -LEVEL[0]);
        (low, high)
    }

    fn noise(count: usize) -> Vec<i32> {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 >> 8
        };
        (0..count).map(|_| next()).collect()
    }

    #[test]
    fn bands_of_a_split_signal_join_without_loss() {
        let source = noise(512);
        let (low, high) = split(&source, &mut [0; HISTORY]);
        let joined = join(low, high, &mut [0; HISTORY]);
        // Seven samples of each band late.
        assert_eq!(joined[14..], source[..512 - 14]);
    }

    #[test]
    fn frames_continue_each_other() {
        let (low, high) = (noise(300), noise(700)[400..].to_vec());
        let whole = join(low.clone(), high.clone(), &mut [0; HISTORY]);
        let mut delays = [0; HISTORY];
        let mut parts = Vec::new();
        for range in [0..1, 1..4, 4..200, 200..300] {
            let (low, high) = (low[range.clone()].to_vec(), high[range].to_vec());
            parts.extend(join(low, high, &mut delays));
        }
        assert_eq!(parts, whole);
        assert!(join(Vec::new(), Vec::new(), &mut delays).is_empty());
    }

    #[test]
    fn rotations_are_rotations() {
        for [half, sine] in ROTATIONS {
            let [half, sine] = [half, sine].map(|v| v as f64 / (1 << 23) as f64);
            assert!((2.0 * half.atan() - sine.asin()).abs() < 3e-7);
        }
    }
}
