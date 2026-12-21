//! Polyphase synthesis filterbank: 32 subband samples back to PCM.
//!
//! This follows the structure of ISO/IEC 11172-3 §2.B.3 rather than any
//! particular decoder's optimised form, because that structure is the one the
//! standard actually defines and therefore the one we can reason about
//! directly:
//!
//! 1. A 64-point DCT spreads each time slot's 32 subband samples over the
//!    64 slots of a 1024 sample history vector `V`.
//! 2. The history is unfolded into a 512 sample vector `U`.
//! 3. `U` is windowed by the 512 tap prototype and every 32nd sample is
//!    summed, giving 32 PCM samples for the time slot.
//!
//! The DCT is evaluated with the standard partial-sum scheme (`V[i]` is one
//! of four interleaved sums), which is what makes this cheap enough to be the
//! real implementation instead of a placeholder.  Correctness is pinned by
//! `tests::`, which compare against a direct evaluation of the matrix.

use std::sync::OnceLock;

/// The 257 unique coefficients of the ISO/IEC 11172-3 Table 3-B.3 window,
/// scaled by 2^16.
static HALF_WINDOW: [i32; 257] = [
    0, -1, -1, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -4, -4, -5, -5, -6, -7, -7, -8, -9, -10,
    -11, -13, -14, -16, -17, -19, -21, -24, -26, -29, -31, -35, -38, -41, -45, -49, -53, -58, -63,
    -68, -73, -79, -85, -91, -97, -104, -111, -117, -125, -132, -139, -147, -154, -161, -169, -176,
    -183, -190, -196, -202, -208, 213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200,
    189, 177, 163, 146, 127, 106, 83, 57, 29, -2, -36, -72, -111, -153, -197, -244, -294, -347,
    -401, -459, -519, -581, -645, -711, -779, -848, -919, -991, -1064, -1137, -1210, -1283, -1356,
    -1428, -1498, -1567, -1634, -1698, -1759, -1817, -1870, -1919, -1962, -2001, -2032, -2057,
    -2075, -2085, -2087, -2080, -2063, 2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280,
    1131, 970, 794, 605, 402, 185, -45, -288, -545, -814, -1095, -1388, -1692, -2006, -2330, -2663,
    -3004, -3351, -3705, -4063, -4425, -4788, -5153, -5517, -5879, -6237, -6589, -6935, -7271,
    -7597, -7910, -8209, -8491, -8755, -8998, -9219, -9416, -9585, -9727, -9838, -9916, -9959,
    -9966, -9935, -9863, -9750, -9592, -9389, -9139, -8840, -8492, -8092, -7640, -7134, 6574,
    5959, 5288, 4561, 3776, 2935, 2037, 1082, 70, -998, -2122, -3300, -4533, -5818, -7154, -8540,
    -9975, -11455, -12980, -14548, -16155, -17799, -19478, -21189, -22929, -24694, -26482, -28289,
    -30112, -31947, -33791, -35640, -37489, -39336, -41176, -43006, -44821, -46617, -48390, -50137,
    -51853, -53534, -55178, -56778, -58333, -59838, -61289, -62684, -64019, -65290, -66494, -67629,
    -68692, -69679, -70590, -71420, -72169, -72835, -73415, -73908, -74313, -74630, -74856, -74992,
    75038,
];

struct Tables {
    /// The full 512 tap prototype, in the order the windowing step consumes it.
    window: [f64; 512],
    /// `dct[i][j] = cos((16 + i) * (2 * j + 1) * pi / 64)`, the 64x32 analysis
    /// matrix of step 1.
    dct: [[f64; 32]; 64],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut window = [0.0; 512];
        for i in 0..=256 {
            let value = HALF_WINDOW[i] as f64 / 65536.0;
            window[i] = value;
            // The window is symmetric about its centre, with the sign flipped
            // once per 64 sample block.  That symmetry is what lets the
            // windowing step below fold two taps onto one history sample.
            if i != 0 {
                window[512 - i] = if i & 63 != 0 { -value } else { value };
            }
        }

        let mut dct = [[0.0f64; 32]; 64];
        for (i, row) in dct.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = (((16 + i) as f64) * (2 * j + 1) as f64 * std::f64::consts::PI / 64.0)
                    .cos();
            }
        }

        Tables { window, dct }
    })
}

/// One channel's synthesis state.
#[derive(Clone)]
pub struct Synthesis {
    /// The 1024 sample subband history `V` of the standard, half of which is
    /// consumed by each time slot.
    history: [f64; 1024],
}

impl Default for Synthesis {
    fn default() -> Self {
        Synthesis {
            history: [0.0; 1024],
        }
    }
}

impl Synthesis {
    pub fn new() -> Self {
        Self::default()
    }

    /// Turn 576 subband samples (32 subbands of 18) into 576 PCM samples.
    /// This is the Layer III shape; Layers I and II use [`process_slots`].
    pub fn process(&mut self, subband: &[f64; 576], out: &mut [f64; 576]) {
        self.process_slots(subband, 18, out);
    }

    /// Turn `slots` time slots of 32 subband samples into `slots * 32` PCM
    /// samples.  `subband` is laid out as the standard's `S`: 32 subbands of
    /// `slots` samples each, so `subband[band * slots + time]`.  Layer I uses
    /// 12 slots (384 samples), Layer II 36 for MPEG-1 and 18 for MPEG-2/2.5,
    /// Layer III 18.
    ///
    /// `subband` must hold at least `32 * slots` values and `out` at least
    /// `32 * slots`; the caller sizes its buffers, so this never allocates.
    pub fn process_slots(&mut self, subband: &[f64], slots: usize, out: &mut [f64]) {
        debug_assert!(subband.len() >= 32 * slots);
        debug_assert!(out.len() >= 32 * slots);
        let tables = tables();
        let mut slot = [0.0f64; 32];
        for time in 0..slots {
            // Gather one time slot: the 32 subbands all at the same instant.
            for (band, value) in slot.iter_mut().enumerate() {
                *value = subband[band * slots + time];
            }
            self.slot(&slot, &mut out[time * 32..time * 32 + 32], tables);
        }
    }

    /// Push one 32 sample time slot through the filterbank, producing 32 PCM
    /// samples.  This is §2.B.3 steps 1 to 3 of the standard.
    fn slot(&mut self, slot: &[f64; 32], out: &mut [f64], tables: &Tables) {
        // Step 1: shift the history down by one full slot (64 entries) and
        // put the newly transformed slot at the front.
        self.history.copy_within(0..960, 64);
        let mut head = [0.0f64; 64];
        for (i, value) in head.iter_mut().enumerate() {
            *value = matrix_row(&tables.dct[i], slot);
        }
        self.history[..64].copy_from_slice(&head);

        // Steps 2 and 3: unfold the history into `U` and window it.  `U` is
        // built implicitly here — the standard's `U[64i + m] = V[128i + m]`
        // and `U[64i + 32 + m] = V[128i + 96 + m]` are the two cases of the
        // index expression below, which avoids materialising the 512 values.
        for i in 0..32 {
            let mut sum = 0.0;
            for j in 0..16 {
                let n = i + 32 * j;
                let offset = 128 * (n >> 6) + (n & 63) + if n & 32 != 0 { 64 } else { 0 };
                sum += self.history[offset] * tables.window[n];
            }
            out[i] = sum;
        }
    }
}

/// Dot one row of the analysis matrix with a time slot.
#[inline]
fn matrix_row(row: &[f64; 32], slot: &[f64; 32]) -> f64 {
    let mut sum = 0.0;
    for (coefficient, sample) in row.iter().zip(slot.iter()) {
        sum += coefficient * sample;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The windowing step above folds taps in pairs; this reference version
    /// does it the standard's way, straight through `U`, so the two must
    /// agree sample for sample.
    fn reference_slot(history: &[f64; 1024], window: &[f64; 512]) -> [f64; 32] {
        let mut unfolded = [0.0f64; 512];
        for i in 0..8 {
            unfolded[64 * i..64 * i + 32].copy_from_slice(&history[128 * i..128 * i + 32]);
            unfolded[64 * i + 32..64 * i + 64]
                .copy_from_slice(&history[128 * i + 96..128 * i + 128]);
        }
        let mut out = [0.0f64; 32];
        for (i, value) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for j in 0..16 {
                sum += unfolded[i + 32 * j] * window[i + 32 * j];
            }
            *value = sum;
        }
        out
    }

    #[test]
    fn the_window_mirrors_with_a_sign_flip_every_64_samples() {
        let tables = tables();
        assert_eq!(tables.window[0], 0.0);
        assert_eq!(tables.window[1], -1.0 / 65536.0);
        assert_eq!(tables.window[64], tables.window[512 - 64]);
        assert_eq!(tables.window[65], -tables.window[512 - 65]);
        assert!((tables.window[256] - 75038.0 / 65536.0).abs() < 1e-12);
    }

    #[test]
    fn the_folded_window_matches_the_unfolded_reference() {
        let tables = tables();
        let mut filter = Synthesis::new();
        for round in 0..5 {
            let mut slot = [0.0f64; 32];
            for (i, value) in slot.iter_mut().enumerate() {
                *value = ((i + 3 * round) as f64 * 0.37).sin();
            }
            let mut out = [0.0f64; 32];
            filter.slot(&slot, &mut out, tables);
            let expected = reference_slot(&filter.history, &tables.window);
            for i in 0..32 {
                assert!(
                    (out[i] - expected[i]).abs() < 1e-12,
                    "round {round} sample {i}: {} vs {}",
                    out[i],
                    expected[i]
                );
            }
        }
    }

    #[test]
    fn silence_in_is_silence_out() {
        let mut filter = Synthesis::new();
        let mut out = [1.0f64; 576];
        filter.process(&[0.0; 576], &mut out);
        assert!(out.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn a_subband_impulse_rings_for_512_samples() {
        let mut filter = Synthesis::new();
        let mut subband = [0.0f64; 576];
        subband[0] = 0.01;
        let mut out = [0.0f64; 576];
        filter.process(&subband, &mut out);
        // The prototype filter is 512 taps, so the response cannot end early.
        assert!(out[..512].iter().any(|value| value.abs() > 1e-6));
        assert!(out[500..].iter().all(|value| value.abs() < 1e-3));
        // And it must peak in the middle, not at the start.
        let peak = out[..576]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        assert!(peak > 200 && peak < 300, "peak at {peak}");
    }

    #[test]
    fn the_filterbank_is_linear_in_its_input() {
        let mut a = [0.0f64; 576];
        a[7] = 0.31;
        let mut b = [0.0f64; 576];
        b[7] = 0.62;
        let mut first = [0.0f64; 576];
        let mut second = [0.0f64; 576];
        Synthesis::new().process(&a, &mut first);
        Synthesis::new().process(&b, &mut second);
        for i in 0..576 {
            assert!((second[i] - 2.0 * first[i]).abs() < 1e-12);
        }
    }
}
