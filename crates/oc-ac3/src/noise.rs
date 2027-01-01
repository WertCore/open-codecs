/// Random numbers for what was not sent. The specification leaves open which.
pub struct Noise([u32; LANES]);

/// So many come at once: each of these is as many steps ahead of itself.
pub const LANES: usize = 8;

/// The multiplier is from L'Ecuyer's tables of good ones.
const FACTOR: u32 = 747_796_405;

/// What makes `LANES` steps of one.
const AHEAD: (u32, u32) = {
    let (mut factor, mut sum, mut step) = (1u32, 0u32, 0);
    while step < LANES {
        factor = factor.wrapping_mul(FACTOR);
        sum = sum.wrapping_mul(FACTOR).wrapping_add(1);
        step += 1;
    }
    (factor, sum)
};

impl Noise {
    pub fn new() -> Noise {
        let mut lanes = [1u32; LANES];
        for lane in 1..LANES {
            lanes[lane] = lanes[lane - 1].wrapping_mul(FACTOR).wrapping_add(1);
        }
        Noise(lanes)
    }

    /// Evenly between -`size` and `size`.
    #[inline(always)]
    pub fn next(&mut self, size: f32) -> [f32; LANES] {
        for lane in &mut self.0 {
            *lane = lane.wrapping_mul(AHEAD.0).wrapping_add(AHEAD.1);
        }
        let unit = size * (1.0 / 2_147_483_648.0);
        self.0.map(|lane| (lane as i32) as f32 * unit)
    }
}

/// What the numbers have in place of a mantissa without bits (clause 6.3.4).
pub const DITHER: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// What gives them a variance of 1.
pub const UNIT: f32 = 1.732_050_8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_are_one_sequence() {
        let mut noise = Noise::new();
        let mut one = 1u32;
        for _ in 0..3 {
            let lanes = noise.0;
            for lane in lanes {
                assert_eq!(lane, one);
                one = one.wrapping_mul(FACTOR).wrapping_add(1);
            }
            noise.next(1.0);
        }
    }

    #[test]
    fn numbers_have_the_variance_that_is_said() {
        let mut noise = Noise::new();
        let all: Vec<f32> = (0..10_000).flat_map(|_| noise.next(UNIT)).collect();
        let mean = all.iter().sum::<f32>() / all.len() as f32;
        let square = all.iter().map(|x| x * x).sum::<f32>() / all.len() as f32;
        assert!(mean.abs() < 0.01 && (square - 1.0).abs() < 0.01);
    }
}
