/// Random numbers for what was not sent. The specification leaves open which.
pub struct Noise(u32);

impl Noise {
    pub fn new() -> Noise {
        Noise(1)
    }

    /// Evenly between -1 and 1.
    fn next(&mut self) -> f32 {
        // The multiplier is from L'Ecuyer's tables of good ones.
        self.0 = self.0.wrapping_mul(747_796_405).wrapping_add(1);
        (self.0 as i32) as f32 * (1.0 / 2_147_483_648.0)
    }

    /// In place of a mantissa without bits (clause 6.3.4).
    pub fn dither(&mut self) -> f32 {
        self.next() * std::f32::consts::FRAC_1_SQRT_2
    }

    /// With a mean of 0 and a variance of 1.
    pub fn unit(&mut self) -> f32 {
        self.next() * 1.732_050_8
    }
}
