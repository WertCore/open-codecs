//! Integer arithmetic that everything in SILK has in common. Sums wrap around:
//! only damaged streams get there, and it may not stop them.

/// `a * b / 65536`, rounded down.
#[inline(always)]
pub fn scale(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

/// `a / (1 << bits)`, rounded to the nearest.
#[inline(always)]
pub fn round_shift(a: i32, bits: u32) -> i32 {
    ((a >> (bits - 1)) + 1) >> 1
}

#[inline(always)]
pub fn to_i16(a: i32) -> i16 {
    a.clamp(-32768, 32767) as i16
}

/// 14 bits of `1 / b`, and the shift that brings `b` to 31 bits. These are the
/// starting point of both functions below, whose last bits differ from those of
/// a real division.
fn inverse(b: i32) -> (i32, i32, u32) {
    let shift = b.leading_zeros() - 1;
    let normal = b << shift;
    (normal, (i32::MAX >> 2) / (normal >> 16), shift)
}

/// An approximation of `(1 << 47) / gain` for a gain of 17 to 31 bits.
pub fn reciprocal(gain: i32) -> i32 {
    let (normal, rough, shift) = inverse(gain);
    let error = ((1 << 29) - scale(normal, rough)) << 3;
    let fine = (rough << 16).wrapping_add(scale(error, rough));
    fine >> (14 - shift)
}

/// An approximation of `(a << 16) / b` for two gains.
pub fn ratio(a: i32, b: i32) -> i32 {
    let (normal, rough, b_shift) = inverse(b);
    let a_shift = a.leading_zeros() - 1;
    let a = a << a_shift;
    let first = scale(a, rough);
    let product = ((i64::from(normal) * i64::from(first)) >> 32) as i32;
    let error = a.wrapping_sub(product << 3);
    let fine = first.wrapping_add(scale(error, rough));
    let shift = 13 + a_shift as i32 - b_shift as i32;
    if shift >= 0 {
        fine >> shift
    } else {
        fine.saturating_mul(1 << -shift)
    }
}

/// An approximation of `2^(log / 128)` (section 4.2.7.4).
pub fn exp2(log: i32) -> i32 {
    let (whole, part) = (log >> 7, log & 127);
    (1 << whole) + (((-174 * part * (128 - part)) >> 16) + part) * ((1 << whole) >> 7)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divisions_are_nearly_right() {
        let gains: Vec<i32> = (0..64)
            .map(|i| exp2(((0x1D_1C71 * i) >> 16) + 2090))
            .collect();
        assert_eq!((gains[0], gains[63]), (81920, 1_686_110_208));
        for &a in &gains {
            let exact = (1i64 << 47) as f64 / f64::from(a);
            assert!((f64::from(reciprocal(a)) / exact - 1.0).abs() < 1e-4);
            for &b in &gains {
                let exact = f64::from(a) / f64::from(b) * 65536.0;
                assert!((f64::from(ratio(a, b)) - exact).abs() < 1.0 + exact * 1e-6);
            }
        }
    }
}
