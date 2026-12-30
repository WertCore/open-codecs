//! Inverse transforms (RFC 6386 sections 14.3 and 14.4): the 4x4
//! inverse Walsh-Hadamard transform for the Y2 DC block and the 4x4
//! inverse DCT. Arithmetic follows the spec pseudocode exactly,
//! including its rounding constants.

const COSPI8_SQRT2_MINUS_1: i32 = 20091;
const SINPI8_SQRT2: i32 = 35468;

/// `x` times a constant in 16.16 fixed point. Values of a valid stream leave
/// room for this. Damaged ones may wrap around, and samples are clipped later.
fn scaled(x: i32, by: i32) -> i32 {
    x.wrapping_mul(by) >> 16
}

/// 1-D inverse DCT pass on one column (spec section 14.4 first pass):
/// inputs are the four coefficients in column order.
fn idct_col(x0: i32, x1: i32, x2: i32, x3: i32) -> [i32; 4] {
    let a1 = x0 + x2;
    let b1 = x0 - x2;
    let temp1 = scaled(x1, SINPI8_SQRT2);
    let temp2 = x3 + scaled(x3, COSPI8_SQRT2_MINUS_1);
    let c1 = temp1 - temp2;
    let temp1 = x1 + scaled(x1, COSPI8_SQRT2_MINUS_1);
    let temp2 = scaled(x3, SINPI8_SQRT2);
    let d1 = temp1 + temp2;
    [a1 + d1, b1 + c1, b1 - c1, a1 - d1]
}

/// 1-D inverse DCT pass on one row with final scaling (spec section
/// 14.4 second pass).
fn idct_row(x0: i32, x1: i32, x2: i32, x3: i32) -> [i32; 4] {
    let a1 = x0 + x2;
    let b1 = x0 - x2;
    let temp1 = scaled(x1, SINPI8_SQRT2);
    let temp2 = x3 + scaled(x3, COSPI8_SQRT2_MINUS_1);
    let c1 = temp1 - temp2;
    let temp1 = x1 + scaled(x1, COSPI8_SQRT2_MINUS_1);
    let temp2 = scaled(x3, SINPI8_SQRT2);
    let d1 = temp1 + temp2;
    [
        (a1 + d1 + 4) >> 3,
        (b1 + c1 + 4) >> 3,
        (b1 - c1 + 4) >> 3,
        (a1 - d1 + 4) >> 3,
    ]
}

/// Inverse 4x4 DCT on dequantised coefficients.
pub fn idct4x4(coeff: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    let mut tmp = [[0i32; 4]; 4];
    for x in 0..4 {
        let col = idct_col(coeff[0][x], coeff[1][x], coeff[2][x], coeff[3][x]);
        for y in 0..4 {
            tmp[y][x] = col[y];
        }
    }
    let mut out = [[0i32; 4]; 4];
    for y in 0..4 {
        out[y] = idct_row(tmp[y][0], tmp[y][1], tmp[y][2], tmp[y][3]);
    }
    out
}

/// Inverse 4x4 Walsh-Hadamard transform (spec section 14.3) on
/// dequantised Y2 coefficients, producing per-subblock DC values.
pub fn iwht4x4(coeff: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    // First pass over columns (spec loop over ip[0], ip[4], ip[8], ip[12]).
    let mut tmp = [[0i32; 4]; 4];
    for x in 0..4 {
        let (a, b, c, d) = (coeff[0][x], coeff[1][x], coeff[2][x], coeff[3][x]);
        let a1 = a + d;
        let b1 = b + c;
        let c1 = b - c;
        let d1 = a - d;
        tmp[0][x] = a1 + b1;
        tmp[1][x] = c1 + d1;
        tmp[2][x] = a1 - b1;
        tmp[3][x] = d1 - c1;
    }
    // Second pass over rows with (v + 3) >> 3 rounding.
    let mut out = [[0i32; 4]; 4];
    for y in 0..4 {
        let (a, b, c, d) = (tmp[y][0], tmp[y][1], tmp[y][2], tmp[y][3]);
        let a1 = a + d;
        let b1 = b + c;
        let c1 = b - c;
        let d1 = a - d;
        out[y] = [
            ((a1 + b1) + 3) >> 3,
            ((c1 + d1) + 3) >> 3,
            ((a1 - b1) + 3) >> 3,
            ((d1 - c1) + 3) >> 3,
        ];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_is_zero() {
        let c = [[0i32; 4]; 4];
        assert_eq!(idct4x4(&c), c);
        assert_eq!(iwht4x4(&c), c);
    }

    #[test]
    fn idct_dc_only() {
        // DC coefficient 16: column pass gives all 16s in col 0... then
        // row pass (16+4)>>3 = 2 per pixel (DC gain 1/8 after scaling,
        // with two passes of gain sqrt(2)-ish constants only on AC terms).
        let mut c = [[0i32; 4]; 4];
        c[0][0] = 16;
        let out = idct4x4(&c);
        assert!(out.iter().all(|row| row.iter().all(|&v| v == 2)), "{out:?}");
    }

    #[test]
    fn idct_impulse_ac_column() {
        // Impulse [0,16,0,0] down a column: first (column) pass per
        // spec section 14.4 arithmetic:
        //   a1=0, b1=0, c1 = (16*35468)>>16 - 0 = 8,
        //   d1 = 16 + ((16*20091)>>16) + 0 = 20
        //   -> [20, 8, -8, -20].
        assert_eq!(idct_col(0, 16, 0, 0), [20, 8, -8, -20]);
    }

    #[test]
    fn wht_dc_only() {
        // DC impulse 8 at (0,0): both passes spread it uniformly;
        // final (8+3)>>3 = 1 everywhere.
        let mut c = [[0i32; 4]; 4];
        c[0][0] = 8;
        let out = iwht4x4(&c);
        assert!(out.iter().all(|row| row.iter().all(|&v| v == 1)), "{out:?}");
    }
}
