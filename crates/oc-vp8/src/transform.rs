//! Inverse transforms (RFC 6386 section 13): the 4x4 inverse DCT and
//! the 4x4 Walsh-Hadamard inverse transform used for the luma DC block
//! of 16x16 intra macroblocks. Coefficients are already dequantised
//! (magnitude times quantiser step) when passed in.

/// 1-D inverse transform on a row/column selector-free basis.
fn idct_1d(inp: [i32; 4]) -> [i32; 4] {
    let t0 = inp[0];
    let t1 = inp[1];
    let t2 = inp[2];
    let t3 = inp[3];
    let s0 = t0 + t2;
    let s1 = t0 - t2;
    let s2 = ((t1 >> 1) + t3) - (t1 << 1);
    let s3 = t1 + t3;
    [s0 + s3, s1 + s2, s1 - s2, s0 - s3]
}

/// Inverse 4x4 DCT. Input coefficients are dequantised values; output
/// is the pixel-domain residual (already scaled by the final >>3).
pub fn idct4x4(coeff: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    // Rows.
    let mut tmp = [[0i32; 4]; 4];
    for y in 0..4 {
        tmp[y] = idct_1d([coeff[y][0], coeff[y][1], coeff[y][2], coeff[y][3]]);
    }
    // Columns, then scale.
    let mut out = [[0i32; 4]; 4];
    for x in 0..4 {
        let col = idct_1d([tmp[0][x], tmp[1][x], tmp[2][x], tmp[3][x]]);
        for y in 0..4 {
            out[y][x] = (col[y] + 4) >> 3;
        }
    }
    out
}

fn wht_1d(inp: [i32; 4]) -> [i32; 4] {
    let t0 = inp[0] + inp[1];
    let t1 = inp[0] - inp[1];
    let t2 = inp[2] + inp[3];
    let t3 = inp[2] - inp[3];
    [t0 + t2, t1 + t3, t1 - t3, t0 - t2]
}

/// Inverse 4x4 Walsh-Hadamard transform for the Y2 DC block. Output
/// values are the per-subblock DC coefficients (scaled by >>3 as in
/// the spec reconstruction process).
pub fn iwht4x4(coeff: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    let mut tmp = [[0i32; 4]; 4];
    for y in 0..4 {
        tmp[y] = wht_1d([coeff[y][0], coeff[y][1], coeff[y][2], coeff[y][3]]);
    }
    let mut out = [[0i32; 4]; 4];
    for x in 0..4 {
        let col = wht_1d([tmp[0][x], tmp[1][x], tmp[2][x], tmp[3][x]]);
        for y in 0..4 {
            out[y][x] = (col[y] + 4) >> 3;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_is_constant() {
        let mut c = [[0i32; 4]; 4];
        c[0][0] = 16;
        let out = idct4x4(&c);
        assert!(out.iter().all(|row| row.iter().all(|&v| v == 2)));
    }

    #[test]
    fn zero_is_zero() {
        let c = [[0i32; 4]; 4];
        assert_eq!(idct4x4(&c), c);
        assert_eq!(iwht4x4(&c), c);
    }
}
