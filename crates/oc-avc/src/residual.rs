//! CAVLC residual decoding (9.5.6-9.5.8), inverse quantization
//! (8.5.12) and inverse integer transforms (8.5.13-8.5.15).

use crate::bitreader::BitReader;
use crate::error::{Error, Result};
use crate::tables;

/// 4x4 zigzag scan order as raster indices (y*4+x).
pub const ZIGZAG_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// Raster scan order (for DC blocks).
pub const RASTER_4X4: [usize; 16] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

fn read_level(r: &mut BitReader, suffix_len: &mut u32) -> Result<i32> {
    // level_prefix: leading zeros before a '1'
    let mut prefix: u32 = 0;
    loop {
        if r.bit()? == 1 {
            break;
        }
        prefix += 1;
        if prefix > 30 {
            return Err(Error::Invalid("level_prefix too long"));
        }
    }
    let sl = *suffix_len;
    let mut abs_minus1: i64;
    if prefix < 12 {
        let suffix = if sl > 0 { r.u(sl)? as i64 } else { 0 };
        abs_minus1 = ((prefix as i64) << sl) + suffix;
    } else if prefix == 12 {
        let suffix = if sl > 0 { r.u(sl)? as i64 } else { 0 };
        let extra = r.u(4)? as i64;
        abs_minus1 = ((12i64) << sl) + suffix + extra + 15;
    } else if prefix == 13 {
        abs_minus1 = r.u(12)? as i64 + 3825;
    } else if prefix == 14 {
        abs_minus1 = r.u(12)? as i64 + 786441 - (1i64 << sl);
    } else {
        abs_minus1 = r.u(12 + sl)? as i64 + 786441 - (1i64 << sl);
    }
    let _ = &mut abs_minus1;
    // suffixLength adaptation (thresholds by current suffixLength)
    const THRESH: [i64; 6] = [0, 3, 6, 12, 24, 48];
    if *suffix_len < 6 && abs_minus1 > THRESH[*suffix_len as usize] {
        *suffix_len += 1;
    }
    Ok((abs_minus1 + 1) as i32)
}

fn decode_total_zeros(r: &mut BitReader, zeros_left: usize) -> Result<usize> {
    if zeros_left == 0 {
        return Ok(0);
    }
    if zeros_left <= 14 {
        // Unary-style table for the AC range (values are the zero count).
        let z = tables::read_unary(r)? as usize;
        if z > zeros_left {
            return Err(Error::Invalid("total_zeros > zeros_left"));
        }
        return Ok(z);
    }
    // DC-sized blocks (zeros_left 15..16): Huffman table (9-16 for the
    // 16-coefficient case). Value 15 has the empirical code "01011".
    const TZ15: &[(&str, i32)] = &[
        ("1", 15),
        ("01", 0),
        ("001", 1),
        ("0001", 11),
        ("0011", 10),
        ("00001", 9),
        ("00101", 8),
        ("000001", 7),
        ("001001", 6),
        ("0000001", 5),
        ("0010001", 4),
        ("00000001", 3),
        ("00100001", 2),
        ("000000001", 14),
        ("0101", 13),
        ("0111", 12),
    ];
    let v = tables::decode_vlc(r, TZ15)? as usize;
    if v > zeros_left {
        return Err(Error::Invalid("total_zeros > zeros_left (DC)"));
    }
    Ok(v)
}

fn decode_run(r: &mut BitReader, zeros_left: usize) -> Result<usize> {
    if zeros_left == 0 {
        return Ok(0);
    }
    if zeros_left >= 15 {
        const RUN15: &[(&str, i32)] = &[
            ("1", 0),
            ("0111", 15),
            ("001", 1),
            ("0001", 11),
            ("0011", 10),
            ("00001", 9),
            ("00101", 8),
            ("000001", 7),
            ("001001", 6),
            ("0000001", 5),
            ("0010001", 4),
            ("00000001", 3),
            ("00100001", 2),
            ("000000001", 14),
            ("0101", 13),
            ("0110", 12),
        ];
        let v = tables::decode_vlc(r, RUN15)? as usize;
        if v > zeros_left {
            return Err(Error::Invalid("run_before > zeros_left (large)"));
        }
        return Ok(v);
    }
    let run = tables::read_unary(r)? as usize;
    if run > zeros_left {
        return Err(Error::Invalid("run_before > zeros_left"));
    }
    Ok(run)
}

/// Parse one residual block. `nc` selects the coeff_token table and the
/// initial level suffix length. `scan` gives raster indices in scan
/// order (excluding the DC position for AC blocks: caller passes the
/// full scan and `is_ac` handling is done by the caller placing levels).
/// Returns levels in raster order (size = scan.len()).
pub fn parse_residual_block(
    r: &mut BitReader,
    nc: usize,
    is_dc: bool,
    scan: &[usize],
) -> Result<Vec<i32>> {
    let block_size = scan.len();
    let table = tables::coeff_token_table(nc);
    let token = tables::decode_vlc(r, table)?;
    let (total, trailing) = tables::unpack_coeff_token(token);
    let mut out = vec![0i32; 16];
    if std::env::var_os("OC_AVC_DEBUG").is_some() { eprintln!("  coeff_token nc={} dc={} total={} trailing={} bitpos={}", nc, is_dc, total, trailing, r.bit_pos()); }
    if total == 0 {
        return Ok(out);
    }
    if total > block_size {
        return Err(Error::Invalid("TotalCoeff exceeds block size"));
    }
    let mut suffix_len: u32 = if is_dc {
        6
    } else if nc >= 8 {
        0
    } else {
        1
    };
    let mut levels_coded: Vec<i32> = Vec::with_capacity(total);
    let mut prev_sign: i32 = 1;
    for i in 0..total {
        let abs_level = read_level(r, &mut suffix_len)?;
        let sign: i32;
        if i < trailing {
            let bit = r.bit()?;
            sign = if bit == 1 { 1 } else { -1 };
            prev_sign = sign;
        } else {
            sign = -prev_sign;
            prev_sign = sign;
        }
        levels_coded.push(sign * abs_level);
    }
    let zeros_left0 = block_size - total;
    let total_zeros = if total < block_size {
        decode_total_zeros(r, zeros_left0)?
    } else {
        0
    };
    // Run-before codes are read in coded order (first coded level is the
    // last coefficient in scan order): each code is the number of zeros
    // after that coefficient toward the end of the scan. One code per
    // coefficient; the zeros before the first coefficient are the
    // remaining zerosLeft after all codes.
    let mut runs_coded = vec![0usize; total];
    let mut zeros_left = total_zeros;
    for j in 0..total {
        let run = decode_run(r, zeros_left)?;
        runs_coded[j] = run;
        if run > zeros_left {
            return Err(Error::Invalid("run_before exceeds zeros_left"));
        }
        zeros_left -= run;
    }
    // Placement from the end of the scan (spec 9.5.8).
    let mut pos: i32 = block_size as i32 - 1;
    for j in 0..total {
        pos -= runs_coded[j] as i32;
        if pos < 0 || pos as usize >= block_size {
            return Err(Error::Invalid("coefficient position out of range"));
        }
        let raster = scan[pos as usize];
        out[raster] = levels_coded[j];
        pos -= 1;
    }
    Ok(out)
}

/// MF scaling factors by QPmod6 and position category.
/// Category index: 0=(even,even), 1=mixed, 2=(odd,odd).
pub const MF4: [[i32; 3]; 6] = [
    [10, 13, 16],
    [11, 14, 18],
    [13, 16, 20],
    [14, 18, 23],
    [16, 20, 25],
    [18, 23, 29],
];

pub fn mf4(qp: i32, x: usize, y: usize) -> i32 {
    let r = ((qp % 6) + 6) % 6;
    let cat = match ((x & 1) + (y & 1)) {
        0 => 0,
        2 => 2,
        _ => 1,
    };
    MF4[r as usize][cat]
}

/// Inverse quantization for a 4x4 block (levels in raster order).
/// `dc_is_zero` indicates the (0,0) coefficient is not part of this
/// block (AC block): its level is forced to 0 by the caller.
pub fn dequant_4x4(levels: &[i32; 16], qp: i32) -> [[i32; 4]; 4] {
    let shift = (qp / 6) as u32;
    let mut w = [[0i32; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            let lvl = levels[y * 4 + x];
            w[y][x] = (lvl * mf4(qp, x, y)) << shift;
        }
    }
    w
}

/// Dequantize a DC coefficient with the (0,0) scaling factor.
pub fn dequant_dc(level: i32, qp: i32) -> i32 {
    // DC coefficients carry three extra left shifts relative to AC
    // coefficients; combined with the (h+1)>>1 stages of the inverse
    // Hadamard transform this gives the spec DC scaling.
    let shift = (qp / 6) as u32 + 3;
    (level * mf4(qp, 0, 0)) << shift
}

/// 4x4 inverse core transform (8.5.13) on a dequantized block.
/// Returns residual samples (already shifted by >>6 with rounding).
pub fn inverse_transform_4x4(w: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    // Horizontal pass (rows = columns of the spec's notation transposed;
    // the operation is separable and symmetric in application order
    // because the same 1-D transform is applied to rows then columns).
    let mut tmp = [[0i32; 4]; 4];
    for i in 0..4 {
        let (a, b, c, d) = (w[i][0], w[i][1], w[i][2], w[i][3]);
        let h0 = a + c;
        let h1 = a - c;
        let h2 = (b >> 1) - d;
        let h3 = b + (d >> 1);
        tmp[i][0] = h0 + h3;
        tmp[i][1] = h1 + h2;
        tmp[i][2] = h1 - h2;
        tmp[i][3] = h0 - h3;
    }
    let mut e = [[0i32; 4]; 4];
    for j in 0..4 {
        let (a, b, c, d) = (tmp[0][j], tmp[1][j], tmp[2][j], tmp[3][j]);
        let h0 = a + c;
        let h1 = a - c;
        let h2 = (b >> 1) - d;
        let h3 = b + (d >> 1);
        e[0][j] = h0 + h3;
        e[1][j] = h1 + h2;
        e[2][j] = h1 - h2;
        e[3][j] = h0 - h3;
    }
    let mut out = [[0i32; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            out[y][x] = (e[y][x] + 32) >> 6;
        }
    }
    out
}

/// Inverse Hadamard transform for the Intra_16x16 luma DC block (4x4).
pub fn inverse_hadamard_4x4(w: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
    let mut tmp = [[0i32; 4]; 4];
    for i in 0..4 {
        let (a, b, c, d) = (w[i][0], w[i][1], w[i][2], w[i][3]);
        tmp[i][0] = (a + b + c + d + 1) >> 1;
        tmp[i][1] = (a + b - c - d + 1) >> 1;
        tmp[i][2] = (a - b + c - d + 1) >> 1;
        tmp[i][3] = (a - b - c + d + 1) >> 1;
    }
    let mut out = [[0i32; 4]; 4];
    for j in 0..4 {
        let (a, b, c, d) = (tmp[0][j], tmp[1][j], tmp[2][j], tmp[3][j]);
        out[0][j] = (a + b + c + d + 1) >> 1;
        out[1][j] = (a + b - c - d + 1) >> 1;
        out[2][j] = (a - b + c - d + 1) >> 1;
        out[3][j] = (a - b - c + d + 1) >> 1;
    }
    out
}

/// Inverse Hadamard transform for a chroma DC block (2x2).
pub fn inverse_hadamard_2x2(w: &[[i32; 2]; 2]) -> [[i32; 2]; 2] {
    let mut tmp = [[0i32; 2]; 2];
    for i in 0..2 {
        tmp[i][0] = (w[i][0] + w[i][1] + 1) >> 1;
        tmp[i][1] = (w[i][0] - w[i][1] + 1) >> 1;
    }
    let mut out = [[0i32; 2]; 2];
    for j in 0..2 {
        out[0][j] = (tmp[0][j] + tmp[1][j] + 1) >> 1;
        out[1][j] = (tmp[0][j] - tmp[1][j] + 1) >> 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_transform_constant() {
        // DC-only dequantized block -> constant residual after transform.
        let mut w = [[0i32; 4]; 4];
        w[0][0] = 640;
        let e = inverse_transform_4x4(&w);
        for row in e.iter() {
            for &v in row.iter() {
                assert_eq!(v, 10);
            }
        }
    }
}
