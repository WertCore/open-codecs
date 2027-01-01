//! Intra prediction (RFC 6386 section 12).
//!
//! Border conventions (section 12): samples above the top row are 127 and
//! those left of the left edge 129. The caller puts them there, so only
//! DC_PRED, which leaves them out, needs to know about the edges.

use crate::tables::{
    B_DC, B_HD, B_HE, B_LD, B_RD, B_TM, B_VE, B_VL, B_VR, DC_PRED, H_PRED, V_PRED,
};

/// Predict an N×N block (N = 16 luma or 8 chroma) in mode DC/V/H/TM_PRED.
/// `edges` says whether there is a macroblock above and one to the left.
#[inline(always)]
pub fn predict_block<const N: usize>(
    mode: u8,
    above: &[u8; N],
    left: &[u8; N],
    corner: u8,
    edges: (bool, bool),
    dst: &mut [u8],
    stride: usize,
) {
    let rows = dst.chunks_mut(stride).take(N);
    match mode {
        DC_PRED => {
            let sum = |v: &[u8; N]| v.iter().map(|&v| v as usize).sum::<usize>();
            // Section 12.2: the average of the edges that there are.
            let dc = match edges {
                (true, true) => (sum(above) + sum(left) + N) / (2 * N),
                (true, false) => (sum(above) + N / 2) / N,
                (false, true) => (sum(left) + N / 2) / N,
                (false, false) => 128,
            };
            rows.for_each(|row| row[..N].fill(dc as u8));
        }
        V_PRED => rows.for_each(|row| row[..N].copy_from_slice(above)),
        H_PRED => rows.zip(left).for_each(|(row, &l)| row[..N].fill(l)),
        _ => {
            // TM_PRED
            for (row, &l) in rows.zip(left) {
                let d = l as i16 - corner as i16;
                let row: &mut [u8; N] = (&mut row[..N]).try_into().unwrap();
                for x in 0..N {
                    row[x] = (above[x] as i16 + d).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Predict one 4x4 subblock in one of the ten modes of section 11.2, by the
/// pseudocode of section 12.3. `edge` is the array E of that section: the
/// column to the left from the bottom up, the corner, and the eight samples
/// above and to the right.
#[inline(always)]
pub fn predict_subblock(mode: u8, edge: &[u8; 13], dst: &mut [u8], stride: usize) {
    let e = edge.map(u16::from);
    let avg2 = |k: usize| ((e[k] + e[k + 1] + 1) >> 1) as u8;
    let avg3 = |k: usize| ((e[k - 1] + 2 * e[k] + e[k + 1] + 2) >> 2) as u8;
    // Beyond an end of the array its last sample is used twice.
    let first = ((3 * e[0] + e[1] + 2) >> 2) as u8;
    let last = ((e[11] + 3 * e[12] + 2) >> 2) as u8;
    let rows: [[u8; 4]; 4] = match mode {
        B_DC => {
            let sum: u16 = e[0..4].iter().sum::<u16>() + e[5..9].iter().sum::<u16>();
            [[((sum + 4) >> 3) as u8; 4]; 4]
        }
        B_TM => [3, 2, 1, 0].map(|l| {
            [5, 6, 7, 8].map(|a| (e[l] as i16 + e[a] as i16 - e[4] as i16).clamp(0, 255) as u8)
        }),
        B_VE => [[avg3(5), avg3(6), avg3(7), avg3(8)]; 4],
        B_HE => [[avg3(3); 4], [avg3(2); 4], [avg3(1); 4], [first; 4]],
        B_LD => {
            let d = [avg3(6), avg3(7), avg3(8), avg3(9), avg3(10), avg3(11), last];
            [0, 1, 2, 3].map(|r| [d[r], d[r + 1], d[r + 2], d[r + 3]])
        }
        B_RD => {
            let d = [avg3(1), avg3(2), avg3(3), avg3(4), avg3(5), avg3(6), avg3(7)];
            [3, 2, 1, 0].map(|r| [d[r], d[r + 1], d[r + 2], d[r + 3]])
        }
        B_VR => {
            let (even, odd) = ([avg2(4), avg2(5), avg2(6), avg2(7)], [avg3(4), avg3(5), avg3(6), avg3(7)]);
            [
                even,
                odd,
                [avg3(3), even[0], even[1], even[2]],
                [avg3(2), odd[0], odd[1], odd[2]],
            ]
        }
        B_VL => [
            [avg2(5), avg2(6), avg2(7), avg2(8)],
            [avg3(6), avg3(7), avg3(8), avg3(9)],
            [avg2(6), avg2(7), avg2(8), avg3(10)],
            [avg3(7), avg3(8), avg3(9), avg3(11)],
        ],
        B_HD => {
            let d = [
                avg2(0), avg3(1), avg2(1), avg3(2), avg2(2), avg3(3), avg2(3), avg3(4), avg3(5),
                avg3(6),
            ];
            [6, 4, 2, 0].map(|r| [d[r], d[r + 1], d[r + 2], d[r + 3]])
        }
        _ => {
            // B_HU
            let d = [
                avg2(2), avg3(2), avg2(1), avg3(1), avg2(0), first, edge[0], edge[0], edge[0],
                edge[0],
            ];
            [0, 2, 4, 6].map(|r| [d[r], d[r + 1], d[r + 2], d[r + 3]])
        }
    };
    for (out, row) in dst.chunks_mut(stride).zip(rows) {
        out[..4].copy_from_slice(&row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{B_HU, TM_PRED};

    /// Section 12.3 spelled out: `b[r][c]` for each mode, with A, L and P as
    /// they are named there.
    fn spelled_out(mode: u8, a: [i32; 8], l: [i32; 4], p: i32) -> [[i32; 4]; 4] {
        let e = [l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3]];
        let avg2 = |x: i32, y: i32| (x + y + 1) >> 1;
        let avg3 = |x: i32, y: i32, z: i32| (x + y + y + z + 2) >> 2;
        let a3 = |k: usize| avg3(if k == 0 { p } else { a[k - 1] }, a[k], a[k + 1]);
        let l3 = |k: usize| avg3(if k == 0 { p } else { l[k - 1] }, l[k], l[k + 1]);
        let e3 = |k: usize| avg3(e[k - 1], e[k], e[k + 1]);
        let e2 = |k: usize| avg2(e[k], e[k + 1]);
        let mut b = [[0; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                b[r][c] = match mode {
                    B_DC => (a[..4].iter().sum::<i32>() + l.iter().sum::<i32>() + 4) >> 3,
                    B_TM => (l[r] + a[c] - p).clamp(0, 255),
                    B_VE => a3(c),
                    B_HE if r == 3 => avg3(l[2], l[3], l[3]),
                    B_HE => l3(r),
                    B_LD if r + c == 6 => avg3(a[6], a[7], a[7]),
                    B_LD => a3(r + c + 1),
                    B_RD => e3(4 + c - r),
                    B_VR => match (r, c) {
                        (3, 0) => e3(2),
                        (2, 0) => e3(3),
                        _ if r % 2 == 0 => e2(4 + c - r / 2),
                        _ => e3(5 + c - r / 2 - 1),
                    },
                    B_VL => match (r, c) {
                        (2, 3) => a3(5),
                        (3, 3) => a3(6),
                        _ if r % 2 == 0 => avg2(a[c + r / 2], a[c + r / 2 + 1]),
                        _ => a3(c + r / 2 + 1),
                    },
                    B_HD => match (r, c) {
                        (0, 2) => e3(5),
                        (0, 3) => e3(6),
                        _ if c % 2 == 0 => e2(3 + c / 2 - r),
                        _ => e3(4 + c / 2 - r),
                    },
                    _ => match 2 * r + c {
                        i if i > 5 => l[3],
                        5 => avg3(l[2], l[3], l[3]),
                        i if i % 2 == 0 => avg2(l[i / 2], l[i / 2 + 1]),
                        i => l3(i / 2 + 1),
                    },
                };
            }
        }
        b
    }

    #[test]
    fn subblock_modes_match_the_pseudocode() {
        let mut x = 5u32;
        let mut random = || {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        };
        for _ in 0..2000 {
            let edge = [0; 13].map(|_| random());
            let e = edge.map(i32::from);
            let a = [e[5], e[6], e[7], e[8], e[9], e[10], e[11], e[12]];
            for mode in B_DC..=B_HU {
                let mut out = [0u8; 4 * 7];
                predict_subblock(mode, &edge, &mut out, 7);
                let expected = spelled_out(mode, a, [e[3], e[2], e[1], e[0]], e[4]);
                for r in 0..4 {
                    let row: Vec<i32> = out[7 * r..7 * r + 4].iter().map(|&v| v.into()).collect();
                    assert_eq!(row, expected[r], "mode {mode} row {r}");
                }
            }
        }
    }

    #[test]
    fn dc_leaves_out_the_edges_that_are_missing() {
        let mut out = [0u8; 64];
        let mut dc = |above, left| {
            predict_block::<8>(DC_PRED, &[10; 8], &[21; 8], 0, (above, left), &mut out, 8);
            assert!(out.iter().all(|&v| v == out[0]));
            out[0]
        };
        assert_eq!(dc(false, false), 128);
        assert_eq!(dc(true, false), 10);
        assert_eq!(dc(false, true), 21);
        assert_eq!(dc(true, true), 16);
    }

    #[test]
    fn true_motion_continues_the_edges_and_is_cut_off() {
        let above = [0, 50, 100, 150, 200, 250, 255, 7];
        let left = [100, 0, 255, 90, 110, 130, 100, 100];
        let mut out = [0u8; 64];
        predict_block::<8>(TM_PRED, &above, &left, 100, (true, true), &mut out, 8);
        assert_eq!(out[..8], above);
        assert_eq!(out[8..16], [0, 0, 0, 50, 100, 150, 155, 0]);
        assert_eq!(out[16..24], [155, 205, 255, 255, 255, 255, 255, 162]);
    }
}
