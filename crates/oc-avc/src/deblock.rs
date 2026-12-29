//! Deblocking filter process for progressive frames (H.264 8.7):
//! macroblocks in raster order, luma then chroma, vertical edges left
//! to right then horizontal edges top to bottom, boundary strength per
//! 8.7.2.1 and the bS < 4 / bS = 4 filters of 8.7.2.3 / 8.7.2.4.

use crate::decoder::CurrentPicture;
use crate::mbinfo::{quad_of, MbInfo};

/// alpha' (Table 8-16) by indexA.
const ALPHA: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20,
    22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226,
    255, 255,
];
/// beta' (Table 8-16) by indexB.
const BETA: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];
/// t'C0 (Table 8-17) by bS - 1 and indexA.
const TC0: [[i32; 52]; 3] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 10, 11, 12, 13, 15, 17,
    ],
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2,
        2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 23, 25,
    ],
];

/// Boundary strength between 4x4 blocks `pb` of `p` and `qb` of `q` (8.7.2.1).
pub fn boundary_strength(p: &MbInfo, pb: usize, q: &MbInfo, qb: usize, mb_edge: bool) -> u8 {
    if p.intra || q.intra {
        return if mb_edge { 4 } else { 3 };
    }
    if p.nonzero[pb] || q.nonzero[qb] {
        return 2;
    }
    let motion = |m: &MbInfo, b: usize| -> ([(i32, [i32; 2]); 2], usize) {
        let qd = quad_of(b);
        let mut v = [(0, [0, 0]); 2];
        let mut n = 0;
        for list in 0..2 {
            if m.ref_idx[list][qd] >= 0 {
                v[n] = (m.ref_pic[list][qd], m.mv[list][b]);
                n += 1;
            }
        }
        (v, n)
    };
    let far = |a: [i32; 2], b: [i32; 2]| (a[0] - b[0]).abs() >= 4 || (a[1] - b[1]).abs() >= 4;
    let (pm, pn) = motion(p, pb);
    let (qm, qn) = motion(q, qb);
    if pn != qn {
        return 1;
    }
    match pn {
        1 => (pm[0].0 != qm[0].0 || far(pm[0].1, qm[0].1)) as u8,
        2 => {
            let (p0, p1) = (pm[0], pm[1]);
            let (q0, q1) = (qm[0], qm[1]);
            let same = (p0.0 == q0.0 && p1.0 == q1.0) || (p0.0 == q1.0 && p1.0 == q0.0);
            if !same {
                return 1;
            }
            if p0.0 != p1.0 {
                // Two different pictures: compare the vectors per picture.
                let (qa, qb2) = if p0.0 == q0.0 { (q0, q1) } else { (q1, q0) };
                (far(p0.1, qa.1) || far(p1.1, qb2.1)) as u8
            } else {
                // Both vectors reference the same picture.
                let straight = far(p0.1, q0.1) || far(p1.1, q1.1);
                let cross = far(p0.1, q1.1) || far(p1.1, q0.1);
                (straight && cross) as u8
            }
        }
        _ => 0,
    }
}

struct EdgeParams {
    alpha: i32,
    beta: i32,
    index_a: usize,
}

fn params(qp_av: i32, off_a: i32, off_b: i32) -> EdgeParams {
    let index_a = (qp_av + off_a).clamp(0, 51) as usize;
    let index_b = (qp_av + off_b).clamp(0, 51) as usize;
    EdgeParams {
        alpha: ALPHA[index_a],
        beta: BETA[index_b],
        index_a,
    }
}

/// Filter one line of luma samples across an edge. `s` holds the
/// samples at offsets -4..4 from the edge via `idx(i)`.
#[inline]
fn filter_luma(s: &mut [u8], at: impl Fn(isize) -> usize, bs: u8, e: &EdgeParams) {
    let p = |i: isize| s[at(-1 - i)] as i32;
    let q = |i: isize| s[at(i)] as i32;
    let (p0, p1, p2, q0, q1, q2) = (p(0), p(1), p(2), q(0), q(1), q(2));
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();
    if bs < 4 {
        let tc0 = TC0[bs as usize - 1][e.index_a];
        let tc = tc0 + (ap < e.beta) as i32 + (aq < e.beta) as i32;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        s[at(-1)] = (p0 + delta).clamp(0, 255) as u8;
        s[at(0)] = (q0 - delta).clamp(0, 255) as u8;
        if ap < e.beta {
            s[at(-2)] =
                (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0)) as u8;
        }
        if aq < e.beta {
            s[at(1)] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0)) as u8;
        }
    } else {
        let p3 = p(3);
        let q3 = q(3);
        let strong = (p0 - q0).abs() < ((e.alpha >> 2) + 2);
        if ap < e.beta && strong {
            s[at(-1)] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
            s[at(-2)] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
            s[at(-3)] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
        } else {
            s[at(-1)] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        }
        if aq < e.beta && strong {
            s[at(0)] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
            s[at(1)] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
            s[at(2)] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
        } else {
            s[at(0)] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

#[inline]
fn filter_chroma(s: &mut [u8], at: impl Fn(isize) -> usize, bs: u8, e: &EdgeParams) {
    let (p0, p1, q0, q1) = (
        s[at(-1)] as i32,
        s[at(-2)] as i32,
        s[at(0)] as i32,
        s[at(1)] as i32,
    );
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    if bs < 4 {
        let tc = TC0[bs as usize - 1][e.index_a] + 1;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        s[at(-1)] = (p0 + delta).clamp(0, 255) as u8;
        s[at(0)] = (q0 - delta).clamp(0, 255) as u8;
    } else {
        s[at(-1)] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        s[at(0)] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    }
}

pub fn deblock_picture(cur: &mut CurrentPicture) {
    let w = cur.width_mbs;
    let h = cur.height_mbs;
    let chroma = cur.sps.chroma_format_idc == 1;
    let infos = &cur.mb_infos;
    let pic = &mut cur.picture;
    let ys = pic.y.width;
    let cs = pic.u.width;
    for my in 0..h {
        for mx in 0..w {
            let addr = my * w + mx;
            let q = &infos[addr];
            if !q.decoded() {
                continue;
            }
            let sl = match cur.slices.get(q.slice as usize) {
                Some(s) => *s,
                None => continue,
            };
            if sl.disable_deblocking_filter_idc == 1 {
                continue;
            }
            let (off_a, off_b) = (sl.filter_offset_a, sl.filter_offset_b);
            let neighbour = |a: usize| -> Option<&MbInfo> {
                let m = &infos[a];
                if !m.decoded() || (sl.disable_deblocking_filter_idc == 2 && m.slice != q.slice) {
                    None
                } else {
                    Some(m)
                }
            };
            let left = if mx > 0 { neighbour(addr - 1) } else { None };
            let top = if my > 0 { neighbour(addr - w) } else { None };
            let qp_of = |m: &MbInfo| m.qp as i32;
            // bS per edge (0..4) per 4-sample segment (0..4), both directions.
            let mut bs_v = [[0u8; 4]; 4];
            let mut bs_h = [[0u8; 4]; 4];
            for e in 0..4 {
                for k in 0..4 {
                    // vertical edge e, rows of block row k
                    let qb = k * 4 + e;
                    bs_v[e][k] = if e == 0 {
                        match left {
                            Some(p) => boundary_strength(p, k * 4 + 3, q, qb, true),
                            None => 0,
                        }
                    } else if q.transform8 && e % 2 == 1 {
                        0
                    } else {
                        boundary_strength(q, qb - 1, q, qb, false)
                    };
                    let qb = e * 4 + k;
                    bs_h[e][k] = if e == 0 {
                        match top {
                            Some(p) => boundary_strength(p, 12 + k, q, qb, true),
                            None => 0,
                        }
                    } else if q.transform8 && e % 2 == 1 {
                        0
                    } else {
                        boundary_strength(q, qb - 4, q, qb, false)
                    };
                }
            }
            let (x0, y0) = (mx * 16, my * 16);
            // Luma vertical edges.
            for e in 0..4 {
                let p_mb = if e == 0 { left } else { Some(q) };
                let Some(p_mb) = p_mb else { continue };
                let prm = params((qp_of(p_mb) + qp_of(q) + 1) >> 1, off_a, off_b);
                for k in 0..4 {
                    let bs = bs_v[e][k];
                    if bs == 0 {
                        continue;
                    }
                    for r in 0..4 {
                        let base = (y0 + 4 * k + r) * ys + x0 + 4 * e;
                        filter_luma(&mut pic.y.data, |i| (base as isize + i) as usize, bs, &prm);
                    }
                }
            }
            // Luma horizontal edges.
            for e in 0..4 {
                let p_mb = if e == 0 { top } else { Some(q) };
                let Some(p_mb) = p_mb else { continue };
                let prm = params((qp_of(p_mb) + qp_of(q) + 1) >> 1, off_a, off_b);
                for k in 0..4 {
                    let bs = bs_h[e][k];
                    if bs == 0 {
                        continue;
                    }
                    for c in 0..4 {
                        let base = (y0 + 4 * e) * ys + x0 + 4 * k + c;
                        filter_luma(
                            &mut pic.y.data,
                            |i| (base as isize + i * ys as isize) as usize,
                            bs,
                            &prm,
                        );
                    }
                }
            }
            if !chroma {
                continue;
            }
            let (cx0, cy0) = (mx * 8, my * 8);
            for comp in 0..2 {
                let plane = if comp == 0 {
                    &mut pic.u.data
                } else {
                    &mut pic.v.data
                };
                let qpc = |m: &MbInfo| m.qpc[comp] as i32;
                // Vertical chroma edges at chroma x = 0 and 4 (luma edges 0 and 2).
                for (ce, le) in [(0usize, 0usize), (1, 2)] {
                    let p_mb = if ce == 0 { left } else { Some(q) };
                    let Some(p_mb) = p_mb else { continue };
                    let prm = params((qpc(p_mb) + qpc(q) + 1) >> 1, off_a, off_b);
                    for row in 0..8 {
                        let bs = bs_v[le][(2 * row) / 4];
                        if bs == 0 {
                            continue;
                        }
                        let base = (cy0 + row) * cs + cx0 + 4 * ce;
                        filter_chroma(plane, |i| (base as isize + i) as usize, bs, &prm);
                    }
                }
                for (ce, le) in [(0usize, 0usize), (1, 2)] {
                    let p_mb = if ce == 0 { top } else { Some(q) };
                    let Some(p_mb) = p_mb else { continue };
                    let prm = params((qpc(p_mb) + qpc(q) + 1) >> 1, off_a, off_b);
                    for col in 0..8 {
                        let bs = bs_h[le][(2 * col) / 4];
                        if bs == 0 {
                            continue;
                        }
                        let base = (cy0 + 4 * ce) * cs + cx0 + col;
                        filter_chroma(
                            plane,
                            |i| (base as isize + i * cs as isize) as usize,
                            bs,
                            &prm,
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inter(mv: [i32; 2], pic: i32) -> MbInfo {
        let mut m = MbInfo {
            slice: 0,
            ..MbInfo::default()
        };
        for b in 0..16 {
            m.mv[0][b] = mv;
        }
        m.ref_idx[0] = [0; 4];
        m.ref_pic[0] = [pic; 4];
        m
    }

    #[test]
    fn strength_rules() {
        let a = inter([0, 0], 7);
        let intra = MbInfo {
            slice: 0,
            intra: true,
            ..MbInfo::default()
        };
        assert_eq!(boundary_strength(&intra, 3, &a, 0, true), 4);
        assert_eq!(boundary_strength(&intra, 3, &a, 0, false), 3);
        let mut coded = inter([0, 0], 7);
        coded.nonzero[0] = true;
        assert_eq!(boundary_strength(&a, 3, &coded, 0, true), 2);
        assert_eq!(boundary_strength(&a, 3, &inter([3, 0], 7), 0, false), 0);
        assert_eq!(boundary_strength(&a, 3, &inter([4, 0], 7), 0, false), 1);
        assert_eq!(boundary_strength(&a, 3, &inter([0, 0], 8), 0, false), 1);
    }

    #[test]
    fn strong_filter_smooths_a_step() {
        let mut s = [100u8, 100, 100, 100, 150, 150, 150, 150];
        let e = params(40, 0, 0);
        filter_luma(&mut s, |i| (4 + i) as usize, 4, &e);
        assert!(s[3] > 100 && s[4] < 150);
        let mut flat = [90u8; 8];
        filter_luma(&mut flat, |i| (4 + i) as usize, 4, &e);
        assert_eq!(flat, [90u8; 8]);
    }
}
