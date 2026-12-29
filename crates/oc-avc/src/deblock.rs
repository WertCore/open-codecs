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

/// Per-line filter parameters for one edge of up to 16 lines.
#[derive(Clone, Copy, Default)]
pub struct Lanes {
    pub alpha: [u8; 16],
    /// (alpha >> 2) + 2, the strong-filter threshold of 8-460.
    pub alpha4: [u8; 16],
    pub beta: [u8; 16],
    pub tc0: [u8; 16],
    /// 0xFF on lines whose bS is non-zero.
    pub on: [u8; 16],
}

/// The eight sample rows p3..q3 of an edge; lane i is line i.
pub type EdgeRows = [[u8; 16]; 8];

/// Scalar reference for [`filter_rows`]: every lane is filtered by
/// `filter_luma` / `filter_chroma` exactly as 8.7.2.3 / 8.7.2.4 state.
pub fn filter_rows_scalar(rows: &mut EdgeRows, strong: bool, chroma: bool, l: &Lanes) {
    for lane in 0..16 {
        if l.on[lane] == 0 {
            continue;
        }
        let mut line = [0u8; 8];
        for (i, v) in line.iter_mut().enumerate() {
            *v = rows[i][lane];
        }
        let prm = LaneParams {
            alpha: l.alpha[lane] as i32,
            beta: l.beta[lane] as i32,
            tc0: l.tc0[lane] as i32,
        };
        if chroma {
            filter_chroma_line(&mut line, strong, &prm);
        } else {
            filter_luma_line(&mut line, strong, &prm);
        }
        for (i, v) in line.iter().enumerate() {
            rows[i][lane] = *v;
        }
    }
}

struct LaneParams {
    alpha: i32,
    beta: i32,
    tc0: i32,
}

/// One luma line p3..q3 (8.7.2.3 / 8.7.2.4) with an explicit tc0.
fn filter_luma_line(s: &mut [u8; 8], strong: bool, e: &LaneParams) {
    let (p3, p2, p1, p0) = (s[0] as i32, s[1] as i32, s[2] as i32, s[3] as i32);
    let (q0, q1, q2, q3) = (s[4] as i32, s[5] as i32, s[6] as i32, s[7] as i32);
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    let ap = (p2 - p0).abs() < e.beta;
    let aq = (q2 - q0).abs() < e.beta;
    if !strong {
        let tc = e.tc0 + ap as i32 + aq as i32;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        s[3] = (p0 + delta).clamp(0, 255) as u8;
        s[4] = (q0 - delta).clamp(0, 255) as u8;
        if ap {
            s[2] = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-e.tc0, e.tc0)) as u8;
        }
        if aq {
            s[5] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-e.tc0, e.tc0)) as u8;
        }
    } else {
        let sb = (p0 - q0).abs() < ((e.alpha >> 2) + 2);
        if ap && sb {
            s[3] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
            s[2] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
            s[1] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
        } else {
            s[3] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        }
        if aq && sb {
            s[4] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
            s[5] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
            s[6] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
        } else {
            s[4] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    }
}

/// One chroma line (rows 2..6 of p3..q3 are p1, p0, q0, q1).
fn filter_chroma_line(s: &mut [u8; 8], strong: bool, e: &LaneParams) {
    let (p1, p0, q0, q1) = (s[2] as i32, s[3] as i32, s[4] as i32, s[5] as i32);
    if !((p0 - q0).abs() < e.alpha && (p1 - p0).abs() < e.beta && (q1 - q0).abs() < e.beta) {
        return;
    }
    if !strong {
        let tc = e.tc0 + 1;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        s[3] = (p0 + delta).clamp(0, 255) as u8;
        s[4] = (q0 - delta).clamp(0, 255) as u8;
    } else {
        s[3] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        s[4] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    }
}

/// Filter the 16 lines of an edge held in `rows` (p3..q3). `strong`
/// selects the bS = 4 filter for every line, otherwise lines with a
/// non-zero bS use the bS < 4 filter with their own tc0.
pub fn filter_rows(rows: &mut EdgeRows, strong: bool, chroma: bool, l: &Lanes) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: operates only on the fixed-size arrays passed in; NEON is
    // a baseline aarch64 feature.
    unsafe {
        neon::filter(rows, strong, chroma, l)
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above; SSE2 is a baseline x86_64 feature.
    unsafe {
        sse2::filter(rows, strong, chroma, l)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    filter_rows_scalar(rows, strong, chroma, l)
}

/// Read the 8 columns starting at `a[at]` of 8 rows of `a` (lanes 0..8)
/// and 8 rows of `b` at `b[bt]` (lanes 8..16) as edge rows.
fn load_cols(a: &[u8], at: usize, b: &[u8], bt: usize, stride: usize) -> EdgeRows {
    assert!(at + 7 * stride + 8 <= a.len() && bt + 7 * stride + 8 <= b.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the 8x8 windows were bounds-checked above.
    unsafe {
        neon::load_cols(a.as_ptr().add(at), b.as_ptr().add(bt), stride)
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the 8x8 windows were bounds-checked above.
    unsafe {
        sse2::load_cols(a.as_ptr().add(at), b.as_ptr().add(bt), stride)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let mut rows = [[0u8; 16]; 8];
        for (c, row) in rows.iter_mut().enumerate() {
            for r in 0..8 {
                row[r] = a[at + r * stride + c];
                row[r + 8] = b[bt + r * stride + c];
            }
        }
        rows
    }
}

/// Inverse of [`load_cols`].
fn store_cols(rows: &EdgeRows, a: &mut [u8], at: usize, b: &mut [u8], bt: usize, stride: usize) {
    assert!(at + 7 * stride + 8 <= a.len() && bt + 7 * stride + 8 <= b.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the 8x8 windows were bounds-checked above.
    unsafe {
        neon::store_cols(rows, a.as_mut_ptr().add(at), b.as_mut_ptr().add(bt), stride)
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the 8x8 windows were bounds-checked above.
    unsafe {
        sse2::store_cols(rows, a.as_mut_ptr().add(at), b.as_mut_ptr().add(bt), stride)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for (c, row) in rows.iter().enumerate() {
        for r in 0..8 {
            a[at + r * stride + c] = row[r];
            b[bt + r * stride + c] = row[r + 8];
        }
    }
}

/// Filter a vertical luma edge: 16 rows starting at `top`, the edge
/// between columns x-1 and x.
fn luma_vertical(data: &mut [u8], stride: usize, top: usize, x: usize, strong: bool, l: &Lanes) {
    if l.on == [0; 16] {
        return;
    }
    let at = top * stride + x - 4;
    let bt = at + 8 * stride;
    let mut rows = load_cols(data, at, data, bt, stride);
    filter_rows(&mut rows, strong, false, l);
    let (lo, hi) = data.split_at_mut(bt);
    store_cols(&rows, lo, at, hi, 0, stride);
}

/// Filter a horizontal luma edge between rows y-1 and y, columns x..x+16.
fn luma_horizontal(data: &mut [u8], stride: usize, y: usize, x: usize, strong: bool, l: &Lanes) {
    if l.on == [0; 16] {
        return;
    }
    let mut rows = [[0u8; 16]; 8];
    for (i, row) in rows.iter_mut().enumerate() {
        let o = (y + i - 4) * stride + x;
        row.copy_from_slice(&data[o..o + 16]);
    }
    filter_rows(&mut rows, strong, false, l);
    for (i, row) in rows.iter().enumerate().take(7).skip(1) {
        let o = (y + i - 4) * stride + x;
        data[o..o + 16].copy_from_slice(row);
    }
}

/// Is every 4x4 block of `m` predicted from the same pictures with the
/// same vectors, and free of coefficients? Then all its internal edges
/// have bS = 0 (8.7.2.1), and an edge against another such macroblock
/// has one bS for all four segments.
fn uniform_inter(m: &MbInfo) -> bool {
    if m.intra || m.nonzero.iter().any(|&n| n) {
        return false;
    }
    (0..2).all(|l| {
        let r = m.ref_idx[l][0];
        m.ref_idx[l].iter().all(|&x| x == r)
            && m.ref_pic[l].iter().all(|&x| x == m.ref_pic[l][0])
            && (r < 0 || m.mv[l].iter().all(|&v| v == m.mv[l][0]))
    })
}

/// Deblock the whole picture.
pub fn deblock_picture(cur: &mut CurrentPicture) {
    let h = cur.height_mbs;
    deblock_rows(cur, 0..h);
}

/// Deblock macroblock rows `rows`, in raster order (8.7). Rows must be
/// deblocked in increasing order, and only after the row below each one
/// is reconstructed, because intra prediction of that row reads
/// unfiltered samples.
pub fn deblock_rows(cur: &mut CurrentPicture, rows: std::ops::Range<usize>) {
    let w = cur.width_mbs;
    let chroma = cur.sps.chroma_format_idc == 1;
    let infos = &cur.mb_infos;
    let pic = &mut cur.picture;
    let ys = pic.y.width;
    let cs = pic.u.width;
    for my in rows {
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
            let q_uniform = uniform_inter(q);
            let edge_bs = |p: &MbInfo, pb: [usize; 4], qb: [usize; 4]| -> [u8; 4] {
                if q_uniform && uniform_inter(p) {
                    [boundary_strength(p, pb[0], q, qb[0], true); 4]
                } else {
                    [0, 1, 2, 3].map(|k| boundary_strength(p, pb[k], q, qb[k], true))
                }
            };
            if let Some(p) = left {
                bs_v[0] = edge_bs(p, [3, 7, 11, 15], [0, 4, 8, 12]);
            }
            if let Some(p) = top {
                bs_h[0] = edge_bs(p, [12, 13, 14, 15], [0, 1, 2, 3]);
            }
            if !q_uniform {
                for e in 1..4 {
                    if q.transform8 && e % 2 == 1 {
                        continue;
                    }
                    for k in 0..4 {
                        let qb = k * 4 + e;
                        bs_v[e][k] = boundary_strength(q, qb - 1, q, qb, false);
                        let qb = e * 4 + k;
                        bs_h[e][k] = boundary_strength(q, qb - 4, q, qb, false);
                    }
                }
            }
            let (x0, y0) = (mx * 16, my * 16);
            let lanes = |p_mb: &MbInfo, bs: [u8; 4], qp: &dyn Fn(&MbInfo) -> i32, per: usize| {
                let prm = params((qp(p_mb) + qp(q) + 1) >> 1, off_a, off_b);
                let mut l = Lanes::default();
                if prm.alpha == 0 || prm.beta == 0 {
                    return l;
                }
                for i in 0..16 {
                    // Luma: line i is in segment i / 4. Chroma: lanes 0..8 and
                    // 8..16 are lines 0..8 of Cb and Cr, line k in segment k / 2.
                    let b = if per == 4 { bs[i / 4] } else { bs[(i % 8) / 2] };
                    l.alpha[i] = prm.alpha as u8;
                    l.alpha4[i] = ((prm.alpha >> 2) + 2) as u8;
                    l.beta[i] = prm.beta as u8;
                    if b > 0 {
                        l.on[i] = 0xFF;
                        if b < 4 {
                            l.tc0[i] = TC0[b as usize - 1][prm.index_a] as u8;
                        }
                    }
                }
                l
            };
            // Luma vertical edges, then horizontal edges.
            for e in 0..4 {
                let Some(p_mb) = (if e == 0 { left } else { Some(q) }) else {
                    continue;
                };
                if bs_v[e] == [0; 4] {
                    continue;
                }
                let l = lanes(p_mb, bs_v[e], &qp_of, 4);
                luma_vertical(&mut pic.y.data, ys, y0, x0 + 4 * e, bs_v[e][0] == 4, &l);
            }
            for e in 0..4 {
                let Some(p_mb) = (if e == 0 { top } else { Some(q) }) else {
                    continue;
                };
                if bs_h[e] == [0; 4] {
                    continue;
                }
                let l = lanes(p_mb, bs_h[e], &qp_of, 4);
                luma_horizontal(&mut pic.y.data, ys, y0 + 4 * e, x0, bs_h[e][0] == 4, &l);
            }
            if !chroma {
                continue;
            }
            // Chroma: Cb on lanes 0..8, Cr on lanes 8..16; chroma line k
            // uses the bS of luma segment k / 2 (4:2:0).
            let (cx0, cy0) = (mx * 8, my * 8);
            let chroma_lanes = |p_mb: &MbInfo, bs: [u8; 4]| -> Lanes {
                let lu = lanes(p_mb, bs, &|m: &MbInfo| m.qpc[0] as i32, 2);
                let lv = lanes(p_mb, bs, &|m: &MbInfo| m.qpc[1] as i32, 2);
                let mut l = lu;
                l.alpha[8..].copy_from_slice(&lv.alpha[..8]);
                l.alpha4[8..].copy_from_slice(&lv.alpha4[..8]);
                l.beta[8..].copy_from_slice(&lv.beta[..8]);
                l.tc0[8..].copy_from_slice(&lv.tc0[..8]);
                l.on[8..].copy_from_slice(&lv.on[..8]);
                l
            };
            for (ce, le) in [(0usize, 0usize), (1, 2)] {
                let Some(p_mb) = (if ce == 0 { left } else { Some(q) }) else {
                    continue;
                };
                if bs_v[le] == [0; 4] {
                    continue;
                }
                let l = chroma_lanes(p_mb, bs_v[le]);
                if l.on == [0; 16] {
                    continue;
                }
                let at = cy0 * cs + cx0 + 4 * ce - 4;
                let mut rows = load_cols(&pic.u.data, at, &pic.v.data, at, cs);
                filter_rows(&mut rows, bs_v[le][0] == 4, true, &l);
                store_cols(&rows, &mut pic.u.data, at, &mut pic.v.data, at, cs);
            }
            for (ce, le) in [(0usize, 0usize), (1, 2)] {
                let Some(p_mb) = (if ce == 0 { top } else { Some(q) }) else {
                    continue;
                };
                if bs_h[le] == [0; 4] {
                    continue;
                }
                let l = chroma_lanes(p_mb, bs_h[le]);
                if l.on == [0; 16] {
                    continue;
                }
                let y = cy0 + 4 * ce;
                let mut rows = [[0u8; 16]; 8];
                for i in 2..6 {
                    let o = (y + i - 4) * cs + cx0;
                    rows[i][..8].copy_from_slice(&pic.u.data[o..o + 8]);
                    rows[i][8..].copy_from_slice(&pic.v.data[o..o + 8]);
                }
                filter_rows(&mut rows, bs_h[le][0] == 4, true, &l);
                for i in 3..5 {
                    let o = (y + i - 4) * cs + cx0;
                    pic.u.data[o..o + 8].copy_from_slice(&rows[i][..8]);
                    pic.v.data[o..o + 8].copy_from_slice(&rows[i][8..]);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{EdgeRows, Lanes};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn sel(m: uint8x16_t, a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        unsafe { vbslq_u8(m, a, b) }
    }

    /// p0', q0' of the bS < 4 filter (8-462 to 8-468) for 8 lines.
    #[inline(always)]
    unsafe fn delta8(
        p1: uint8x8_t,
        p0: uint8x8_t,
        q0: uint8x8_t,
        q1: uint8x8_t,
        tc: uint8x8_t,
    ) -> (uint8x8_t, uint8x8_t) {
        unsafe {
            let q0p0 = vreinterpretq_s16_u16(vsubl_u8(q0, p0));
            let p1q1 = vreinterpretq_s16_u16(vsubl_u8(p1, q1));
            let d = vrshrq_n_s16::<3>(vaddq_s16(vshlq_n_s16::<2>(q0p0), p1q1));
            let t = vreinterpretq_s16_u16(vmovl_u8(tc));
            let d = vminq_s16(vmaxq_s16(d, vnegq_s16(t)), t);
            (
                vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(p0)), d)),
                vqmovun_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(q0)), d)),
            )
        }
    }

    #[inline(always)]
    unsafe fn delta(
        p1: uint8x16_t,
        p0: uint8x16_t,
        q0: uint8x16_t,
        q1: uint8x16_t,
        tc: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t) {
        unsafe {
            let (a0, b0) = delta8(
                vget_low_u8(p1),
                vget_low_u8(p0),
                vget_low_u8(q0),
                vget_low_u8(q1),
                vget_low_u8(tc),
            );
            let (a1, b1) = delta8(
                vget_high_u8(p1),
                vget_high_u8(p0),
                vget_high_u8(q0),
                vget_high_u8(q1),
                vget_high_u8(tc),
            );
            (vcombine_u8(a0, a1), vcombine_u8(b0, b1))
        }
    }

    /// p1' of the bS < 4 filter (8-470) for 8 lines.
    #[inline(always)]
    unsafe fn side8(
        p2: uint8x8_t,
        p1: uint8x8_t,
        p0: uint8x8_t,
        q0: uint8x8_t,
        tc0: uint8x8_t,
    ) -> uint8x8_t {
        unsafe {
            let avg = vrhadd_u8(p0, q0);
            let x = vsubq_s16(
                vreinterpretq_s16_u16(vaddl_u8(p2, avg)),
                vreinterpretq_s16_u16(vshll_n_u8::<1>(p1)),
            );
            let t = vreinterpretq_s16_u16(vmovl_u8(tc0));
            let x = vminq_s16(vmaxq_s16(vshrq_n_s16::<1>(x), vnegq_s16(t)), t);
            vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(p1)), x))
        }
    }

    #[inline(always)]
    unsafe fn side(
        p2: uint8x16_t,
        p1: uint8x16_t,
        p0: uint8x16_t,
        q0: uint8x16_t,
        tc0: uint8x16_t,
    ) -> uint8x16_t {
        unsafe {
            vcombine_u8(
                side8(
                    vget_low_u8(p2),
                    vget_low_u8(p1),
                    vget_low_u8(p0),
                    vget_low_u8(q0),
                    vget_low_u8(tc0),
                ),
                side8(
                    vget_high_u8(p2),
                    vget_high_u8(p1),
                    vget_high_u8(p0),
                    vget_high_u8(q0),
                    vget_high_u8(tc0),
                ),
            )
        }
    }

    /// Strong-filter candidates for one side (8-475 to 8-480) for 8
    /// lines: (p0 strong, p1 strong, p2 strong, p0 weak).
    #[inline(always)]
    unsafe fn strong8(
        p3: uint8x8_t,
        p2: uint8x8_t,
        p1: uint8x8_t,
        p0: uint8x8_t,
        q0: uint8x8_t,
        q1: uint8x8_t,
    ) -> [uint8x8_t; 4] {
        unsafe {
            let s = vaddw_u8(vaddl_u8(p1, p0), q0);
            [
                vrshrn_n_u16::<3>(vaddw_u8(vaddw_u8(vshlq_n_u16::<1>(s), p2), q1)),
                vrshrn_n_u16::<2>(vaddw_u8(s, p2)),
                vrshrn_n_u16::<3>(vaddq_u16(
                    vshlq_n_u16::<1>(vaddl_u8(p3, p2)),
                    vaddw_u8(s, p2),
                )),
                vrshrn_n_u16::<2>(vaddw_u8(vaddw_u8(vaddl_u8(p1, p0), p1), q1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn strong(
        p3: uint8x16_t,
        p2: uint8x16_t,
        p1: uint8x16_t,
        p0: uint8x16_t,
        q0: uint8x16_t,
        q1: uint8x16_t,
    ) -> [uint8x16_t; 4] {
        unsafe {
            let lo = strong8(
                vget_low_u8(p3),
                vget_low_u8(p2),
                vget_low_u8(p1),
                vget_low_u8(p0),
                vget_low_u8(q0),
                vget_low_u8(q1),
            );
            let hi = strong8(
                vget_high_u8(p3),
                vget_high_u8(p2),
                vget_high_u8(p1),
                vget_high_u8(p0),
                vget_high_u8(q0),
                vget_high_u8(q1),
            );
            [0, 1, 2, 3].map(|i| vcombine_u8(lo[i], hi[i]))
        }
    }

    pub unsafe fn filter(rows: &mut EdgeRows, strong_bs: bool, chroma: bool, l: &Lanes) {
        unsafe {
            let ld = |i: usize| vld1q_u8(rows[i].as_ptr());
            let (p3, p2, p1, p0) = (ld(0), ld(1), ld(2), ld(3));
            let (q0, q1, q2, q3) = (ld(4), ld(5), ld(6), ld(7));
            let alpha = vld1q_u8(l.alpha.as_ptr());
            let beta = vld1q_u8(l.beta.as_ptr());
            let tc0 = vld1q_u8(l.tc0.as_ptr());
            let on = vld1q_u8(l.on.as_ptr());
            let fm = vandq_u8(
                on,
                vandq_u8(
                    vcltq_u8(vabdq_u8(p0, q0), alpha),
                    vandq_u8(
                        vcltq_u8(vabdq_u8(p1, p0), beta),
                        vcltq_u8(vabdq_u8(q1, q0), beta),
                    ),
                ),
            );
            if vmaxvq_u8(fm) == 0 {
                return;
            }
            let st =
                |i: usize, v: uint8x16_t, rows: &mut EdgeRows| vst1q_u8(rows[i].as_mut_ptr(), v);
            if chroma {
                let (np0, nq0) = if strong_bs {
                    let w = |a: uint8x16_t, b: uint8x16_t, c: uint8x16_t| {
                        vcombine_u8(
                            vrshrn_n_u16::<2>(vaddw_u8(
                                vaddw_u8(vaddl_u8(vget_low_u8(a), vget_low_u8(b)), vget_low_u8(a)),
                                vget_low_u8(c),
                            )),
                            vrshrn_n_u16::<2>(vaddw_u8(
                                vaddw_u8(
                                    vaddl_u8(vget_high_u8(a), vget_high_u8(b)),
                                    vget_high_u8(a),
                                ),
                                vget_high_u8(c),
                            )),
                        )
                    };
                    (w(p1, p0, q1), w(q1, q0, p1))
                } else {
                    delta(p1, p0, q0, q1, vaddq_u8(tc0, vdupq_n_u8(1)))
                };
                st(3, sel(fm, np0, p0), rows);
                st(4, sel(fm, nq0, q0), rows);
                return;
            }
            let ap = vcltq_u8(vabdq_u8(p2, p0), beta);
            let aq = vcltq_u8(vabdq_u8(q2, q0), beta);
            if strong_bs {
                let a4 = vld1q_u8(l.alpha4.as_ptr());
                let sb = vcltq_u8(vabdq_u8(p0, q0), a4);
                let sp = vandq_u8(fm, vandq_u8(ap, sb));
                let sq = vandq_u8(fm, vandq_u8(aq, sb));
                let ps = strong(p3, p2, p1, p0, q0, q1);
                let qs = strong(q3, q2, q1, q0, p0, p1);
                st(1, sel(sp, ps[2], p2), rows);
                st(2, sel(sp, ps[1], p1), rows);
                st(3, sel(fm, sel(sp, ps[0], ps[3]), p0), rows);
                st(4, sel(fm, sel(sq, qs[0], qs[3]), q0), rows);
                st(5, sel(sq, qs[1], q1), rows);
                st(6, sel(sq, qs[2], q2), rows);
            } else {
                let one = vdupq_n_u8(1);
                let tc = vaddq_u8(vaddq_u8(tc0, vandq_u8(ap, one)), vandq_u8(aq, one));
                let (np0, nq0) = delta(p1, p0, q0, q1, tc);
                let np1 = side(p2, p1, p0, q0, tc0);
                let nq1 = side(q2, q1, p0, q0, tc0);
                st(2, sel(vandq_u8(fm, ap), np1, p1), rows);
                st(3, sel(fm, np0, p0), rows);
                st(4, sel(fm, nq0, q0), rows);
                st(5, sel(vandq_u8(fm, aq), nq1, q1), rows);
            }
        }
    }

    /// 8x8 byte transpose of each 64-bit half of eight registers.
    #[inline(always)]
    unsafe fn transpose(a: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
        unsafe {
            let b01 = vtrnq_u8(a[0], a[1]);
            let b23 = vtrnq_u8(a[2], a[3]);
            let b45 = vtrnq_u8(a[4], a[5]);
            let b67 = vtrnq_u8(a[6], a[7]);
            let t16 = |x: uint8x16_t, y: uint8x16_t| {
                vtrnq_u16(vreinterpretq_u16_u8(x), vreinterpretq_u16_u8(y))
            };
            let c02 = t16(b01.0, b23.0);
            let c13 = t16(b01.1, b23.1);
            let c46 = t16(b45.0, b67.0);
            let c57 = t16(b45.1, b67.1);
            let t32 = |x: uint16x8_t, y: uint16x8_t| {
                vtrnq_u32(vreinterpretq_u32_u16(x), vreinterpretq_u32_u16(y))
            };
            let d04 = t32(c02.0, c46.0);
            let d15 = t32(c13.0, c57.0);
            let d26 = t32(c02.1, c46.1);
            let d37 = t32(c13.1, c57.1);
            [
                vreinterpretq_u8_u32(d04.0),
                vreinterpretq_u8_u32(d15.0),
                vreinterpretq_u8_u32(d26.0),
                vreinterpretq_u8_u32(d37.0),
                vreinterpretq_u8_u32(d04.1),
                vreinterpretq_u8_u32(d15.1),
                vreinterpretq_u8_u32(d26.1),
                vreinterpretq_u8_u32(d37.1),
            ]
        }
    }

    pub unsafe fn load_cols(a: *const u8, b: *const u8, s: usize) -> EdgeRows {
        unsafe {
            let r = [0, 1, 2, 3, 4, 5, 6, 7]
                .map(|i| vcombine_u8(vld1_u8(a.add(i * s)), vld1_u8(b.add(i * s))));
            let t = transpose(r);
            let mut rows = [[0u8; 16]; 8];
            for i in 0..8 {
                vst1q_u8(rows[i].as_mut_ptr(), t[i]);
            }
            rows
        }
    }

    pub unsafe fn store_cols(rows: &EdgeRows, a: *mut u8, b: *mut u8, s: usize) {
        unsafe {
            let t = transpose([0, 1, 2, 3, 4, 5, 6, 7].map(|i| vld1q_u8(rows[i].as_ptr())));
            for i in 0..8 {
                vst1_u8(a.add(i * s), vget_low_u8(t[i]));
                vst1_u8(b.add(i * s), vget_high_u8(t[i]));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use super::{EdgeRows, Lanes};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn abd(a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a)) }
    }

    /// Unsigned a < b per byte.
    #[inline(always)]
    unsafe fn lt(a: __m128i, b: __m128i) -> __m128i {
        unsafe {
            let z = _mm_cmpeq_epi8(_mm_subs_epu8(b, a), _mm_setzero_si128());
            _mm_xor_si128(z, _mm_set1_epi8(-1))
        }
    }

    #[inline(always)]
    unsafe fn sel(m: __m128i, a: __m128i, b: __m128i) -> __m128i {
        unsafe { _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b)) }
    }

    #[inline(always)]
    unsafe fn lo(x: __m128i) -> __m128i {
        unsafe { _mm_unpacklo_epi8(x, _mm_setzero_si128()) }
    }

    #[inline(always)]
    unsafe fn hi(x: __m128i) -> __m128i {
        unsafe { _mm_unpackhi_epi8(x, _mm_setzero_si128()) }
    }

    /// Apply `f` to the low and high 8 lanes (widened to i16) and pack.
    #[inline(always)]
    unsafe fn halves(
        f: impl Fn(fn(__m128i) -> __m128i) -> __m128i,
        g: impl Fn(fn(__m128i) -> __m128i) -> __m128i,
    ) -> __m128i {
        unsafe { _mm_packus_epi16(f(|x| lo(x)), g(|x| hi(x))) }
    }

    #[inline(always)]
    unsafe fn delta(
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
        tc: __m128i,
    ) -> (__m128i, __m128i) {
        unsafe {
            let d = |w: fn(__m128i) -> __m128i| {
                let x = _mm_add_epi16(
                    _mm_slli_epi16::<2>(_mm_sub_epi16(w(q0), w(p0))),
                    _mm_sub_epi16(w(p1), w(q1)),
                );
                let x = _mm_srai_epi16::<3>(_mm_add_epi16(x, _mm_set1_epi16(4)));
                let t = w(tc);
                _mm_min_epi16(_mm_max_epi16(x, _mm_sub_epi16(_mm_setzero_si128(), t)), t)
            };
            let (dl, dh) = (d(|x| lo(x)), d(|x| hi(x)));
            (
                _mm_packus_epi16(_mm_add_epi16(lo(p0), dl), _mm_add_epi16(hi(p0), dh)),
                _mm_packus_epi16(_mm_sub_epi16(lo(q0), dl), _mm_sub_epi16(hi(q0), dh)),
            )
        }
    }

    #[inline(always)]
    unsafe fn side(p2: __m128i, p1: __m128i, p0: __m128i, q0: __m128i, tc0: __m128i) -> __m128i {
        unsafe {
            let avg = _mm_avg_epu8(p0, q0);
            let f = |w: fn(__m128i) -> __m128i| {
                let x = _mm_sub_epi16(_mm_add_epi16(w(p2), w(avg)), _mm_slli_epi16::<1>(w(p1)));
                let t = w(tc0);
                let x = _mm_min_epi16(
                    _mm_max_epi16(
                        _mm_srai_epi16::<1>(x),
                        _mm_sub_epi16(_mm_setzero_si128(), t),
                    ),
                    t,
                );
                _mm_add_epi16(w(p1), x)
            };
            halves(f, f)
        }
    }

    #[inline(always)]
    unsafe fn strong(
        p3: __m128i,
        p2: __m128i,
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
    ) -> [__m128i; 4] {
        unsafe {
            let r = |v: __m128i, n: i32| -> __m128i {
                let v = _mm_add_epi16(v, _mm_set1_epi16(1 << (n - 1)));
                if n == 3 {
                    _mm_srli_epi16::<3>(v)
                } else {
                    _mm_srli_epi16::<2>(v)
                }
            };
            let s0 = |w: fn(__m128i) -> __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(w(p1), w(p0)), w(q0));
                r(
                    _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(s), w(p2)), w(q1)),
                    3,
                )
            };
            let s1 = |w: fn(__m128i) -> __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(w(p1), w(p0)), w(q0));
                r(_mm_add_epi16(s, w(p2)), 2)
            };
            let s2 = |w: fn(__m128i) -> __m128i| {
                let s = _mm_add_epi16(_mm_add_epi16(w(p1), w(p0)), w(q0));
                let t = _mm_slli_epi16::<1>(_mm_add_epi16(w(p3), w(p2)));
                r(_mm_add_epi16(_mm_add_epi16(t, s), w(p2)), 3)
            };
            let s3 = |w: fn(__m128i) -> __m128i| {
                r(
                    _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(w(p1)), w(p0)), w(q1)),
                    2,
                )
            };
            [
                halves(s0, s0),
                halves(s1, s1),
                halves(s2, s2),
                halves(s3, s3),
            ]
        }
    }

    pub unsafe fn filter(rows: &mut EdgeRows, strong_bs: bool, chroma: bool, l: &Lanes) {
        unsafe {
            let ld = |i: usize| _mm_loadu_si128(rows[i].as_ptr() as *const __m128i);
            let (p3, p2, p1, p0) = (ld(0), ld(1), ld(2), ld(3));
            let (q0, q1, q2, q3) = (ld(4), ld(5), ld(6), ld(7));
            let lv = |a: &[u8; 16]| _mm_loadu_si128(a.as_ptr() as *const __m128i);
            let (alpha, beta, tc0, on) = (lv(&l.alpha), lv(&l.beta), lv(&l.tc0), lv(&l.on));
            let fm = _mm_and_si128(
                on,
                _mm_and_si128(
                    lt(abd(p0, q0), alpha),
                    _mm_and_si128(lt(abd(p1, p0), beta), lt(abd(q1, q0), beta)),
                ),
            );
            if _mm_movemask_epi8(fm) == 0 {
                return;
            }
            let st = |i: usize, v: __m128i, rows: &mut EdgeRows| {
                _mm_storeu_si128(rows[i].as_mut_ptr() as *mut __m128i, v)
            };
            if chroma {
                let (np0, nq0) = if strong_bs {
                    let w = |a: __m128i, b: __m128i, c: __m128i| {
                        let f = |x: fn(__m128i) -> __m128i| {
                            let v =
                                _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16::<1>(x(a)), x(b)), x(c));
                            _mm_srli_epi16::<2>(_mm_add_epi16(v, _mm_set1_epi16(2)))
                        };
                        halves(f, f)
                    };
                    (w(p1, p0, q1), w(q1, q0, p1))
                } else {
                    delta(p1, p0, q0, q1, _mm_add_epi8(tc0, _mm_set1_epi8(1)))
                };
                st(3, sel(fm, np0, p0), rows);
                st(4, sel(fm, nq0, q0), rows);
                return;
            }
            let ap = lt(abd(p2, p0), beta);
            let aq = lt(abd(q2, q0), beta);
            if strong_bs {
                let sb = lt(abd(p0, q0), lv(&l.alpha4));
                let sp = _mm_and_si128(fm, _mm_and_si128(ap, sb));
                let sq = _mm_and_si128(fm, _mm_and_si128(aq, sb));
                let ps = strong(p3, p2, p1, p0, q0, q1);
                let qs = strong(q3, q2, q1, q0, p0, p1);
                st(1, sel(sp, ps[2], p2), rows);
                st(2, sel(sp, ps[1], p1), rows);
                st(3, sel(fm, sel(sp, ps[0], ps[3]), p0), rows);
                st(4, sel(fm, sel(sq, qs[0], qs[3]), q0), rows);
                st(5, sel(sq, qs[1], q1), rows);
                st(6, sel(sq, qs[2], q2), rows);
            } else {
                let one = _mm_set1_epi8(1);
                let tc = _mm_add_epi8(
                    _mm_add_epi8(tc0, _mm_and_si128(ap, one)),
                    _mm_and_si128(aq, one),
                );
                let (np0, nq0) = delta(p1, p0, q0, q1, tc);
                let np1 = side(p2, p1, p0, q0, tc0);
                let nq1 = side(q2, q1, p0, q0, tc0);
                st(2, sel(_mm_and_si128(fm, ap), np1, p1), rows);
                st(3, sel(fm, np0, p0), rows);
                st(4, sel(fm, nq0, q0), rows);
                st(5, sel(_mm_and_si128(fm, aq), nq1, q1), rows);
            }
        }
    }

    /// Transpose 8 rows of 8 bytes (low halves of `r`) into four
    /// registers holding columns (0|1), (2|3), (4|5), (6|7).
    #[inline(always)]
    unsafe fn t8x8(r: [__m128i; 8]) -> [__m128i; 4] {
        unsafe {
            let a0 = _mm_unpacklo_epi8(r[0], r[1]);
            let a1 = _mm_unpacklo_epi8(r[2], r[3]);
            let a2 = _mm_unpacklo_epi8(r[4], r[5]);
            let a3 = _mm_unpacklo_epi8(r[6], r[7]);
            let b0 = _mm_unpacklo_epi16(a0, a1);
            let b1 = _mm_unpackhi_epi16(a0, a1);
            let b2 = _mm_unpacklo_epi16(a2, a3);
            let b3 = _mm_unpackhi_epi16(a2, a3);
            [
                _mm_unpacklo_epi32(b0, b2),
                _mm_unpackhi_epi32(b0, b2),
                _mm_unpacklo_epi32(b1, b3),
                _mm_unpackhi_epi32(b1, b3),
            ]
        }
    }

    pub unsafe fn load_cols(a: *const u8, b: *const u8, s: usize) -> EdgeRows {
        unsafe {
            let ra = t8x8(
                [0, 1, 2, 3, 4, 5, 6, 7].map(|i| _mm_loadl_epi64(a.add(i * s) as *const __m128i)),
            );
            let rb = t8x8(
                [0, 1, 2, 3, 4, 5, 6, 7].map(|i| _mm_loadl_epi64(b.add(i * s) as *const __m128i)),
            );
            let mut rows = [[0u8; 16]; 8];
            for k in 0..4 {
                let c0 = _mm_unpacklo_epi64(ra[k], rb[k]);
                let c1 = _mm_unpackhi_epi64(ra[k], rb[k]);
                _mm_storeu_si128(rows[2 * k].as_mut_ptr() as *mut __m128i, c0);
                _mm_storeu_si128(rows[2 * k + 1].as_mut_ptr() as *mut __m128i, c1);
            }
            rows
        }
    }

    pub unsafe fn store_cols(rows: &EdgeRows, a: *mut u8, b: *mut u8, s: usize) {
        unsafe {
            let c = [0, 1, 2, 3, 4, 5, 6, 7]
                .map(|i| _mm_loadu_si128(rows[i].as_ptr() as *const __m128i));
            let ra = t8x8(c);
            let rb = t8x8(c.map(|x| _mm_unpackhi_epi64(x, x)));
            for k in 0..4 {
                _mm_storel_epi64(a.add(2 * k * s) as *mut __m128i, ra[k]);
                _mm_storel_epi64(
                    a.add((2 * k + 1) * s) as *mut __m128i,
                    _mm_unpackhi_epi64(ra[k], ra[k]),
                );
                _mm_storel_epi64(b.add(2 * k * s) as *mut __m128i, rb[k]);
                _mm_storel_epi64(
                    b.add((2 * k + 1) * s) as *mut __m128i,
                    _mm_unpackhi_epi64(rb[k], rb[k]),
                );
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
        let e = LaneParams {
            alpha: ALPHA[40],
            beta: BETA[40],
            tc0: 0,
        };
        let mut s = [100u8, 100, 100, 100, 150, 150, 150, 150];
        filter_luma_line(&mut s, true, &e);
        assert!(s[3] > 100 && s[4] < 150);
        let mut flat = [90u8; 8];
        filter_luma_line(&mut flat, true, &e);
        assert_eq!(flat, [90u8; 8]);
    }

    fn noise(seed: u32, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (s >> 16) as u8
            })
            .collect()
    }

    #[test]
    fn simd_edge_filter_matches_scalar() {
        // Rows near an edge: a step of random height plus small noise, so
        // every branch (filtered or not, ap/aq, strong or weak) is hit.
        for seed in 0..4000u32 {
            let r = noise(seed, 200);
            let step = r[0] as i32 % 64 - 32;
            let base = 40 + r[1] as i32 % 170;
            let spread = 1 + r[2] as i32 % 24;
            let mut rows = [[0u8; 16]; 8];
            for (i, row) in rows.iter_mut().enumerate() {
                for (lane, v) in row.iter_mut().enumerate() {
                    let n = r[8 + i * 16 + lane] as i32 % spread - spread / 2;
                    let side = if i < 4 { 0 } else { step };
                    *v = (base + side + n).clamp(0, 255) as u8;
                }
            }
            let index_a = 16 + (r[3] as usize % 36);
            let index_b = 16 + (r[4] as usize % 36);
            let strong = r[5] % 3 == 0;
            let chroma = r[6] % 2 == 0;
            let mut l = Lanes::default();
            for lane in 0..16 {
                let bs = if strong {
                    4
                } else {
                    (r[150 + lane / 4] % 4) as usize
                };
                l.alpha[lane] = ALPHA[index_a] as u8;
                l.alpha4[lane] = ((ALPHA[index_a] >> 2) + 2) as u8;
                l.beta[lane] = BETA[index_b] as u8;
                if bs > 0 {
                    l.on[lane] = 0xFF;
                    if bs < 4 {
                        l.tc0[lane] = TC0[bs - 1][index_a] as u8;
                    }
                }
            }
            let mut a = rows;
            let mut b = rows;
            filter_rows(&mut a, strong, chroma, &l);
            filter_rows_scalar(&mut b, strong, chroma, &l);
            assert_eq!(a, b, "seed {seed} strong {strong} chroma {chroma}");
        }
    }

    #[test]
    fn column_transpose_round_trips() {
        let mut a = noise(1, 8 * 24);
        let mut b = noise(2, 8 * 24);
        let rows = load_cols(&a, 3, &b, 5, 24);
        for c in 0..8 {
            for r in 0..8 {
                assert_eq!(rows[c][r], a[3 + r * 24 + c]);
                assert_eq!(rows[c][r + 8], b[5 + r * 24 + c]);
            }
        }
        let (a0, b0) = (a.clone(), b.clone());
        a.iter_mut().for_each(|v| *v = 0);
        b.iter_mut().for_each(|v| *v = 0);
        store_cols(&rows, &mut a, 3, &mut b, 5, 24);
        for r in 0..8 {
            assert_eq!(
                a[3 + r * 24..3 + r * 24 + 8],
                a0[3 + r * 24..3 + r * 24 + 8]
            );
            assert_eq!(
                b[5 + r * 24..5 + r * 24 + 8],
                b0[5 + r * 24..5 + r * 24 + 8]
            );
        }
    }
}
