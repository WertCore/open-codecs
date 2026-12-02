//! Deblocking filter (H.265 8.7.2).
//!
//! Boundary strengths are derived from the per 4x4 metadata recorded while the
//! coding tree was rebuilt: whether the edge is a transform block boundary,
//! whether either side is intra predicted and whether either side carries
//! non zero coefficients. The filter itself follows 8.7.2.5.

use crate::picture::{Picture, PRED_INTRA, PRED_PCM};

/// H.265 table 8-23, tc prime for QP 0..53.
const TC_TABLE: [i32; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];
/// H.265 table 8-22, beta prime for QP 0..51.
const BETA_TABLE: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];

/// QP translation for 4:2:0 chroma (H.265 table 8-10).
const CHROMA_QP_420: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

pub struct Params {
    /// Twice the slice beta offset.
    pub beta_offset: i32,
    /// Twice the slice tc offset.
    pub tc_offset: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    /// Whether the loop filter may cross a slice boundary.
    pub filter_across_slices: bool,
}

fn trace() -> bool {
    crate::trace::enabled("OC_DBTRACE")
}

fn clip(a: i32, lo: i32, hi: i32) -> i32 {
    a.clamp(lo, hi)
}

fn chroma_qp_420(qp: i32) -> i32 {
    if qp < 30 {
        qp
    } else if qp > 43 {
        qp - 6
    } else {
        CHROMA_QP_420[(qp - 30) as usize]
    }
}

/// Tells whether the edge leaving a 4x4 cell on its left (`vertical`) or top
/// side is the boundary of a prediction block (H.265 8.7.2.2).
fn prediction_edge(info: &crate::picture::PicInfo, i: usize, vertical: bool) -> bool {
    use crate::decoder::{
        PART_2NXND, PART_2NXNU, PART_2NXN, PART_NLX2N, PART_NRX2N, PART_NX2N, PART_NXN,
    };
    let x = (i % info.width4) * 4;
    let y = (i / info.width4) * 4;
    let cb = 1usize << info.log2_cb[i];
    if cb < 8 {
        return false;
    }
    let part = info.part_mode[i];
    if vertical {
        let off = x & (cb - 1);
        match part {
            PART_NXN | PART_NX2N => off == cb / 2,
            PART_NLX2N => off == cb / 4,
            PART_NRX2N => off == 3 * cb / 4,
            _ => false,
        }
    } else {
        let off = y & (cb - 1);
        match part {
            // 2NxN splits a coding unit horizontally, so its prediction
            // boundary is the horizontal line through the middle.  Leaving it
            // out makes the edge look like the inside of a transform block,
            // which suppresses filtering and shifts those samples.
            PART_NXN | PART_2NXN => off == cb / 2,
            PART_2NXNU => off == cb / 4,
            PART_2NXND => off == 3 * cb / 4,
            _ => false,
        }
    }
}

/// Tells whether an 8 sample grid edge is filtered at all: an edge takes part
/// in the process only when it is a transform block or a prediction block
/// boundary (H.265 8.7.2.3).
fn edge_marked(pic: &Picture, curr: usize, other: usize, vertical: bool) -> bool {
    let info = &pic.info;
    if info.tu_id[curr] != info.tu_id[other] {
        return true;
    }
    prediction_edge(info, curr, vertical)
}

/// Boundary strength of the edge between two neighbouring 4x4 cells
/// (H.265 8.7.2.3). `curr` is the block on the q side, `other` the p side.
fn edge_bs(pic: &Picture, p: &Params, curr: usize, other: usize, vertical: bool) -> u8 {
    let info = &pic.info;
    // H.265 8.7.2: when either slice disables filtering across its boundary,
    // every edge between the two slices is left untouched.  Comparing the
    // per cell slice id covers the whole boundary, not just its CTB corner.
    if !p.filter_across_slices && info.slice_id[curr] != info.slice_id[other] {
        return 0;
    }
    if !edge_marked(pic, curr, other, vertical) {
        return 0;
    }
    let intra = |i: usize| matches!(info.pred_mode[i], PRED_INTRA | PRED_PCM);
    if intra(curr) || intra(other) {
        return 2;
    }
    if info.tu_id[curr] != info.tu_id[other]
        && (info.cbf_luma[curr] != 0 || info.cbf_luma[other] != 0)
    {
        return 1;
    }
    // Reference pictures are compared by picture order count.
    let ref_poc = |i: usize, l: usize| -> i32 {
        if info.pred_flag[i] & (1 << l) == 0 {
            return -1;
        }
        let idx = info.ref_idx[i][l].max(0) as usize;
        *pic.ref_poc[l].get(idx).unwrap_or(&-1)
    };
    let (p0, p1) = (ref_poc(other, 0), ref_poc(other, 1));
    let (q0, q1) = (ref_poc(curr, 0), ref_poc(curr, 1));
    let same_pics = (p0 == q0 && p1 == q1) || (p0 == q1 && p1 == q0);
    if !same_pics {
        return 1;
    }
    let mv = |i: usize, l: usize| -> [i32; 2] {
        if info.pred_flag[i] & (1 << l) == 0 {
            [0, 0]
        } else {
            [info.mv[i][l][0] as i32, info.mv[i][l][1] as i32]
        }
    };
    let (mp0, mp1) = (mv(other, 0), mv(other, 1));
    let (mq0, mq1) = (mv(curr, 0), mv(curr, 1));
    let far = |a: [i32; 2], b: [i32; 2]| {
        (a[0] - b[0]).abs() >= 4 || (a[1] - b[1]).abs() >= 4
    };
    let mut bs = 0;
    if p0 != p1 {
        // Two different reference pictures, or a single one.
        if p0 == q0 {
            if far(mp0, mq0) || far(mp1, mq1) {
                bs = 1;
            }
        } else if far(mp0, mq1) || far(mp1, mq0) {
            bs = 1;
        }
    } else if (far(mp0, mq0) || far(mp1, mq1)) && (far(mp0, mq1) || far(mp1, mq0)) {
        bs = 1;
    }
    bs
}
/// Computes the two boundary strength tables, one per edge direction. Cell
/// (x4, y4) owns the edge on its left in `vertical` and the edge above it in
/// `horizontal`.
fn boundary_strengths(pic: &Picture, p: &Params) -> (Vec<u8>, Vec<u8>) {
    let info = &pic.info;
    let (w4, h4) = (info.width4, info.height4);
    let mut vertical = vec![0u8; w4 * h4];
    let mut horizontal = vec![0u8; w4 * h4];
    for y4 in 0..h4 {
        for x4 in 0..w4 {
            let i = y4 * w4 + x4;
            if x4 > 0 && x4 % 2 == 0 {
                vertical[i] = edge_bs(pic, p, i, i - 1, true);
            }
            if y4 > 0 && y4 % 2 == 0 {
                horizontal[i] = edge_bs(pic, p, i, i - w4, false);
            }
        }
    }
    (vertical, horizontal)
}
/// Reads one line of the eight samples around an edge. `k` selects the line,
/// `i` the sample: p3..p0 are at distances 4..1 on the p side.
///
/// Indexes the plane data directly.  `Plane::set` carries a trace hook and
/// both accessors recompute `y * width + x`, which is far too much work for
/// the eight samples of every line segment of every edge in the picture.
#[allow(clippy::too_many_arguments)]
fn gather(
    plane: &crate::picture::Plane,
    x: usize,
    y: usize,
    vertical: bool,
    k: usize,
) -> ([i32; 4], [i32; 4]) {
    let mut p = [0i32; 4];
    let mut q = [0i32; 4];
    let w = plane.width;
    let d = &plane.data;
    if vertical {
        // One row, so the base is computed once.
        let row = (y + k) * w;
        for i in 0..4 {
            p[i] = d[row + x - 1 - i] as i32;
            q[i] = d[row + x + i] as i32;
        }
    } else {
        // A column, so every sample is on a different row.
        let col = x + k;
        for i in 0..4 {
            p[i] = d[(y - 1 - i) * w + col] as i32;
            q[i] = d[(y + i) * w + col] as i32;
        }
    }
    (p, q)
}

#[allow(clippy::too_many_arguments)]
fn scatter(
    plane: &mut crate::picture::Plane,
    x: usize,
    y: usize,
    vertical: bool,
    k: usize,
    p: [i32; 4],
    q: [i32; 4],
    mod_p: [bool; 4],
    mod_q: [bool; 4],
    max: i32,
) {
    let w = plane.width;
    let d = &mut plane.data;
    if vertical {
        let row = (y + k) * w;
        for i in 0..4 {
            if mod_p[i] {
                d[row + x - 1 - i] = p[i].clamp(0, max) as u16;
            }
            if mod_q[i] {
                d[row + x + i] = q[i].clamp(0, max) as u16;
            }
        }
    } else {
        let col = x + k;
        for i in 0..4 {
            if mod_p[i] {
                d[(y - 1 - i) * w + col] = p[i].clamp(0, max) as u16;
            }
            if mod_q[i] {
                d[(y + i) * w + col] = q[i].clamp(0, max) as u16;
            }
        }
    }
}

/// Luma filtering of one 4 line edge segment (H.265 8.7.2.5.3, 8.7.2.5.6 and
/// 8.7.2.5.7).
#[allow(clippy::too_many_arguments)]
fn filter_luma_edge(
    pic: &mut Picture,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    filter_p: bool,
    filter_q: bool,
) {
    let bd = pic.bit_depth;
    let max = (1i32 << bd) - 1;
    let plane = pic.plane(0);
    let mut lines = [([0i32; 4], [0i32; 4]); 4];
    for k in 0..4 {
        lines[k] = gather(plane, x, y, vertical, k);
    }
    let d = |(p, q): ([i32; 4], [i32; 4])| -> (i32, i32, i32, i32) {
        let dp = (p[2] - 2 * p[1] + p[0]).abs();
        let dq = (q[2] - 2 * q[1] + q[0]).abs();
        (dp, dq, dp + dq, 0)
    };
    let (dp0, dq0, dpq0, _) = d(lines[0]);
    let (dp3, dq3, dpq3, _) = d(lines[3]);
    let dd = dpq0 + dpq3;
    let dp = dp0 + dp3;
    let dq = dq0 + dq3;
    let de_p = dp < ((beta + (beta >> 1)) >> 3);
    let de_q = dq < ((beta + (beta >> 1)) >> 3);
    if trace() {
        eprintln!(
            "  DEC {} {} {} d {} beta {} tc {} dp {} dq {}",
            if vertical { 'V' } else { 'H' },
            x,
            y,
            dd,
            beta,
            tc,
            dp,
            dq
        );
    }
    if dd >= beta {
        return;
    }
    let beta3 = beta >> 3;
    let tc25 = (5 * tc + 1) >> 1;
    let strong = |(p, q): ([i32; 4], [i32; 4])| -> bool {
        (p[3] - p[0]).abs() + (q[0] - q[3]).abs() < beta3 && (p[0] - q[0]).abs() < tc25
    };
    let strong_filter =
        strong(lines[0]) && strong(lines[3]) && (dpq0 << 1) < (beta >> 2) && (dpq3 << 1) < (beta >> 2);
    if trace() {
        eprintln!(
            "  SAMP {} {} {} dE {} dEp {} dEq {}",
            if vertical { 'V' } else { 'H' },
            x,
            y,
            if strong_filter { 2 } else { 1 },
            de_p as i32,
            de_q as i32
        );
    }
    let plane = pic.plane_mut(0);
    for k in 0..4 {
        let (p, q) = lines[k];
        let mut pn = p;
        let mut qn = q;
        let mut mod_p = [false; 4];
        let mut mod_q = [false; 4];
        if strong_filter {
            let tc2 = tc << 1;
            pn[0] = clip((p[2] + 2 * p[1] + 2 * p[0] + 2 * q[0] + q[1] + 4) >> 3, p[0] - tc2, p[0] + tc2);
            pn[1] = clip((p[2] + p[1] + p[0] + q[0] + 2) >> 2, p[1] - tc2, p[1] + tc2);
            pn[2] = clip((2 * p[3] + 3 * p[2] + p[1] + p[0] + q[0] + 4) >> 3, p[2] - tc2, p[2] + tc2);
            qn[0] = clip((p[1] + 2 * p[0] + 2 * q[0] + 2 * q[1] + q[2] + 4) >> 3, q[0] - tc2, q[0] + tc2);
            qn[1] = clip((p[0] + q[0] + q[1] + q[2] + 2) >> 2, q[1] - tc2, q[1] + tc2);
            qn[2] = clip((p[0] + q[0] + q[1] + 3 * q[2] + 2 * q[3] + 4) >> 3, q[2] - tc2, q[2] + tc2);
            mod_p = [filter_p; 4];
            mod_q = [filter_q; 4];
            mod_p[3] = false;
            mod_q[3] = false;
        } else {
            let mut delta = (9 * (q[0] - p[0]) - 3 * (q[1] - p[1]) + 8) >> 4;
            if delta.abs() < tc * 10 {
                delta = clip(delta, -tc, tc);
                pn[0] = p[0] + delta;
                qn[0] = q[0] - delta;
                mod_p[0] = filter_p;
                mod_q[0] = filter_q;
                if de_p {
                    let dpv = clip((((p[2] + p[0] + 1) >> 1) - p[1] + delta) >> 1, -(tc >> 1), tc >> 1);
                    pn[1] = p[1] + dpv;
                    mod_p[1] = filter_p;
                }
                if de_q {
                    let dqv = clip((((q[2] + q[0] + 1) >> 1) - q[1] - delta) >> 1, -(tc >> 1), tc >> 1);
                    qn[1] = q[1] + dqv;
                    mod_q[1] = filter_q;
                }
            }
        }
        scatter(plane, x, y, vertical, k, pn, qn, mod_p, mod_q, max);
    }
}

/// Chroma filtering of one 4 line edge segment (H.265 8.7.2.5.5).
#[allow(clippy::too_many_arguments)]
fn filter_chroma_edge(
    pic: &mut Picture,
    c: usize,
    x: usize,
    y: usize,
    vertical: bool,
    tc: i32,
    filter_p: bool,
    filter_q: bool,
) {
    let shift = Picture::shift(c);
    let max = (1i32 << pic.bit_depth) - 1;
    let cx = x >> shift;
    let cy = y >> shift;
    let plane = pic.plane(c);
    let mut lines = [(0i32, 0i32, 0i32, 0i32); 4];
    for k in 0..4 {
        lines[k] = if vertical {
            (
                plane.get(cx - 1, cy + k) as i32,
                plane.get(cx - 2, cy + k) as i32,
                plane.get(cx, cy + k) as i32,
                plane.get(cx + 1, cy + k) as i32,
            )
        } else {
            (
                plane.get(cx + k, cy - 1) as i32,
                plane.get(cx + k, cy - 2) as i32,
                plane.get(cx + k, cy) as i32,
                plane.get(cx + k, cy + 1) as i32,
            )
        };
    }
    let plane = pic.plane_mut(c);
    for k in 0..4 {
        let (p0, p1, q0, q1) = lines[k];
        let delta = clip((((q0 - p0) * 4) + p1 - q1 + 4) >> 3, -tc, tc);
        if crate::trace::enabled("OC_CHEDGE") && c == 1 && ((vertical && x == 80 && (64..=72).contains(&y)) || (!vertical && x == 72 && (64..=72).contains(&y))) {
            eprintln!("CHFILT {} {} {} k{} tc {} p {} {} q {} {} delta {}", if vertical {"V"} else {"H"}, x, y, k, tc, p0, p1, q0, q1, delta);
        }
        if filter_p {
            let (px, py) = if vertical { (cx - 1, cy + k) } else { (cx + k, cy - 1) };
            plane.set(px, py, (p0 + delta).clamp(0, max) as u16);
        }
        if filter_q {
            let (qx, qy) = if vertical { (cx, cy + k) } else { (cx + k, cy) };
            plane.set(qx, qy, (q0 - delta).clamp(0, max) as u16);
        }
    }
}

/// One edge of the picture that needs filtering.
struct Edge {
    c: usize,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    filter_p: bool,
    filter_q: bool,
}

/// Applies the deblocking filter to a decoded picture (H.265 8.7.2).
pub fn filter(pic: &mut Picture, p: &Params) {
    if trace() {
        eprintln!("PIC {}", pic.poc);
    }
    let dbg_probe = crate::trace::enabled("OC_CHEDGE");
    if dbg_probe {
        eprintln!("PREPROBE {} {} {} {}", pic.plane(1).get(39, 32), pic.plane(2).get(39, 32), pic.plane(1).get(40, 32), pic.plane(2).get(40, 32));
    }
    let (bs_v, bs_h) = boundary_strengths(pic, p);
    let (w4, h4) = (pic.info.width4, pic.info.height4);
    let scale = 1i32 << (pic.bit_depth.saturating_sub(8));
    // H.265 8.7.2 filters every vertical edge of the picture before any
    // horizontal edge, so the two directions need separate passes.  The
    // vectors are reused between pictures to avoid re-growing them; a 7K
    // picture has hundreds of thousands of edges.
    let mut edges_v: Vec<Edge> = Vec::new();
    let mut edges_h: Vec<Edge> = Vec::new();
    {
        let info = &pic.info;
        let qp_at = |x: usize, y: usize| -> i32 { info.qp[(y / 4) * w4 + x / 4] as i32 };
        let byp = |x: usize, y: usize| -> bool { info.bypass[(y / 4) * w4 + x / 4] != 0 };
        for y4 in 0..h4 {
            for x4 in 0..w4 {
                let (x, y) = (x4 * 4, y4 * 4);
                let i = y4 * w4 + x4;
                if x4 > 0 && x4 % 2 == 0 && bs_v[i] > 0 {
                    let bs = bs_v[i] as i32;
                    let qp = (qp_at(x - 1, y) + qp_at(x, y) + 1) >> 1;
                    if trace() {
                        eprintln!(
                            "EDGE V {} {} bS {} qp {}:{}->{}",
                            x,
                            y,
                            bs,
                            qp_at(x - 1, y),
                            qp_at(x, y),
                            qp
                        );
                    }
                    edges_v.push(Edge {
                        c: 0,
                        x,
                        y,
                        vertical: true,
                        beta: BETA_TABLE[clip(qp + p.beta_offset, 0, 51) as usize] * scale,
                        tc: TC_TABLE[clip(qp + 2 * (bs - 1) + p.tc_offset, 0, 53) as usize] * scale,
                        filter_p: !byp(x - 1, y),
                        filter_q: !byp(x, y),
                    });
                }
                if y4 > 0 && y4 % 2 == 0 && bs_h[i] > 0 {
                    let bs = bs_h[i] as i32;
                    let qp = (qp_at(x, y - 1) + qp_at(x, y) + 1) >> 1;
                    if trace() {
                        eprintln!(
                            "EDGE H {} {} bS {} qp {}:{}->{}",
                            x,
                            y,
                            bs,
                            qp_at(x, y - 1),
                            qp_at(x, y),
                            qp
                        );
                    }
                    edges_h.push(Edge {
                        c: 0,
                        x,
                        y,
                        vertical: false,
                        beta: BETA_TABLE[clip(qp + p.beta_offset, 0, 51) as usize] * scale,
                        tc: TC_TABLE[clip(qp + 2 * (bs - 1) + p.tc_offset, 0, 53) as usize] * scale,
                        filter_p: !byp(x, y - 1),
                        filter_q: !byp(x, y),
                    });
                }
            }
        }

        // Chroma edges are filtered only where the boundary strength is 2. The
        // filtered edges lie on a grid of eight chroma samples, which for
        // 4:2:0 corresponds to sixteen luma samples, while the filter segments
        // themselves tile the edge contiguously four chroma samples at a time.
        let chroma_step = 2usize << Picture::shift(1);
        for c in 1..3 {
            let off = if c == 1 { p.cb_qp_offset } else { p.cr_qp_offset };
            for y4 in (0..h4).step_by(2) {
                for x4 in (0..w4).step_by(2) {
                    let (x, y) = (x4 * 4, y4 * 4);
                    let i = y4 * w4 + x4;
                    let tc_at = |qpy: i32| -> i32 {
                        let qp_i = clip(chroma_qp_420(clip(qpy + off, 0, 57)), 0, 57);
                        let idx = clip(qp_i + 2 + p.tc_offset, 0, 53);
                        TC_TABLE[idx as usize] * scale
                    };
                    if x4 > 0 && x4 % chroma_step == 0 && bs_v[i] == 2 {
                        let qp = (qp_at(x - 1, y) + qp_at(x, y) + 1) >> 1;
                        if trace() {
                            eprintln!(
                                "CHROMA c{} V {} {} avg {} qpc {} tc {}",
                                c, x, y, qp, chroma_qp_420(clip(qp + off, 0, 57)), tc_at(qp)
                            );
                        }
                        edges_v.push(Edge {
                            c,
                            x,
                            y,
                            vertical: true,
                            beta: 0,
                            tc: tc_at(qp),
                            filter_p: !byp(x - 1, y),
                            filter_q: !byp(x, y),
                        });
                    }
                    if y4 > 0 && y4 % chroma_step == 0 && bs_h[i] == 2 {
                        let qp = (qp_at(x, y - 1) + qp_at(x, y) + 1) >> 1;
                        if trace() {
                            eprintln!(
                                "CHROMA c{} H {} {} avg {} qpc {} tc {}",
                                c, x, y, qp, chroma_qp_420(clip(qp + off, 0, 57)), tc_at(qp)
                            );
                        }
                        edges_h.push(Edge {
                            c,
                            x,
                            y,
                            vertical: false,
                            beta: 0,
                            tc: tc_at(qp),
                            filter_p: !byp(x, y - 1),
                            filter_q: !byp(x, y),
                        });
                    }
                }
            }
        }
    }
    if dbg_probe {
        eprintln!("COLLECTED {} {}", edges_v.len(), edges_h.len());
    }
    for e in edges_v.into_iter().chain(edges_h) {
        if e.c == 0 {
            filter_luma_edge(pic, e.x, e.y, e.vertical, e.beta, e.tc, e.filter_p, e.filter_q);
        } else if e.tc > 0 {
            filter_chroma_edge(pic, e.c, e.x, e.y, e.vertical, e.tc, e.filter_p, e.filter_q);
        }
    }
    if dbg_probe {
        eprintln!("POSTPROBE {} {} {} {}", pic.plane(1).get(39, 32), pic.plane(2).get(39, 32), pic.plane(1).get(40, 32), pic.plane(2).get(40, 32));
    }
}