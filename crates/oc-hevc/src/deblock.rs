//! Deblocking filter (H.265 8.7.2).
//!
//! Boundary strengths are derived from the per 4x4 metadata recorded while the
//! coding tree was rebuilt: whether the edge is a transform block boundary,
//! whether either side is intra predicted and whether either side carries
//! non zero coefficients. The filter itself follows 8.7.2.5.

use crate::picture::{split_rows, Picture, PRED_INTRA, PRED_PCM};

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
    /// Whether the loop filter may cross a tile boundary.  `None` means the
    /// picture has no tiles.
    pub filter_across_tiles: Option<bool>,
    /// Coded width and height in coding tree blocks, used with the tile
    /// boundaries to decide which edges lie between tiles.
    pub width_ctb: usize,
    pub height_ctb: usize,
    /// Tile column and row boundaries in coding tree blocks, excluding zero.
    pub tile_columns: Vec<usize>,
    pub tile_rows: Vec<usize>,
    /// Chroma subsampling factors, which set the chroma edge grid.
    pub sub_w: usize,
    pub sub_h: usize,
    /// 4:2:0 uses the chroma QP table; every other format keeps qPiC.
    pub chroma_420: bool,
    /// PCM coding units are exempt from loop filtering (SPS
    /// pcm_loop_filter_disabled_flag).
    pub pcm_loop_filter_disabled: bool,
}

impl Params {
    /// Whether the edge leaving cell `(x4, y4)` separates two tiles, when the
    /// picture filters may not cross tile boundaries.
    fn split_by_tile(&self, x4: usize, y4: usize, vertical: bool) -> bool {
        match self.filter_across_tiles {
            // Tiles are disabled, or filtering across them is allowed.
            None | Some(true) => false,
            Some(false) => {
                if vertical {
                    let x = x4; // Edge position in CTB units.
                    self.tile_columns.iter().any(|&c| c == x)
                } else {
                    let y = y4;
                    self.tile_rows.iter().any(|&r| r == y)
                }
            }
        }
    }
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
fn edge_marked(pic: &Picture, p: &Params, curr: usize, other: usize, vertical: bool) -> bool {
    let info = &pic.info;
    // H.265 8.7.2 applies the loop filter across every edge of the picture
    // unless the slice or the tile layout forbids it. Both exclusions drop
    // the edge before any boundary strength is derived.
    if p.split_by_tile((curr % info.width4) * 4, (curr / info.width4) * 4, vertical) {
        return false;
    }
    if info.tu_id[curr] != info.tu_id[other] {
        return true;
    }
    prediction_edge(info, curr, vertical)
}

/// Boundary strength of the edge between two neighbouring 4x4 cells
/// (H.265 8.7.2.3). `curr` is the block on the q side, `other` the p side.
fn edge_bs(
    pic: &Picture,
    info: &crate::picture::PicInfo,
    p: &Params,
    curr: usize,
    other: usize,
    vertical: bool,
) -> u8 {
    // H.265 8.7.2: when either slice disables filtering across its boundary,
    // every edge between the two slices is left untouched.  Comparing the
    // per cell slice id covers the whole boundary, not just its CTB corner.
    if !p.filter_across_slices && info.slice_id[curr] != info.slice_id[other] {
        return 0;
    }
    if !edge_marked(pic, p, curr, other, vertical) {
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
fn boundary_strengths(
    pic: &Picture,
    info: &crate::picture::PicInfo,
    p: &Params,
) -> (Vec<u8>, Vec<u8>) {
    let (w4, h4) = (info.width4, info.height4);
    let mut vertical = vec![0u8; w4 * h4];
    let mut horizontal = vec![0u8; w4 * h4];
    for y4 in 0..h4 {
        for x4 in 0..w4 {
            let i = y4 * w4 + x4;
            if x4 > 0 && x4 % 2 == 0 {
                vertical[i] = edge_bs(pic, info, p, i, i - 1, true);
            }
            if y4 > 0 && y4 % 2 == 0 {
                horizontal[i] = edge_bs(pic, info, p, i, i - w4, false);
            }
        }
    }
    (vertical, horizontal)
}
/// Reads one line of the eight samples around an edge. `k` selects the line,
/// `i` the sample: p3..p0 are at distances 4..1 on the p side.
///
/// The kernels work on a plain sample slice rather than a `Plane`: a worker
/// owns a band of rows, so its slice starts at that band's first row and the
/// caller passes row coordinates relative to it.  `Plane::set` also carries a
/// trace hook that recomputes `y * width + x` for every one of the eight
/// samples of every line segment, which is far too expensive here.
#[allow(clippy::too_many_arguments)]
fn gather(d: &[u16], w: usize, x: usize, y: usize, vertical: bool, k: usize) -> ([i32; 4], [i32; 4]) {
    let mut p = [0i32; 4];
    let mut q = [0i32; 4];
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
    d: &mut [u16],
    w: usize,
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
/// 8.7.2.5.7). `d` is the luma plane restricted to this worker's row band;
/// `w` is the full plane width and `y` is relative to the band.
#[allow(clippy::too_many_arguments)]
fn filter_luma_edge(
    d: &mut [u16],
    w: usize,
    max: i32,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    filter_p: bool,
    filter_q: bool,
) {
    let mut lines = [([0i32; 4], [0i32; 4]); 4];
    for k in 0..4 {
        lines[k] = gather(d, w, x, y, vertical, k);
    }
    let diff = |(p, q): ([i32; 4], [i32; 4])| -> (i32, i32, i32, i32) {
        let dp = (p[2] - 2 * p[1] + p[0]).abs();
        let dq = (q[2] - 2 * q[1] + q[0]).abs();
        (dp, dq, dp + dq, 0)
    };
    let (dp0, dq0, dpq0, _) = diff(lines[0]);
    let (dp3, dq3, dpq3, _) = diff(lines[3]);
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
        scatter(d, w, x, y, vertical, k, pn, qn, mod_p, mod_q, max);
    }
}

/// Chroma filtering of one 4 line edge segment (H.265 8.7.2.5.5). `d` is a
/// chroma plane restricted to this worker's row band and `cx`, `cy` are
/// relative to that band, in chroma samples.
#[allow(clippy::too_many_arguments)]
fn filter_chroma_edge(
    d: &mut [u16],
    w: usize,
    max: i32,
    cx: usize,
    cy: usize,
    vertical: bool,
    tc: i32,
    filter_p: bool,
    filter_q: bool,
) {
    let mut lines = [(0i32, 0i32, 0i32, 0i32); 4];
    for k in 0..4 {
        lines[k] = if vertical {
            let row = (cy + k) * w;
            (
                d[row + cx - 1] as i32,
                d[row + cx - 2] as i32,
                d[row + cx] as i32,
                d[row + cx + 1] as i32,
            )
        } else {
            let col = cx + k;
            (
                d[(cy - 1) * w + col] as i32,
                d[(cy - 2) * w + col] as i32,
                d[cy * w + col] as i32,
                d[(cy + 1) * w + col] as i32,
            )
        };
    }
    for k in 0..4 {
        let (p0, p1, q0, q1) = lines[k];
        let delta = clip((((q0 - p0) * 4) + p1 - q1 + 4) >> 3, -tc, tc);
        if filter_p {
            let idx = if vertical { (cy + k) * w + cx - 1 } else { (cy - 1) * w + cx + k };
            d[idx] = (p0 + delta).clamp(0, max) as u16;
        }
        if filter_q {
            let idx = if vertical { (cy + k) * w + cx } else { cy * w + cx + k };
            d[idx] = (q0 - delta).clamp(0, max) as u16;
        }
    }
}

/// One edge of the picture that needs filtering.
struct Edge {
    c: usize,
    x: usize,
    y: usize,
    beta: i32,
    tc: i32,
    filter_p: bool,
    filter_q: bool,
}

/// A contiguous group of 8 luma row bands owned by one worker.
///
/// Two edge segments of the same pass whose edges lie on different 8 sample
/// grid points touch disjoint sample rectangles, so a group needs only its
/// own rows of each plane and no synchronization with the other workers. The
/// vertical pass must finish before the horizontal pass starts, because the
/// latter reads the vertically filtered samples; `thread::scope` supplies
/// that barrier.
struct Band {
    first: usize,
    end: usize,
    /// Luma rows owned in the vertical pass.
    luma_v: (usize, usize),
    /// Chroma rows owned in the vertical pass.
    chroma_v: (usize, usize),
    /// Luma rows owned in the horizontal pass.
    luma_h: (usize, usize),
    /// Chroma rows owned in the horizontal pass.
    chroma_h: (usize, usize),
}

fn apply_edge(
    e: Edge,
    vertical: bool,
    ly: &mut [u16],
    yw: usize,
    y0: usize,
    cu: &mut [u16],
    cv: &mut [u16],
    cw: usize,
    c0: usize,
    max: i32,
    sub_w: usize,
    sub_h: usize,
) {
    if e.c == 0 {
        filter_luma_edge(
            ly,
            yw,
            max,
            e.x,
            e.y - y0,
            vertical,
            e.beta,
            e.tc,
            e.filter_p,
            e.filter_q,
        );
    } else if e.tc > 0 {
        let d = if e.c == 1 { &mut *cu } else { &mut *cv };
        filter_chroma_edge(
            d,
            cw,
            max,
            e.x / sub_w,
            (e.y / sub_h) - c0,
            vertical,
            e.tc,
            e.filter_p,
            e.filter_q,
        );
    }
}

/// Partitions the picture into worker groups of 8 luma row bands. A
/// horizontal edge at luma row `y` reads and writes rows `y-4 .. y+3`, so
/// band `k` owns rows `8k-4 .. 8k+3` and band `k+1` starts at `8k+4`.
fn make_bands(height: usize, workers: usize, sub_h: usize) -> Vec<Band> {
    let n = height.div_ceil(8);
    let per = n.div_ceil(workers).max(1);
    let groups = n.div_ceil(per).max(1);
    let ch = height.div_ceil(sub_h);
    (0..groups)
        .map(|g| {
            let first = g * per;
            let end = (first + per).min(n);
            Band {
                first,
                end,
                luma_v: (first * 8, (end * 8).min(height)),
                chroma_v: (first * 8 / sub_h, (end * 8 / sub_h).min(ch)),
                luma_h: (
                    (first * 8).saturating_sub(4),
                    (end * 8).saturating_sub(4).min(height),
                ),
                chroma_h: (
                    (first * 8).saturating_sub(4) / sub_h,
                    ((end * 8).saturating_sub(4) / sub_h).min(ch),
                ),
            }
        })
        .collect()
}

/// Filter parameters of one luma edge.
fn luma_edge(
    info: &crate::picture::PicInfo,
    p: &Params,
    bs: u8,
    x: usize,
    y: usize,
    vertical: bool,
    scale: i32,
) -> Edge {
    let w4 = info.width4;
    let qp_at = |x: usize, y: usize| info.qp[(y / 4) * w4 + x / 4] as i32;
    let byp = |x: usize, y: usize| info.bypass[(y / 4) * w4 + x / 4] != 0;
    let pcm = |x: usize, y: usize| info.pcm[(y / 4) * w4 + x / 4] != 0;
    let (px, py) = if vertical { (x - 1, y) } else { (x, y - 1) };
    let qp = (qp_at(px, py) + qp_at(x, y) + 1) >> 1;
    let bs = bs as i32;
    Edge {
        c: 0,
        x,
        y,
        beta: BETA_TABLE[clip(qp + p.beta_offset, 0, 51) as usize] * scale,
        tc: TC_TABLE[clip(qp + 2 * (bs - 1) + p.tc_offset, 0, 53) as usize] * scale,
        filter_p: !byp(px, py) && !(p.pcm_loop_filter_disabled && pcm(px, py)),
        filter_q: !byp(x, y) && !(p.pcm_loop_filter_disabled && pcm(x, y)),
    }
}

/// Filter parameters of one chroma edge. Chroma edges are filtered only at
/// boundary strength 2, with a tc derived from the mapped chroma QP.
fn chroma_edge(
    info: &crate::picture::PicInfo,
    p: &Params,
    c: usize,
    x: usize,
    y: usize,
    vertical: bool,
    scale: i32,
) -> Edge {
    let w4 = info.width4;
    let qp_at = |x: usize, y: usize| info.qp[(y / 4) * w4 + x / 4] as i32;
    let byp = |x: usize, y: usize| info.bypass[(y / 4) * w4 + x / 4] != 0;
    let pcm = |x: usize, y: usize| info.pcm[(y / 4) * w4 + x / 4] != 0;
    let (px, py) = if vertical { (x - 1, y) } else { (x, y - 1) };
    let qp = (qp_at(px, py) + qp_at(x, y) + 1) >> 1;
    let off = if c == 1 { p.cb_qp_offset } else { p.cr_qp_offset };
    // H.265 8.7.2.4.3: only 4:2:0 maps qPiC through the chroma QP table.
    let qpc = if p.chroma_420 {
        clip(chroma_qp_420(clip(qp + off, 0, 57)), 0, 57)
    } else {
        clip(qp + off, 0, 51)
    };
    Edge {
        c,
        x,
        y,
        beta: 0,
        tc: TC_TABLE[clip(qpc + 2 + p.tc_offset, 0, 53) as usize] * scale,
        filter_p: !byp(px, py) && !(p.pcm_loop_filter_disabled && pcm(px, py)),
        filter_q: !byp(x, y) && !(p.pcm_loop_filter_disabled && pcm(x, y)),
    }
}

/// Derives and filters every edge owned by one band in one pass.
///
/// Workers derive their own edge parameters from the boundary strength maps
/// instead of receiving a global edge list: a list of nearly a million edges
/// cost more to build, bucket and walk than to recompute in parallel.
#[allow(clippy::too_many_arguments)]
fn filter_band(
    info: &crate::picture::PicInfo,
    p: &Params,
    bs_v: &[u8],
    bs_h: &[u8],
    band: &Band,
    vertical: bool,
    ly: &mut [u16],
    yw: usize,
    y0: usize,
    cu: &mut [u16],
    cv: &mut [u16],
    cw: usize,
    c0: usize,
    max: i32,
    scale: i32,
    only_comp: Option<usize>,
) {
    let w4 = info.width4;
    let h4 = info.height4;
    let (sub_w, sub_h) = (p.sub_w, p.sub_h);
    let chroma_x_step = 2 * sub_w;
    let chroma_y_step = 2 * sub_h;
    let tr = trace();
    for y4 in (band.first * 2)..(band.end * 2).min(h4) {
        let y = y4 * 4;
        for x4 in 0..w4 {
            let x = x4 * 4;
            let i = y4 * w4 + x4;
            let bs = if vertical { bs_v[i] } else { bs_h[i] };
            let luma_eligible = if vertical {
                x4 > 0 && x4 % 2 == 0
            } else {
                y4 > 0 && y4 % 2 == 0
            };
            if luma_eligible && bs > 0 && only_comp.map_or(true, |o| o == 0) {
                let e = luma_edge(info, p, bs, x, y, vertical, scale);
                if tr {
                    eprintln!(
                        "EDGE {} {} {} bS {} beta {} tc {}",
                        if vertical { 'V' } else { 'H' }, x, y, bs, e.beta, e.tc
                    );
                }
                apply_edge(e, vertical, ly, yw, y0, cu, cv, cw, c0, max, sub_w, sub_h);
            }
            // Chroma edges sit on an 8 sample grid of the component itself, so
            // their luma spacing is 8 * sub_w horizontally and 8 * sub_h
            // vertically; each filtered segment covers 4x4 chroma samples.
            let chroma_eligible = if vertical {
                y4 % sub_h == 0 && x4 > 0 && x4 % chroma_x_step == 0
            } else {
                y4 > 0 && y4 % chroma_y_step == 0 && x4 % sub_w == 0
            };
            if chroma_eligible && bs == 2 {
                for c in 1..3 {
                    if !only_comp.map_or(true, |o| o == c) {
                        continue;
                    }
                    let e = chroma_edge(info, p, c, x, y, vertical, scale);
                    if tr {
                        eprintln!(
                            "CHROMA c{} {} {} tc {}",
                            c,
                            if vertical { 'V' } else { 'H' },
                            x,
                            e.tc
                        );
                    }
                    apply_edge(e, vertical, ly, yw, y0, cu, cv, cw, c0, max, sub_w, sub_h);
                }
            }
        }
    }
}

/// Runs one pass over all band groups. Each worker gets disjoint row slices
/// of the three planes; `thread::scope` joins every worker before returning,
/// which is the barrier between the vertical and horizontal passes.
fn apply_band_pass(
    pic: &mut Picture,
    p: &Params,
    bs_v: &[u8],
    bs_h: &[u8],
    bands: &[Band],
    vertical: bool,
    max: i32,
    scale: i32,
) {
    let yw = pic.y.width;
    let cw = pic.u.width;
    let luma_ranges: Vec<_> = bands
        .iter()
        .map(|b| if vertical { b.luma_v } else { b.luma_h })
        .collect();
    let chroma_ranges: Vec<_> = bands
        .iter()
        .map(|b| if vertical { b.chroma_v } else { b.chroma_h })
        .collect();
    let y_chunks = split_rows(&mut pic.y.data, yw, &luma_ranges);
    let u_chunks = split_rows(&mut pic.u.data, cw, &chroma_ranges);
    let v_chunks = split_rows(&mut pic.v.data, cw, &chroma_ranges);
    let info = &pic.info;
    std::thread::scope(|scope| {
        for (((band, ly), cu), cv) in bands.iter().zip(y_chunks).zip(u_chunks).zip(v_chunks) {
            scope.spawn(move || {
                let (y0, c0) = if vertical {
                    (band.luma_v.0, band.chroma_v.0)
                } else {
                    (band.luma_h.0, band.chroma_h.0)
                };
                filter_band(
                    info, p, bs_v, bs_h, band, vertical, ly, yw, y0, cu, cv, cw, c0, max, scale,
                    None,
                );
            });
        }
    });
}

/// Applies the deblocking filter to a decoded picture (H.265 8.7.2).
pub fn filter(pic: &mut Picture, p: &Params) {
    if trace() {
        eprintln!("PIC {}", pic.poc);
    }
    let (bs_v, bs_h) = boundary_strengths(pic, &pic.info, p);
    let scale = 1i32 << (pic.bit_depth.saturating_sub(8));
    let max = (1i32 << pic.bit_depth) - 1;
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    // Thread creation costs more than the filter on a small picture.
    if workers <= 1 || pic.width * pic.height < 1_000_000 {
        let band = Band {
            first: 0,
            end: pic.info.height4.div_ceil(2),
            luma_v: (0, pic.height),
            chroma_v: (0, pic.u.height),
            luma_h: (0, pic.height),
            chroma_h: (0, pic.u.height),
        };
        let info = &pic.info;
        let (yw, cw) = (pic.y.width, pic.u.width);
        let (ly, cu, cv) = (&mut pic.y.data, &mut pic.u.data, &mut pic.v.data);
        filter_band(info, p, &bs_v, &bs_h, &band, true, ly, yw, 0, cu, cv, cw, 0, max, scale, None);
        filter_band(info, p, &bs_v, &bs_h, &band, false, ly, yw, 0, cu, cv, cw, 0, max, scale, None);
        return;
    }
    let bands = make_bands(pic.height, workers, p.sub_h);
    apply_band_pass(pic, p, &bs_v, &bs_h, &bands, true, max, scale);
    apply_band_pass(pic, p, &bs_v, &bs_h, &bands, false, max, scale);
}

/// Deblocks one colour plane of a separate-plane picture against that
/// plane's own PicInfo (its TU partitioning, modes and QP).  Single
/// threaded: separate-plane pictures are rare and correctness of the
/// per-plane boundary strengths matters more than the threading here.
pub fn filter_plane(pic: &mut Picture, p: &Params, c: usize, info: &crate::picture::PicInfo) {
    let (bs_v, bs_h) = boundary_strengths(pic, info, p);
    let scale = 1i32 << (pic.bit_depth.saturating_sub(8));
    let max = (1i32 << pic.bit_depth) - 1;
    let band = Band {
        first: 0,
        end: info.height4.div_ceil(2),
        luma_v: (0, pic.height),
        chroma_v: (0, pic.u.height),
        luma_h: (0, pic.height),
        chroma_h: (0, pic.u.height),
    };
    let (yw, cw) = (pic.y.width, pic.u.width);
    let (ly, cu, cv) = (&mut pic.y.data, &mut pic.u.data, &mut pic.v.data);
    filter_band(
        info, p, &bs_v, &bs_h, &band, true, ly, yw, 0, cu, cv, cw, 0, max, scale,
        Some(c),
    );
    filter_band(
        info, p, &bs_v, &bs_h, &band, false, ly, yw, 0, cu, cv, cw, 0, max, scale,
        Some(c),
    );
}
