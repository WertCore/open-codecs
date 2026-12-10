//! Deblocking filter process (H.264 8.4.5): boundary strength
//! derivation, luma filtering with the strong (bS=2) extra taps, and
//! chroma filtering. QP threshold tables (alpha/beta/tc) are the
//! spec tables indexed by the edge-averaged QP.

use crate::decoder::CurrentPicture;
use crate::mbinfo::MbInfo;

const ALPHA: [i32; 52] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 20, 22, 25, 29, 33, 38, 44, 51, 59, 68, 78, 91, 105,
    121, 140, 162, 187, 216, 250, 288, 332, 384, 443, 512, 591, 683, 789, 911, 1052, 1215, 1403,
    1620, 1871, 2160, 2495, 2880, 3327, 3843, 4438, 5124,
];
const BETA: [i32; 52] = [
    2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 14, 16, 18, 21,
    24, 28, 32, 37, 43, 50, 58, 67, 77, 89, 103, 119, 137, 158, 183, 211, 244, 282, 325, 376, 434,
    501, 578,
];
/// tc for bS=1 by QP.
const TC1: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4,
    4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 11,
];
/// tc for bS=2 by QP.
const TC2: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6,
    6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 11, 11, 12, 12, 13, 14,
];
/// Chroma QP mapping (QPC index -> QP for table lookup).
const QP_CHROMA: [i32; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 38, 38, 39, 39, 40, 40,
    41, 42,
];

fn clip255(v: i32) -> u16 {
    v.clamp(0, 255) as u16
}

fn tc_for(qp: i32, bs: i32) -> i32 {
    let qp = qp.clamp(0, 51) as usize;
    match bs {
        1 => TC1[qp],
        2 => TC2[qp],
        _ => 0,
    }
}

/// Cell info for deblocking at luma sample (x,y) (4x4 cell granularity).
#[derive(Clone)]
struct Cell {
    intra: bool,
    coeff: bool,
    chroma_coeff: bool,
    qp: i32,
    mv0: [i32; 2],
    mv1: [i32; 2],
    ref0: i8,
    ref1: i8,
    used0: bool,
    used1: bool,
}

fn cell_at(cur: &CurrentPicture, x: usize, y: usize) -> Cell {
    let mb_x = x / 16;
    let mb_y = y / 16;
    let idx = mb_y * cur.width_mbs + mb_x;
    let info: &MbInfo = &cur.mb_infos[idx];
    let cell = ((y % 16) / 4) * 4 + (x % 16) / 4;
    Cell {
        intra: info.intra,
        coeff: info.coeff_luma[cell],
        chroma_coeff: info.coeff_chroma[cell],
        qp: info.qp,
        mv0: info.motion[cell].mv0,
        mv1: info.motion[cell].mv1,
        ref0: info.motion[cell].ref0,
        ref1: info.motion[cell].ref1,
        used0: info.motion[cell].used0,
        used1: info.motion[cell].used1,
    }
}

fn motion_diff(p: &Cell, q: &Cell) -> bool {
    // Spec boundary-strength motion test: a difference of at least one
    // luma sample (4 quarter-pels) in either component, or a different
    // reference index, for a list used by both blocks.
    if p.used0 && q.used0
        && (p.ref0 != q.ref0 || (p.mv0[0] - q.mv0[0]).abs() >= 4 || (p.mv0[1] - q.mv0[1]).abs() >= 4)
    {
        return true;
    }
    if p.used1 && q.used1
        && (p.ref1 != q.ref1 || (p.mv1[0] - q.mv1[0]).abs() >= 4 || (p.mv1[1] - q.mv1[1]).abs() >= 4)
    {
        return true;
    }
    false
}

fn boundary_strength(p: &Cell, q: &Cell) -> i32 {
    if p.intra || q.intra {
        2
    } else if p.coeff || q.coeff {
        2
    } else if motion_diff(p, q) {
        1
    } else {
        0
    }
}

fn chroma_boundary_strength(p: &Cell, q: &Cell) -> i32 {
    if p.intra || q.intra {
        2
    } else if p.chroma_coeff || q.chroma_coeff {
        2
    } else if motion_diff(p, q) {
        1
    } else {
        0
    }
}

/// Filter one luma edge segment. p[0..3] are samples ending at the edge
/// (p[3] adjacent? No: samples are [p3,p2,p1,p0] with p0 adjacent to
/// edge) -- here caller passes arrays indexed [3,2,1,0] reversed:
/// we use explicit indices: pp[i] for i in0..3 where pp[3]=p0 (adjacent),
/// pp[2]=p1, pp[1]=p2, pp[0]=p3; qq[0]=q0 adjacent, qq[1]=q1, qq[2]=q2.
fn filter_luma_segment(
    pp: &mut [i32; 4],
    qq: &mut [i32; 4],
    qp_edge: i32,
    bs: i32,
    alpha_off: i32,
    beta_off: i32,
) {
    if bs == 0 {
        return;
    }
    let qp_idx = qp_edge.clamp(0, 51) as usize;
    let alpha = ALPHA[qp_idx] + (alpha_off << 1);
    let beta = BETA[qp_idx] + (beta_off << 1);
    let tc = tc_for(qp_edge, bs);
    let (p0, p1, p2) = (pp[3], pp[2], pp[1]);
    let (q0, q1, q2) = (qq[0], qq[1], qq[2]);
    // Joint activity condition (8.4.5.4): all three thresholds must
    // hold before either edge sample is modified. A single delta0 is
    // applied +delta0 to p0 and -delta0 to q0 (not two independent
    // deltas). Strong (bS=2) taps are direct 4-tap averages of the
    // original samples, assigned without tc clamping:
    //   p1' = (p2 + p1 + p0 + q0 + 2) >> 2
    //   q1' = (q2 + q1 + q0 + p0 + 2) >> 2
    // Both forms preserve constant pictures exactly.
    if (p0 - q0).abs() < alpha && (p1 - p0).abs() < beta && (q1 - q0).abs() < beta {
        let delta0 = (((q0 - p0) * 4 + (p1 - q1) + 4) >> 4).clamp(-tc, tc);
        pp[3] = p0 + delta0;
        qq[0] = q0 - delta0;
        if bs == 2 {
            pp[2] = (p2 + p1 + p0 + q0 + 2) >> 2;
            qq[1] = (q2 + q1 + q0 + p0 + 2) >> 2;
        }
    }
}

pub fn deblock_picture(cur: &mut CurrentPicture) {
    let sh = &cur.first_slice;
    if sh.disable_deblocking_filter_idc == 1 {
        return;
    }
    // idc==2 disables filtering only at macroblock boundaries.
    let disable_mb_edges = sh.disable_deblocking_filter_idc == 2;
    let width = cur.picture.width;
    let height = cur.picture.height;
    let alpha_off = sh.slice_alpha_c0_offset_div2;
    let beta_off = sh.slice_beta_offset_div2;
    let chroma_qp_off = cur.pps.chroma_qp_index_offset;

    // Vertical edges.
    let mut ex = 4usize;
    while ex < width {
        if disable_mb_edges && ex % 16 == 0 {
            ex += 4;
            continue;
        }
        let mut y0 = 0usize;
        while y0 < height {
            // p cell at (ex-1, y0), q cell at (ex, y0)
            let pc = cell_at(cur, ex - 1, y0);
            let qc = cell_at(cur, ex, y0);
            let bs = boundary_strength(&pc, &qc);
            if bs > 0 {
                let qp_edge = (pc.qp + qc.qp + 1) >> 1;
                // Gather per-row (4 rows in segment): filter each row's
                // 1-D edge independently.
                for row in 0..4usize {
                    let yy = y0 + row;
                    if yy >= height {
                        break;
                    }
                    let mut p4 = [0i32; 4];
                    let mut q4 = [0i32; 4];
                    for i in 0..4 {
                        // p4[3]=p0 at ex-1, p4[2]=p1 at ex-2, p4[1]=p2 at ex-3
                        p4[3 - i] = if ex - 1 - i < width {
                            cur.picture.y.get(ex - 1 - i, yy) as i32
                        } else {
                            0
                        };
                        q4[i] = if ex + i < width {
                            cur.picture.y.get(ex + i, yy) as i32
                        } else {
                            0
                        };
                    }
                    if ex >= 4 {
                        filter_luma_segment(&mut p4, &mut q4, qp_edge, bs, alpha_off, beta_off);
                        for i in 0..4 {
                            if ex - 1 - i < width {
                                cur.picture.y.set(ex - 1 - i, yy, clip255(p4[3 - i]));
                            }
                            if ex + i < width {
                                cur.picture.y.set(ex + i, yy, clip255(q4[i]));
                            }
                        }
                    }
                }
            }
            y0 += 4;
        }
        ex += 4;
    }

    // Horizontal edges.
    let mut ey = 4usize;
    while ey < height {
        if disable_mb_edges && ey % 16 == 0 {
            ey += 4;
            continue;
        }
        let mut x0 = 0usize;
        while x0 < width {
            let pc = cell_at(cur, x0, ey - 1);
            let qc = cell_at(cur, x0, ey);
            let bs = boundary_strength(&pc, &qc);
            if bs > 0 {
                let qp_edge = (pc.qp + qc.qp + 1) >> 1;
                for col in 0..4usize {
                    let xx = x0 + col;
                    if xx >= width {
                        break;
                    }
                    let mut p4 = [0i32; 4];
                    let mut q4 = [0i32; 4];
                    for i in 0..4 {
                        p4[3 - i] = cur.picture.y.get(xx, ey - 1 - i) as i32;
                        q4[i] = if ey + i < height {
                            cur.picture.y.get(xx, ey + i) as i32
                        } else {
                            0
                        };
                    }
                    filter_luma_segment(&mut p4, &mut q4, qp_edge, bs, alpha_off, beta_off);
                    for i in 0..4 {
                        cur.picture.y.set(xx, ey - 1 - i, clip255(p4[3 - i]));
                        if ey + i < height {
                            cur.picture.y.set(xx, ey + i, clip255(q4[i]));
                        }
                    }
                }
            }
            x0 += 4;
        }
        ey += 4;
    }

    // Chroma edges (4:2:0: vertical edges at luma x multiples of 8,
    // horizontal at luma y multiples of 8). Only p0/q0 samples are
    // adjusted, with the chroma delta formula.
    if cur.sps.chroma_format_idc == 1 {
        let cw = cur.picture.u.width;
        let ch = cur.picture.u.height;
        let chroma_qp_of = |qp: i32| -> i32 {
            let qpc = (qp + chroma_qp_off).clamp(0, 51) as usize;
            QP_CHROMA[qpc]
        };
        // Vertical chroma edges.
        let mut cx = 8usize;
        while cx < cw * 2 {
            if disable_mb_edges && cx % 16 == 0 {
                cx += 8;
                continue;
            }
            let mut cy = 0usize;
            while cy < ch {
                // Adjacent luma cells: (cx-1, cy*2) and (cx, cy*2)
                let pc = cell_at(cur, cx - 1, cy * 2);
                let qc = cell_at(cur, cx, cy * 2);
                let bs = chroma_boundary_strength(&pc, &qc);
                if bs > 0 {
                    let qpc_edge = (chroma_qp_of(pc.qp) + chroma_qp_of(qc.qp) + 1) >> 1;
                    let qp_idx = qpc_edge.clamp(0, 51) as usize;
                    let alpha = ALPHA[qp_idx] + (alpha_off << 1);
                    let tc = tc_for(qpc_edge, bs);
                    for comp in 1..3usize {
                        let p0 = cur.picture.plane(comp).get(cx / 2 - 1, cy) as i32;
                        let q0 = cur.picture.plane(comp).get(cx / 2, cy) as i32;
                        if (p0 - q0).abs() < alpha {
                            let dp = (((q0 - p0) * 3 + 2) >> 2).clamp(-tc, tc);
                            let dq = (((p0 - q0) * 3 + 2) >> 2).clamp(-tc, tc);
                            cur.picture.plane_mut(comp).set(cx / 2 - 1, cy, clip255(p0 + dp));
                            cur.picture.plane_mut(comp).set(cx / 2, cy, clip255(q0 + dq));
                        }
                    }
                }
                cy += 1;
            }
            cx += 8;
        }
        // Horizontal chroma edges.
        let mut cy2 = 8usize;
        while cy2 < ch * 2 {
            if disable_mb_edges && cy2 % 16 == 0 {
                cy2 += 8;
                continue;
            }
            let mut cx2 = 0usize;
            while cx2 < cw {
                let pc = cell_at(cur, cx2 * 2, cy2 - 1);
                let qc = cell_at(cur, cx2 * 2, cy2);
                let bs = chroma_boundary_strength(&pc, &qc);
                if bs > 0 {
                    let qpc_edge = (chroma_qp_of(pc.qp) + chroma_qp_of(qc.qp) + 1) >> 1;
                    let qp_idx = qpc_edge.clamp(0, 51) as i32 as usize;
                    let alpha = ALPHA[qp_idx] + (alpha_off << 1);
                    let tc = tc_for(qpc_edge, bs);
                    for comp in 1..3usize {
                        let p0 = cur.picture.plane(comp).get(cx2, cy2 / 2 - 1) as i32;
                        let q0 = cur.picture.plane(comp).get(cx2, cy2 / 2) as i32;
                        if (p0 - q0).abs() < alpha {
                            let dp = (((q0 - p0) * 3 + 2) >> 2).clamp(-tc, tc);
                            let dq = (((p0 - q0) * 3 + 2) >> 2).clamp(-tc, tc);
                            cur.picture.plane_mut(comp).set(cx2, cy2 / 2 - 1, clip255(p0 + dp));
                            cur.picture.plane_mut(comp).set(cx2, cy2 / 2, clip255(q0 + dq));
                        }
                    }
                }
                cx2 += 1;
            }
            cy2 += 8;
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn seg(p: [i32; 4], q: [i32; 4], qp: i32, bs: i32) -> ([i32; 4], [i32; 4]) {
        let mut pp = p;
        let mut qq = q;
        filter_luma_segment(&mut pp, &mut qq, qp, bs, 0, 0);
        (pp, qq)
    }

    #[test]
    fn constant_image_is_unchanged() {
        // pp[3]=p0 adjacent, pp[2]=p1, pp[1]=p2, pp[0]=p3; qq[0]=q0...
        let (pp, qq) = seg([128, 128, 128, 128], [128, 128, 128, 128], 28, 2);
        assert_eq!(pp, [128, 128, 128, 128]);
        assert_eq!(qq, [128, 128, 128, 128]);
    }

    #[test]
    fn joint_beta_condition_gates_both_sides() {
        // |q1-q0| large => neither p0 nor q0 may change, even though
        // the p-side beta condition holds.
        let (pp, qq) = seg([100, 100, 101, 102], [150, 100, 100, 100], 28, 1);
        assert_eq!(pp[3], 102);
        assert_eq!(qq[0], 150);
    }

    #[test]
    fn step_edge_single_delta0_and_strong_taps() {
        // Flat p=100, q=150, qp28 (alpha 187, beta 21, tc(bS2)=5):
        // delta0 = clip(((50)*4 + 0 + 4)>>4) = clip(12) -> 5.
        // p0=105, q0=145. Strong: p1=(100+100+100+150+2)>>2=113,
        // q1=(150+150+150+100+2)>>2=138.
        let (pp, qq) = seg([100, 100, 100, 100], [150, 150, 150, 150], 28, 2);
        assert_eq!(pp[3], 105);
        assert_eq!(qq[0], 145);
        assert_eq!(pp[2], 113);
        assert_eq!(qq[1], 138);
    }

    #[test]
    fn motion_diff_needs_one_pixel_or_ref_change() {
        let base = Cell {
            intra: false,
            coeff: false,
            chroma_coeff: false,
            qp: 26,
            mv0: [0, 0],
            mv1: [0, 0],
            ref0: 0,
            ref1: -1,
            used0: true,
            used1: false,
        };
        let mut small = base.clone();
        small.mv0 = [3, 0]; // 3 quarter-pels < 1 sample: no strength
        assert!(!motion_diff(&base, &small));
        let mut big = base.clone();
        big.mv0 = [4, 0];
        assert!(motion_diff(&base, &big));
        let mut refchg = base.clone();
        refchg.ref0 = 1;
        assert!(motion_diff(&base, &refchg));
        // Single-sided list use does not count.
        let mut onesided = base.clone();
        onesided.used0 = false;
        onesided.mv0 = [100, 0];
        assert!(!motion_diff(&base, &onesided));
    }
}
