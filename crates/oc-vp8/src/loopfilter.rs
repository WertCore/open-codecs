//! In-loop deblocking filter (RFC 6386 section 15): simple and normal
//! filters, common adjustment procedure, and control-parameter
//! derivation (section 15.4). The per-macroblock application procedure
//! (geometry/order) lives in decode.rs.

/// Clamp to signed 8-bit range (spec `c`).
fn c(v: i32) -> i32 {
    if v < -128 {
        -128
    } else if v < 128 {
        v
    } else {
        127
    }
}

fn u2s(v: i32) -> i32 {
    v - 128
}

fn s2u(v: i32) -> i32 {
    c(v) + 128
}

/// `common_adjust` (section 15.2): adjust the two edge pixels.
/// Takes pixel values (p1, p0 | q0, q1); returns (new_p0, new_q0, a)
/// where `a` is the adjustment subtracted from q0.
fn common_adjust(use_outer: bool, p1: i32, p0: i32, q0: i32, q1: i32) -> (i32, i32, i32) {
    let (p1, p0, q0, q1) = (u2s(p1), u2s(p0), u2s(q0), u2s(q1));
    let a0 = c((if use_outer { c(p1 - q1) } else { 0 }) + 3 * (q0 - p0));
    let b = c(a0 + 3) >> 3;
    let a = c(a0 + 4) >> 3;
    let new_q0 = s2u(q0 - a);
    let new_p0 = s2u(p0 + b);
    (new_p0, new_q0, a)
}

fn filter_yes(
    interior_limit: i32,
    edge_limit: i32,
    seg: &[i32; 8],
) -> bool {
    // seg = [p3, p2, p1, p0, q0, q1, q2, q3] (pixel values; differences
    // are identical in the signed domain).
    let (p3, p2, p1, p0, q0, q1, q2, q3) = (
        seg[0], seg[1], seg[2], seg[3], seg[4], seg[5], seg[6], seg[7],
    );
    (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= edge_limit
        && (p3 - p2).abs() <= interior_limit
        && (p2 - p1).abs() <= interior_limit
        && (p1 - p0).abs() <= interior_limit
        && (q3 - q2).abs() <= interior_limit
        && (q2 - q1).abs() <= interior_limit
        && (q1 - q0).abs() <= interior_limit
}

fn hev(threshold: i32, p1: i32, p0: i32, q0: i32, q1: i32) -> bool {
    (p1 - p0).abs() > threshold || (q1 - q0).abs() > threshold
}

/// Simple filter segment (section 15.2): adjusts seg[3] (p0) and
/// seg[4] (q0) in place when the edge difference is within `limit`.
pub fn simple_segment(limit: i32, seg: &mut [i32; 8]) {
    if (seg[3] - seg[4]).abs() * 2 + (seg[2] - seg[5]).abs() / 2 <= limit {
        let (np0, nq0, _) = common_adjust(true, seg[2], seg[3], seg[4], seg[5]);
        seg[3] = np0;
        seg[4] = nq0;
    }
}

/// Normal-filter subblock segment (section 15.3 `subblock_filter`):
/// may adjust seg[2..6] (p1, p0, q0, q1).
pub fn subblock_segment(
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
    seg: &mut [i32; 8],
) {
    if filter_yes(interior_limit, edge_limit, seg) {
        let hv = hev(hev_threshold, seg[2], seg[3], seg[4], seg[5]);
        let (np0, nq0, a) = common_adjust(hv, seg[2], seg[3], seg[4], seg[5]);
        seg[3] = np0;
        seg[4] = nq0;
        if !hv {
            let a2 = (a + 1) >> 1;
            seg[5] = s2u(u2s(seg[5]) - a2);
            seg[2] = s2u(u2s(seg[2]) + a2);
        }
    }
}

/// Normal-filter inter-macroblock segment (section 15.3 `MBfilter`):
/// may adjust seg[1..7] (p2, p1, p0, q0, q1, q2).
pub fn mb_segment(
    hev_threshold: i32,
    interior_limit: i32,
    edge_limit: i32,
    seg: &mut [i32; 8],
) {
    if filter_yes(interior_limit, edge_limit, seg) {
        if !hev(hev_threshold, seg[2], seg[3], seg[4], seg[5]) {
            let (p1, p0, q0, q1) = (u2s(seg[2]), u2s(seg[3]), u2s(seg[4]), u2s(seg[5]));
            let w = c(c(p1 - q1) + 3 * (q0 - p0));
            let a = c((27 * w + 63) >> 7);
            seg[4] = s2u(q0 - a);
            seg[3] = s2u(p0 + a);
            let a = c((18 * w + 63) >> 7);
            seg[5] = s2u(q1 - a);
            seg[2] = s2u(p1 + a);
            let a = c((9 * w + 63) >> 7);
            seg[6] = s2u(u2s(seg[6]) - a);
            seg[1] = s2u(u2s(seg[1]) + a);
        } else {
            let (np0, nq0, _) = common_adjust(true, seg[2], seg[3], seg[4], seg[5]);
            seg[3] = np0;
            seg[4] = nq0;
        }
    }
}

/// Interior limit from filter level and sharpness (section 15.4).
pub fn interior_limit(level: i32, sharpness: i32) -> i32 {
    let mut il = level;
    if sharpness != 0 {
        il >>= if sharpness > 4 { 2 } else { 1 };
        if il > 9 - sharpness {
            il = 9 - sharpness;
        }
    }
    if il < 1 {
        1
    } else {
        il
    }
}

/// High-edge-variance threshold (section 15.4).
pub fn hev_threshold(level: i32, keyframe: bool) -> i32 {
    let mut t = if level >= 15 { 1 } else { 0 };
    if level >= 40 {
        t += 1;
    }
    if level >= 20 && !keyframe {
        t += 1;
    }
    t
}

/// Inter-macroblock edge limit (section 15.4).
pub fn mb_edge_limit(level: i32, interior: i32) -> i32 {
    (level + 2) * 2 + interior
}

/// Inter-subblock edge limit (section 15.4).
pub fn subblock_edge_limit(level: i32, interior: i32) -> i32 {
    level * 2 + interior
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_segment_noop_on_big_step() {
        let mut seg = [10, 10, 10, 10, 200, 200, 200, 200];
        simple_segment(4, &mut seg);
        assert_eq!(seg[3], 10);
        assert_eq!(seg[4], 200);
    }

    #[test]
    fn simple_segment_smooths_small_step() {
        let mut seg = [100, 100, 100, 100, 104, 104, 104, 104];
        simple_segment(100, &mut seg);
        assert!(seg[3] > 100 && seg[4] < 104, "{seg:?}");
    }

    #[test]
    fn interior_limit_rules() {
        assert_eq!(interior_limit(35, 4), 9 - 4);
        assert_eq!(interior_limit(35, 0), 35);
        assert_eq!(interior_limit(0, 0), 1);
        assert_eq!(hev_threshold(50, true), 2);
        assert_eq!(hev_threshold(50, false), 3);
        assert_eq!(hev_threshold(10, true), 0);
    }
}
