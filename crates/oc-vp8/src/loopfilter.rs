//! In-loop deblocking filter (RFC 6386 section 10.8). Vertical edges
//! are filtered first, then horizontal edges. The filter adjusts the
//! two pixels adjacent to an edge when the step across the edge is
//! below `limit` and both sides are locally flat (below `heventhr`).

/// Filter one pair of edge pixels. `p1, p0` are the two pixels before
/// the edge, `q0, q1` the two after it.
pub fn filter_pixel_pair(
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    level: i32,
    sharpness: i32,
) -> (i32, i32) {
    if level <= 0 {
        return (p0, q0);
    }
    let limit = level * 2 + if sharpness > 0 { 2 } else { 0 };
    let heventhr = limit + (limit >> 2);
    let diff = q0 - p0;
    let absdiff = diff.abs();
    if absdiff > limit {
        return (p0, q0);
    }
    if (p0 - p1).abs() < heventhr && (q0 - q1).abs() < heventhr {
        let shift = (sharpness >> 2) + 3;
        let rounding = 1 << (shift - 1);
        let v = if diff >= 0 {
            (diff + rounding) >> shift
        } else {
            -((-diff + rounding) >> shift)
        };
        (p0 + v, q0 - v)
    } else {
        (p0, q0)
    }
}

/// Filter all vertical edges in a plane. `level_at(x_edge, y)` returns
/// the filter level for the vertical edge between columns x_edge-1 and
/// x_edge at row y (0 = do not filter). Edges are every `edge_step`
/// columns (4 for luma and chroma sub-block edges).
pub fn filter_vertical<F: Fn(usize, usize) -> i32>(
    plane: &mut [i32],
    stride: usize,
    width: usize,
    height: usize,
    edge_step: usize,
    sharpness: i32,
    level_at: F,
) {
    let mut x = edge_step;
    while x < width {
        for y in 0..height {
            let level = level_at(x, y);
            if level <= 0 {
                continue;
            }
            let i = y * stride + x;
            let p1 = plane[i - 2];
            let p0 = plane[i - 1];
            let q0 = plane[i];
            let q1 = plane[i + 1];
            let (np, nq) = filter_pixel_pair(p1, p0, q0, q1, level, sharpness);
            plane[i - 1] = np;
            plane[i] = nq;
        }
        x += edge_step;
    }
}

/// Filter all horizontal edges in a plane.
pub fn filter_horizontal<F: Fn(usize, usize) -> i32>(
    plane: &mut [i32],
    stride: usize,
    width: usize,
    height: usize,
    edge_step: usize,
    sharpness: i32,
    level_at: F,
) {
    let mut y = edge_step;
    while y < height {
        for x in 0..width {
            let level = level_at(x, y);
            if level <= 0 {
                continue;
            }
            let i0 = (y - 1) * stride + x;
            let i1 = y * stride + x;
            let p1 = plane[i0 - stride];
            let p0 = plane[i0];
            let q0 = plane[i1];
            let q1 = plane[i1 + stride];
            let (np, nq) = filter_pixel_pair(p1, p0, q0, q1, level, sharpness);
            plane[i0] = np;
            plane[i1] = nq;
        }
        y += edge_step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_zero_is_identity() {
        assert_eq!(filter_pixel_pair(0, 10, 20, 30, 0, 0), (10, 20));
    }

    #[test]
    fn big_step_not_filtered() {
        assert_eq!(filter_pixel_pair(10, 10, 100, 100, 2, 0), (10, 100));
    }
}
