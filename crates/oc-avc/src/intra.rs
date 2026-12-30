//! Intra prediction (H.264 8.3): Intra_4x4 (8.3.1.2), Intra_8x8 with
//! reference sample filtering (8.3.2.2), Intra_16x16 (8.3.3) and 4:2:0
//! chroma (8.3.4). Callers gather the neighbouring constructed samples
//! (with their availability) and the functions write the prediction
//! into the destination block.
//!
//! Unavailable samples are only ever read by modes a conforming
//! encoder cannot select; they read as 128 so damaged streams decode
//! deterministically instead of panicking.

/// Neighbourhood of a 4x4 or 8x8 luma block. `top` holds p[x, -1] for
/// x = 0..2N (top-right already substituted per 8.3.1.2 / 8.3.2.2),
/// `left` holds p[-1, y] for y = 0..N.
#[derive(Clone, Copy)]
pub struct Edge<const T: usize, const L: usize> {
    pub top: [i32; T],
    pub left: [i32; L],
    pub top_left: i32,
    pub has_top: bool,
    pub has_left: bool,
    pub has_top_left: bool,
}

pub type Edge4 = Edge<8, 4>;
pub type Edge8 = Edge<16, 8>;

impl<const T: usize, const L: usize> Edge<T, L> {
    pub fn new() -> Self {
        Edge {
            top: [128; T],
            left: [128; L],
            top_left: 128,
            has_top: false,
            has_left: false,
            has_top_left: false,
        }
    }
}

impl<const T: usize, const L: usize> Default for Edge<T, L> {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn avg2(a: i32, b: i32) -> u8 {
    ((a + b + 1) >> 1) as u8
}

#[inline]
fn avg3(a: i32, b: i32, c: i32) -> u8 {
    ((a + 2 * b + c + 2) >> 2) as u8
}

/// Intra_4x4 prediction (8.3.1.2.1 - 8.3.1.2.9).
pub fn pred4x4(dst: &mut [u8], stride: usize, mode: u8, e: &Edge4) {
    // p[x,-1] for x = -1..7 and p[-1,y] for y = -1..3.
    let t = |x: i32| -> i32 {
        if x < 0 {
            e.top_left
        } else {
            e.top[x as usize]
        }
    };
    let l = |y: i32| -> i32 {
        if y < 0 {
            e.top_left
        } else {
            e.left[y as usize]
        }
    };
    let mut put = |x: usize, y: usize, v: u8| dst[y * stride + x] = v;
    match mode {
        0 => {
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, e.top[x] as u8);
                }
            }
        }
        1 => {
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, e.left[y] as u8);
                }
            }
        }
        2 => {
            let st: i32 = e.top[..4].iter().sum();
            let sl: i32 = e.left.iter().sum();
            let v = match (e.has_top, e.has_left) {
                (true, true) => (st + sl + 4) >> 3,
                (false, true) => (sl + 2) >> 2,
                (true, false) => (st + 2) >> 2,
                _ => 128,
            };
            for y in 0..4 {
                for x in 0..4 {
                    put(x, y, v as u8);
                }
            }
        }
        3 => {
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let v = if x == 3 && y == 3 {
                        ((t(6) + 3 * t(7) + 2) >> 2) as u8
                    } else {
                        avg3(t(x + y), t(x + y + 1), t(x + y + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        4 => {
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let v = if x > y {
                        avg3(t(x - y - 2), t(x - y - 1), t(x - y))
                    } else if x < y {
                        avg3(l(y - x - 2), l(y - x - 1), l(y - x))
                    } else {
                        avg3(t(0), e.top_left, l(0))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        5 => {
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let z = 2 * x - y;
                    let v = if z >= 0 && z % 2 == 0 {
                        avg2(t(x - (y >> 1) - 1), t(x - (y >> 1)))
                    } else if z >= 0 {
                        avg3(t(x - (y >> 1) - 2), t(x - (y >> 1) - 1), t(x - (y >> 1)))
                    } else if z == -1 {
                        avg3(l(0), e.top_left, t(0))
                    } else {
                        avg3(l(y - 1), l(y - 2), l(y - 3))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        6 => {
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let z = 2 * y - x;
                    let v = if z >= 0 && z % 2 == 0 {
                        avg2(l(y - (x >> 1) - 1), l(y - (x >> 1)))
                    } else if z >= 0 {
                        avg3(l(y - (x >> 1) - 2), l(y - (x >> 1) - 1), l(y - (x >> 1)))
                    } else if z == -1 {
                        avg3(l(0), e.top_left, t(0))
                    } else {
                        avg3(t(x - 1), t(x - 2), t(x - 3))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        7 => {
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let k = x + (y >> 1);
                    let v = if y % 2 == 0 {
                        avg2(t(k), t(k + 1))
                    } else {
                        avg3(t(k), t(k + 1), t(k + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        _ => {
            for y in 0..4i32 {
                for x in 0..4i32 {
                    let z = x + 2 * y;
                    let k = y + (x >> 1);
                    let v = if z > 5 {
                        l(3) as u8
                    } else if z == 5 {
                        ((l(2) + 3 * l(3) + 2) >> 2) as u8
                    } else if z % 2 == 0 {
                        avg2(l(k), l(k + 1))
                    } else {
                        avg3(l(k), l(k + 1), l(k + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
    }
}

/// Reference sample filtering for Intra_8x8 (8.3.2.2.1).
fn filter8(e: &Edge8) -> Edge8 {
    let mut f = *e;
    if e.has_top {
        let p = &e.top;
        f.top[0] = if e.has_top_left {
            (e.top_left + 2 * p[0] + p[1] + 2) >> 2
        } else {
            (3 * p[0] + p[1] + 2) >> 2
        };
        for x in 1..15 {
            f.top[x] = (p[x - 1] + 2 * p[x] + p[x + 1] + 2) >> 2;
        }
        f.top[15] = (p[14] + 3 * p[15] + 2) >> 2;
    }
    if e.has_top_left {
        f.top_left = match (e.has_top, e.has_left) {
            (true, true) => (e.top[0] + 2 * e.top_left + e.left[0] + 2) >> 2,
            (true, false) => (3 * e.top_left + e.top[0] + 2) >> 2,
            (false, true) => (3 * e.top_left + e.left[0] + 2) >> 2,
            (false, false) => e.top_left,
        };
    }
    if e.has_left {
        let p = &e.left;
        f.left[0] = if e.has_top_left {
            (e.top_left + 2 * p[0] + p[1] + 2) >> 2
        } else {
            (3 * p[0] + p[1] + 2) >> 2
        };
        for y in 1..7 {
            f.left[y] = (p[y - 1] + 2 * p[y] + p[y + 1] + 2) >> 2;
        }
        f.left[7] = (p[6] + 3 * p[7] + 2) >> 2;
    }
    f
}

/// Intra_8x8 prediction (8.3.2.2.2 - 8.3.2.2.10), filtering included.
pub fn pred8x8(dst: &mut [u8], stride: usize, mode: u8, raw: &Edge8) {
    let e = filter8(raw);
    let t = |x: i32| -> i32 {
        if x < 0 {
            e.top_left
        } else {
            e.top[x as usize]
        }
    };
    let l = |y: i32| -> i32 {
        if y < 0 {
            e.top_left
        } else {
            e.left[y as usize]
        }
    };
    let mut put = |x: usize, y: usize, v: u8| dst[y * stride + x] = v;
    match mode {
        0 => {
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, e.top[x] as u8);
                }
            }
        }
        1 => {
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, e.left[y] as u8);
                }
            }
        }
        2 => {
            let st: i32 = e.top[..8].iter().sum();
            let sl: i32 = e.left.iter().sum();
            let v = match (e.has_top, e.has_left) {
                (true, true) => (st + sl + 8) >> 4,
                (false, true) => (sl + 4) >> 3,
                (true, false) => (st + 4) >> 3,
                _ => 128,
            };
            for y in 0..8 {
                for x in 0..8 {
                    put(x, y, v as u8);
                }
            }
        }
        3 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let v = if x == 7 && y == 7 {
                        ((t(14) + 3 * t(15) + 2) >> 2) as u8
                    } else {
                        avg3(t(x + y), t(x + y + 1), t(x + y + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        4 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let v = if x > y {
                        avg3(t(x - y - 2), t(x - y - 1), t(x - y))
                    } else if x < y {
                        avg3(l(y - x - 2), l(y - x - 1), l(y - x))
                    } else {
                        avg3(t(0), e.top_left, l(0))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        5 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let z = 2 * x - y;
                    let v = if z >= 0 && z % 2 == 0 {
                        avg2(t(x - (y >> 1) - 1), t(x - (y >> 1)))
                    } else if z >= 0 {
                        avg3(t(x - (y >> 1) - 2), t(x - (y >> 1) - 1), t(x - (y >> 1)))
                    } else if z == -1 {
                        avg3(l(0), e.top_left, t(0))
                    } else {
                        avg3(l(y - 2 * x - 1), l(y - 2 * x - 2), l(y - 2 * x - 3))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        6 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let z = 2 * y - x;
                    let v = if z >= 0 && z % 2 == 0 {
                        avg2(l(y - (x >> 1) - 1), l(y - (x >> 1)))
                    } else if z >= 0 {
                        avg3(l(y - (x >> 1) - 2), l(y - (x >> 1) - 1), l(y - (x >> 1)))
                    } else if z == -1 {
                        avg3(l(0), e.top_left, t(0))
                    } else {
                        avg3(t(x - 2 * y - 1), t(x - 2 * y - 2), t(x - 2 * y - 3))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        7 => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let k = x + (y >> 1);
                    let v = if y % 2 == 0 {
                        avg2(t(k), t(k + 1))
                    } else {
                        avg3(t(k), t(k + 1), t(k + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        _ => {
            for y in 0..8i32 {
                for x in 0..8i32 {
                    let z = x + 2 * y;
                    let k = y + (x >> 1);
                    let v = if z > 13 {
                        l(7) as u8
                    } else if z == 13 {
                        ((l(6) + 3 * l(7) + 2) >> 2) as u8
                    } else if z % 2 == 0 {
                        avg2(l(k), l(k + 1))
                    } else {
                        avg3(l(k), l(k + 1), l(k + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
    }
}

/// Intra_16x16 prediction (8.3.3). `top`/`left` are None when any of
/// their samples is unavailable.
pub fn pred16x16(
    dst: &mut [u8],
    stride: usize,
    mode: u8,
    top: Option<&[i32; 16]>,
    left: Option<&[i32; 16]>,
    top_left: Option<i32>,
) {
    let fill = |dst: &mut [u8], f: &dyn Fn(usize, usize) -> i32| {
        for y in 0..16 {
            for x in 0..16 {
                dst[y * stride + x] = f(x, y).clamp(0, 255) as u8;
            }
        }
    };
    match mode {
        0 => {
            let t = top.copied().unwrap_or([128; 16]);
            fill(dst, &|x, _| t[x]);
        }
        1 => {
            let l = left.copied().unwrap_or([128; 16]);
            fill(dst, &|_, y| l[y]);
        }
        2 => {
            let v = match (top, left) {
                (Some(t), Some(l)) => (t.iter().sum::<i32>() + l.iter().sum::<i32>() + 16) >> 5,
                (None, Some(l)) => (l.iter().sum::<i32>() + 8) >> 4,
                (Some(t), None) => (t.iter().sum::<i32>() + 8) >> 4,
                _ => 128,
            };
            fill(dst, &|_, _| v);
        }
        _ => {
            let t = top.copied().unwrap_or([128; 16]);
            let l = left.copied().unwrap_or([128; 16]);
            let tl = top_left.unwrap_or(128);
            let pt = |x: i32| if x < 0 { tl } else { t[x as usize] };
            let pl = |y: i32| if y < 0 { tl } else { l[y as usize] };
            let mut h = 0;
            let mut v = 0;
            for k in 0..8i32 {
                h += (k + 1) * (pt(8 + k) - pt(6 - k));
                v += (k + 1) * (pl(8 + k) - pl(6 - k));
            }
            let a = 16 * (l[15] + t[15]);
            let b = (5 * h + 32) >> 6;
            let c = (5 * v + 32) >> 6;
            fill(dst, &|x, y| {
                (a + b * (x as i32 - 7) + c * (y as i32 - 7) + 16) >> 5
            });
        }
    }
}

/// 4:2:0 chroma intra prediction for one 8x8 component (8.3.4).
/// Modes: 0 DC, 1 Horizontal, 2 Vertical, 3 Plane.
pub fn pred_chroma(
    dst: &mut [u8],
    stride: usize,
    mode: u8,
    top: Option<&[i32; 8]>,
    left: Option<&[i32; 8]>,
    top_left: Option<i32>,
) {
    match mode {
        0 => {
            for (bx, by) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
                let st = top.map(|t| t[bx * 4..bx * 4 + 4].iter().sum::<i32>());
                let sl = left.map(|l| l[by * 4..by * 4 + 4].iter().sum::<i32>());
                let v = if (bx, by) == (0, 0) || (bx, by) == (1, 1) {
                    match (st, sl) {
                        (Some(a), Some(b)) => (a + b + 4) >> 3,
                        (None, Some(b)) => (b + 2) >> 2,
                        (Some(a), None) => (a + 2) >> 2,
                        _ => 128,
                    }
                } else if bx == 1 {
                    match (st, sl) {
                        (Some(a), _) => (a + 2) >> 2,
                        (None, Some(b)) => (b + 2) >> 2,
                        _ => 128,
                    }
                } else {
                    match (st, sl) {
                        (_, Some(b)) => (b + 2) >> 2,
                        (Some(a), None) => (a + 2) >> 2,
                        _ => 128,
                    }
                };
                for y in 0..4 {
                    for x in 0..4 {
                        dst[(by * 4 + y) * stride + bx * 4 + x] = v as u8;
                    }
                }
            }
        }
        1 => {
            let l = left.copied().unwrap_or([128; 8]);
            for y in 0..8 {
                for x in 0..8 {
                    dst[y * stride + x] = l[y] as u8;
                }
            }
        }
        2 => {
            let t = top.copied().unwrap_or([128; 8]);
            for y in 0..8 {
                for x in 0..8 {
                    dst[y * stride + x] = t[x] as u8;
                }
            }
        }
        _ => {
            let t = top.copied().unwrap_or([128; 8]);
            let l = left.copied().unwrap_or([128; 8]);
            let tl = top_left.unwrap_or(128);
            let pt = |x: i32| if x < 0 { tl } else { t[x as usize] };
            let pl = |y: i32| if y < 0 { tl } else { l[y as usize] };
            let mut h = 0;
            let mut v = 0;
            for k in 0..4i32 {
                h += (k + 1) * (pt(4 + k) - pt(2 - k));
                v += (k + 1) * (pl(4 + k) - pl(2 - k));
            }
            let a = 16 * (l[7] + t[7]);
            let b = (34 * h + 32) >> 6;
            let c = (34 * v + 32) >> 6;
            for y in 0..8i32 {
                for x in 0..8i32 {
                    dst[y as usize * stride + x as usize] =
                        ((a + b * (x - 3) + c * (y - 3) + 16) >> 5).clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_16x16_reproduces_a_linear_ramp() {
        // f(x, y) = 2x + 3y + 40 around the block; Plane must rebuild it.
        let f = |x: i32, y: i32| 2 * x + 3 * y + 40;
        let mut top = [0i32; 16];
        let mut left = [0i32; 16];
        for i in 0..16 {
            top[i] = f(i as i32, -1);
            left[i] = f(-1, i as i32);
        }
        let mut dst = [0u8; 256];
        pred16x16(&mut dst, 16, 3, Some(&top), Some(&left), Some(f(-1, -1)));
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(dst[y * 16 + x] as i32, f(x as i32, y as i32), "({x},{y})");
            }
        }
    }

    #[test]
    fn chroma_dc_uses_per_quadrant_rules() {
        // Only the top row is available: every quadrant takes its own top sum.
        let top = [10, 10, 10, 10, 50, 50, 50, 50];
        let mut dst = [0u8; 64];
        pred_chroma(&mut dst, 8, 0, Some(&top), None, None);
        assert_eq!(dst[0], 10);
        assert_eq!(dst[7], 50);
        assert_eq!(dst[63], 50);
        assert_eq!(dst[7 * 8], 10);
    }

    #[test]
    fn filter8_smooths_edges() {
        let mut e = Edge8::new();
        e.has_top = true;
        e.has_left = true;
        e.has_top_left = true;
        e.top_left = 0;
        e.top = [100; 16];
        e.left = [100; 8];
        let f = filter8(&e);
        assert_eq!(f.top[0], (0 + 200 + 100 + 2) >> 2);
        assert_eq!(f.top[5], 100);
        assert_eq!(f.top_left, (100 + 0 + 100 + 2) >> 2);
    }
}
