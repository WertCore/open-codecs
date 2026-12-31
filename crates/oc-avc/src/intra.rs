//! Intra prediction (H.264 8.3): Intra_4x4 (8.3.1.2), Intra_8x8 with
//! reference sample filtering (8.3.2.2), Intra_16x16 (8.3.3) and 4:2:0
//! chroma (8.3.4). The functions read the neighbouring constructed samples
//! around the block at `data[at]` and write the prediction into it.
//!
//! The directional modes of 8.3.1.2 and 8.3.2.2 all interpolate along the
//! line of samples that runs up the left side of the block, through the
//! corner and along the top. With that line in one array, its 2 and 3 tap
//! averages are computed once and every row of the block is a piece of them.
//!
//! Unavailable samples are only ever read by modes a conforming
//! encoder cannot select; they read as 128 so damaged streams decode
//! deterministically instead of panicking.

/// Which neighbouring samples are available for intra prediction.
#[derive(Clone, Copy, Debug, Default)]
pub struct Avail {
    pub left: bool,
    pub top: bool,
    pub top_left: bool,
    pub top_right: bool,
}

/// Samples p[-1, N-1] up to p[-1, 0], then p[-1, -1], then p[0, -1] to
/// p[2N-1, -1]: 3N + 1 of them, at most 25. The rest makes it a whole
/// register.
type Line = [u8; 32];

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

#[inline(always)]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    // The mean of a and c, rounded down, does without a ninth bit. The bit
    // lost there would not change the result.
    avg2(b, (a & c) + ((a ^ c) >> 1))
}

/// Read the line of an N x N block. The samples above and to the right are
/// replaced by the last one above if they are not available (8.3.1.2).
#[inline(always)]
fn line<const N: usize>(data: &[u8], at: usize, stride: usize, avail: Avail) -> Line {
    let mut e = [128; 32];
    if avail.left {
        for y in 0..N {
            e[N - 1 - y] = data[at + y * stride - 1];
        }
    }
    if avail.top_left {
        e[N] = data[at - stride - 1];
    }
    if avail.top {
        e[N + 1..][..N].copy_from_slice(&data[at - stride..][..N]);
        if avail.top_right {
            e[2 * N + 1..][..N].copy_from_slice(&data[at - stride + N..][..N]);
        } else {
            let last = e[2 * N];
            e[2 * N + 1..][..N].fill(last);
        }
    }
    e
}

/// Averages of samples i - 1, i and i + 1 of a line for an N x N block. The
/// line goes on with copies of its ends.
#[inline(always)]
fn three<const N: usize>(e: &Line) -> Line {
    let last = 3 * N;
    let (mut before, mut after) = (*e, *e);
    before[1..].copy_from_slice(&e[..31]);
    after[..31].copy_from_slice(&e[1..]);
    after[last] = e[last];
    let mut out = [0; 32];
    // One register does for the 13 samples of 4x4 blocks.
    let n = if N == 4 { 16 } else { 32 };
    for i in 0..n {
        out[i] = avg3(before[i], e[i], after[i]);
    }
    out
}

/// Averages of samples i and i + 1.
#[inline(always)]
fn two<const N: usize>(e: &Line) -> Line {
    let mut after = *e;
    after[..31].copy_from_slice(&e[1..]);
    let mut out = [0; 32];
    let n = if N == 4 { 16 } else { 32 };
    for i in 0..n {
        out[i] = avg2(e[i], after[i]);
    }
    out
}

/// Copy N samples to every row of the block; `from(y)` says which.
#[inline(always)]
fn rows<'e, const N: usize>(
    data: &mut [u8],
    at: usize,
    stride: usize,
    from: impl Fn(usize) -> &'e [u8],
) {
    for y in 0..N {
        data[at + y * stride..][..N].copy_from_slice(&from(y)[..N]);
    }
}

#[inline(always)]
fn fill<const N: usize>(data: &mut [u8], at: usize, stride: usize, v: impl Fn(usize) -> u8) {
    for y in 0..N {
        data[at + y * stride..][..N].fill(v(y));
    }
}

/// The nine modes shared by Intra_4x4 and Intra_8x8, on the line `e`.
#[inline(always)]
fn directional<const N: usize>(
    data: &mut [u8],
    at: usize,
    stride: usize,
    mode: u8,
    e: &Line,
    avail: Avail,
) {
    let top = N + 1;
    match mode {
        0 => rows::<N>(data, at, stride, |_| &e[top..]),
        1 => fill::<N>(data, at, stride, |y| e[N - 1 - y]),
        2 => {
            let sum = |s: &[u8]| s.iter().map(|&v| v as u32).sum::<u32>();
            let (l, t) = (sum(&e[..N]), sum(&e[top..][..N]));
            let n = N as u32;
            let v = match (avail.top, avail.left) {
                (true, true) => (t + l + n) / (2 * n),
                (true, false) => (t + n / 2) / n,
                (false, true) => (l + n / 2) / n,
                (false, false) => 128,
            };
            fill::<N>(data, at, stride, |_| v as u8);
        }
        3 => {
            let a3 = three::<N>(e);
            rows::<N>(data, at, stride, |y| &a3[top + 1 + y..]);
        }
        4 => {
            let a3 = three::<N>(e);
            rows::<N>(data, at, stride, |y| &a3[N - y..]);
        }
        5 => {
            let (a2, a3) = (two::<N>(e), three::<N>(e));
            // Row y is row y - 2 moved right by one; what comes in on the
            // left is every other average up the left side.
            for y in 0..N {
                let from = if y % 2 == 0 { &a2 } else { &a3 };
                let enter = y / 2;
                let row = &mut data[at + y * stride..][..N];
                for (x, v) in row[..enter].iter_mut().enumerate() {
                    *v = a3[N + 1 - y + 2 * x];
                }
                row[enter..].copy_from_slice(&from[N..][..N - enter]);
            }
        }
        6 => {
            let (a2, a3) = (two::<N>(e), three::<N>(e));
            let mut q = [0u8; 24];
            for j in 0..N {
                q[2 * j] = a2[j];
                q[2 * j + 1] = a3[j + 1];
            }
            q[2 * N..][..N - 2].copy_from_slice(&a3[top..][..N - 2]);
            rows::<N>(data, at, stride, |y| &q[2 * (N - 1 - y)..]);
        }
        7 => {
            let (a2, a3) = (two::<N>(e), three::<N>(e));
            rows::<N>(data, at, stride, |y| {
                if y % 2 == 0 {
                    &a2[top + y / 2..]
                } else {
                    &a3[top + 1 + y / 2..]
                }
            });
        }
        _ => {
            // Down the left side, l[j] = e[N - 1 - j]; then its last sample.
            let l = |j: usize| e[N - 1 - j.min(N - 1)];
            let mut q = [l(N - 1); 24];
            for j in 0..N - 1 {
                q[2 * j] = avg2(l(j), l(j + 1));
                q[2 * j + 1] = avg3(l(j), l(j + 1), l(j + 2));
            }
            rows::<N>(data, at, stride, |y| &q[2 * y..]);
        }
    }
}

/// Intra_4x4 prediction (8.3.1.2.1 - 8.3.1.2.9).
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn pred4x4(data: &mut [u8], at: usize, stride: usize, mode: u8, avail: Avail) {
    let e = line::<4>(data, at, stride, avail);
    directional::<4>(data, at, stride, mode, &e, avail);
}

/// Reference sample filtering for Intra_8x8 (8.3.2.2.1).
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn filter8(e: &Line, avail: Avail) -> Line {
    if avail.left && avail.top_left && avail.top {
        return three::<8>(e);
    }
    // The line has a gap wherever samples are unavailable, and its ends and
    // the edges of the gaps are repeated.
    let mut f = *e;
    let ok = |i: usize| match i {
        0..=7 => avail.left,
        8 => avail.top_left,
        9..=24 => avail.top,
        _ => false,
    };
    for i in 0..25 {
        if ok(i) {
            let below = if i > 0 && ok(i - 1) { e[i - 1] } else { e[i] };
            let above = if ok(i + 1) { e[i + 1] } else { e[i] };
            f[i] = avg3(below, e[i], above);
        }
    }
    f
}

/// Intra_8x8 prediction (8.3.2.2.2 - 8.3.2.2.10), filtering included.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn pred8x8(data: &mut [u8], at: usize, stride: usize, mode: u8, avail: Avail) {
    let e = filter8(&line::<8>(data, at, stride, avail), avail);
    directional::<8>(data, at, stride, mode, &e, avail);
}

/// The N samples above the block and to its left, 128 where unavailable.
#[inline(always)]
fn sides<const N: usize>(
    data: &[u8],
    at: usize,
    stride: usize,
    avail: Avail,
) -> ([u8; N], [u8; N]) {
    let mut top = [128; N];
    let mut left = [128; N];
    if avail.top {
        top.copy_from_slice(&data[at - stride..][..N]);
    }
    if avail.left {
        for (y, v) in left.iter_mut().enumerate() {
            *v = data[at + y * stride - 1];
        }
    }
    (top, left)
}

/// Plane prediction (8.3.3.4, 8.3.4.4): the gradients are weighted sums of
/// differences across the block, scaled by `gain` / 64.
#[inline(always)]
fn plane<const N: usize>(data: &mut [u8], at: usize, stride: usize, gain: i32, avail: Avail) {
    let (top, left) = sides::<N>(data, at, stride, avail);
    let corner = if avail.top_left {
        data[at - stride - 1]
    } else {
        128
    };
    let half = N / 2;
    let gradient = |s: &[u8; N]| {
        let mut sum = 0;
        for k in 0..half {
            let low = if k + 1 < half {
                s[half - 2 - k]
            } else {
                corner
            };
            sum += (k as i32 + 1) * (s[half + k] as i32 - low as i32);
        }
        (gain * sum + 32) >> 6
    };
    let (b, c) = (gradient(&top), gradient(&left));
    let a = 16 * (left[N - 1] as i32 + top[N - 1] as i32);
    let origin = half as i32 - 1;
    for y in 0..N {
        // Values stay below 20,000: |b| and |c| are at most 717 across 16
        // samples and 1,355 across 8, so 16 bits do.
        let start = (a + c * (y as i32 - origin) - b * origin + 16) as i16;
        for (x, v) in data[at + y * stride..][..N].iter_mut().enumerate() {
            *v = ((start.wrapping_add(b as i16 * x as i16)) >> 5).clamp(0, 255) as u8;
        }
    }
}

/// Intra_16x16 prediction (8.3.3).
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn pred16x16(data: &mut [u8], at: usize, stride: usize, mode: u8, avail: Avail) {
    if mode > 2 {
        return plane::<16>(data, at, stride, 5, avail);
    }
    let (top, left) = sides::<16>(data, at, stride, avail);
    match mode {
        0 => rows::<16>(data, at, stride, |_| &top),
        1 => fill::<16>(data, at, stride, |y| left[y]),
        _ => {
            let sum = |s: &[u8; 16]| s.iter().map(|&v| v as u32).sum::<u32>();
            let v = match (avail.top, avail.left) {
                (true, true) => (sum(&top) + sum(&left) + 16) >> 5,
                (true, false) => (sum(&top) + 8) >> 4,
                (false, true) => (sum(&left) + 8) >> 4,
                (false, false) => 128,
            };
            fill::<16>(data, at, stride, |_| v as u8);
        }
    }
}

/// 4:2:0 chroma intra prediction for one 8x8 component (8.3.4).
/// Modes: 0 DC, 1 Horizontal, 2 Vertical, 3 Plane.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub fn pred_chroma(data: &mut [u8], at: usize, stride: usize, mode: u8, avail: Avail) {
    if mode > 2 {
        return plane::<8>(data, at, stride, 34, avail);
    }
    let (top, left) = sides::<8>(data, at, stride, avail);
    match mode {
        1 => fill::<8>(data, at, stride, |y| left[y]),
        2 => rows::<8>(data, at, stride, |_| &top),
        _ => {
            let sum = |s: &[u8]| s.iter().map(|&v| v as u32).sum::<u32>();
            for b in 0..4 {
                let (x, y) = (b % 2 * 4, b / 2 * 4);
                let (t, l) = (sum(&top[x..x + 4]), sum(&left[y..y + 4]));
                // The quadrants on the diagonal use both sides, the others
                // only their outer one, if there is a choice (8.3.4.1-3).
                let v = match (avail.top, avail.left) {
                    (true, true) if x == y => (t + l + 4) >> 3,
                    (false, false) => 128,
                    (true, left) if x > 0 || !left => (t + 2) >> 2,
                    _ => (l + 2) >> 2,
                };
                fill::<4>(data, at + y * stride + x, stride, |_| v as u8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prediction formulas of 8.3.1.2 and 8.3.2.2, sample by sample.
    mod reference {
        #[inline]
        fn avg2(a: i32, b: i32) -> u8 {
            ((a + b + 1) >> 1) as u8
        }

        #[inline]
        fn avg3(a: i32, b: i32, c: i32) -> u8 {
            ((a + 2 * b + c + 2) >> 2) as u8
        }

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
    }

    const STRIDE: usize = 40;
    const AT: usize = 4 * STRIDE + 8;

    fn samples(seed: u32) -> Vec<u8> {
        let mut s = seed;
        let step = || {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (s >> 16) as u8
        };
        std::iter::repeat_with(step).take(STRIDE * 24).collect()
    }

    fn all_avail() -> impl Iterator<Item = Avail> {
        (0..16).map(|k| Avail {
            left: k & 1 != 0,
            top: k & 2 != 0,
            top_left: k & 4 != 0,
            top_right: k & 8 != 0,
        })
    }

    #[test]
    fn block_modes_match_the_formulas() {
        for seed in 0..60 {
            let data = samples(seed);
            for avail in all_avail() {
                for mode in 0..9 {
                    let edge = |n: usize, top: &mut [i32], left: &mut [i32]| {
                        if avail.top {
                            for x in 0..2 * n {
                                let x0 = if avail.top_right { x } else { x.min(n - 1) };
                                top[x] = data[AT - STRIDE + x0] as i32;
                            }
                        }
                        if avail.left {
                            (0..n).for_each(|y| left[y] = data[AT + y * STRIDE - 1] as i32);
                        }
                    };
                    let corner = if avail.top_left {
                        data[AT - STRIDE - 1] as i32
                    } else {
                        128
                    };
                    macro_rules! check {
                        ($edge:ident, $pred:ident, $n:literal) => {
                            let mut e = reference::$edge::new();
                            edge($n, &mut e.top, &mut e.left);
                            e.top_left = corner;
                            (e.has_top, e.has_left) = (avail.top, avail.left);
                            e.has_top_left = avail.top_left;
                            let (mut a, mut b) = (data.clone(), data.clone());
                            reference::$pred(&mut a[AT..], STRIDE, mode, &e);
                            $pred(&mut b, AT, STRIDE, mode, avail);
                            assert!(a == b, "{}x{} mode {mode} {avail:?}", $n, $n);
                        };
                    }
                    check!(Edge4, pred4x4, 4);
                    check!(Edge8, pred8x8, 8);
                }
            }
        }
    }

    const ALL: Avail = Avail {
        left: true,
        top: true,
        top_left: true,
        top_right: true,
    };

    #[test]
    fn plane_reproduces_a_linear_ramp() {
        // f(x, y) = 2x + 3y + 40 around the block; Plane must rebuild it.
        let f = |x: i32, y: i32| (2 * x + 3 * y + 40) as u8;
        let mut data = vec![0u8; STRIDE * 24];
        for i in 0..16 {
            data[AT - STRIDE + i] = f(i as i32, -1);
            data[AT + i * STRIDE - 1] = f(-1, i as i32);
        }
        data[AT - STRIDE - 1] = f(-1, -1);
        for n in [16, 8] {
            let mut data = data.clone();
            if n == 16 {
                pred16x16(&mut data, AT, STRIDE, 3, ALL);
            } else {
                pred_chroma(&mut data, AT, STRIDE, 3, ALL);
            }
            for (y, x) in (0..n).flat_map(|y| (0..n).map(move |x| (y, x))) {
                assert_eq!(
                    data[AT + y * STRIDE + x],
                    f(x as i32, y as i32),
                    "{n}: ({x},{y})"
                );
            }
        }
    }

    #[test]
    fn plane_matches_32_bit_arithmetic_at_the_extremes() {
        for seed in 0..200 {
            // Only black and white: the steepest gradients there are.
            let mut data: Vec<u8> = samples(seed).iter().map(|&v| 255 * (v >> 7)).collect();
            if seed % 2 == 0 {
                for i in 0..16 {
                    data[AT - STRIDE + i] = if i < 8 { 0 } else { 255 };
                    data[AT + i * STRIDE - 1] = if (i < 8) == (seed % 4 == 0) { 0 } else { 255 };
                }
            }
            for (n, gain) in [(16i32, 5), (8, 34)] {
                let p = |x: i32, y: i32| data[(AT as i32 + y * STRIDE as i32 + x) as usize] as i32;
                let half = n / 2;
                let (mut h, mut v) = (0, 0);
                for k in 0..half {
                    h += (k + 1) * (p(half + k, -1) - p(half - 2 - k, -1));
                    v += (k + 1) * (p(-1, half + k) - p(-1, half - 2 - k));
                }
                let (b, c) = ((gain * h + 32) >> 6, (gain * v + 32) >> 6);
                let a = 16 * (p(-1, n - 1) + p(n - 1, -1));
                let mut got = data.clone();
                if n == 16 {
                    pred16x16(&mut got, AT, STRIDE, 3, ALL);
                } else {
                    pred_chroma(&mut got, AT, STRIDE, 3, ALL);
                }
                for (y, x) in (0..n).flat_map(|y| (0..n).map(move |x| (y, x))) {
                    let o = half - 1;
                    let want = ((a + b * (x - o) + c * (y - o) + 16) >> 5).clamp(0, 255);
                    let at = AT + y as usize * STRIDE + x as usize;
                    assert_eq!(got[at] as i32, want, "{n}: ({x},{y}) seed {seed}");
                }
            }
        }
    }

    #[test]
    fn chroma_dc_uses_per_quadrant_rules() {
        // Top samples 10 and 50, left samples 90 and 30, by halves.
        let mut data = vec![0u8; STRIDE * 24];
        for i in 0..8 {
            data[AT - STRIDE + i] = if i < 4 { 10 } else { 50 };
            data[AT + i * STRIDE - 1] = if i < 4 { 90 } else { 30 };
        }
        for (left, top, want) in [
            (true, true, [50, 50, 30, 40]),
            (false, true, [10, 50, 10, 50]),
            (true, false, [90, 90, 30, 30]),
            (false, false, [128; 4]),
        ] {
            let mut got = data.clone();
            let avail = Avail { left, top, ..ALL };
            pred_chroma(&mut got, AT, STRIDE, 0, avail);
            let corners = [0, 7, 7 * STRIDE, 7 * STRIDE + 7].map(|o| got[AT + o]);
            assert_eq!(corners, want, "left {left} top {top}");
        }
    }
}
