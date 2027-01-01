//! Tables that ITU-T T.81 fixes.

/// Zig-zag order of the 64 DCT coefficients (T.81 Figure A.6, Table K.6):
/// [`ZIGZAG`]`[k]` is the natural index, `vertical * 8 + horizontal`, of the
/// coefficient that comes `k`-th in the entropy-coded segment.
pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The zig-zag walked step by step: up the even diagonals and down the
    /// odd ones, along the four edges of the block.
    fn walked() -> Vec<u8> {
        let (mut vertical, mut horizontal) = (0usize, 0usize);
        let mut up = true;
        let mut order = Vec::with_capacity(64);
        for _ in 0..64 {
            order.push((vertical * 8 + horizontal) as u8);
            if up {
                if vertical == 0 && horizontal < 7 {
                    horizontal += 1;
                    up = false;
                } else if horizontal == 7 {
                    vertical += 1;
                    up = false;
                } else {
                    vertical -= 1;
                    horizontal += 1;
                }
            } else if horizontal == 0 && vertical < 7 {
                vertical += 1;
                up = true;
            } else if vertical == 7 {
                horizontal += 1;
                up = true;
            } else {
                vertical += 1;
                horizontal -= 1;
            }
        }
        order
    }

    #[test]
    fn zigzag_is_the_walk_of_figure_a_6() {
        assert_eq!(&ZIGZAG[..10], &[0, 1, 8, 16, 9, 2, 3, 10, 17, 24]);
        assert_eq!(&ZIGZAG[54..], &[39, 46, 53, 60, 61, 54, 47, 55, 62, 63]);
        let walked = walked();
        let mut sorted = walked.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>(), "the walk visits every coefficient once");
        assert_eq!(ZIGZAG.to_vec(), walked);
    }
}
