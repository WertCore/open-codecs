//! Conversions from a decoded planar frame to the packed formats a renderer
//! accepts. These are plain pixel format conversions, not platform APIs, so
//! every integration shares them.

use crate::{Chroma, Frame, Plane, Samples};

/// A packed output frame: tight rows, no padding.
pub struct PackedFrame {
    pub stride: usize,
    pub data: Vec<u8>,
}

/// Bytes in one frame of `width` by `height` luma samples for the given output
/// form.
pub fn frame_size(width: usize, height: usize, ten_bit: bool) -> usize {
    if ten_bit {
        width * height * 3
    } else {
        width * height * 3 / 2
    }
}

/// Shift one sample from the source depth onto the target depth, rounding when
/// reducing.
#[inline(always)]
fn to_depth(value: impl Into<u32>, bit_depth: u32, target: u32) -> u16 {
    let value = value.into();
    let value = if bit_depth > target {
        let shift = bit_depth - target;
        ((value + (1 << (shift - 1))) >> shift).min((1 << target) - 1)
    } else {
        value << (target - bit_depth)
    };
    value as u16
}

/// Evaluates an expression with a row as a slice of its own sample type.
macro_rules! with_row {
    ($samples:expr, $row:ident => $body:expr) => {
        match $samples {
            Samples::Bytes($row) => $body,
            Samples::Words($row) => $body,
        }
    };
}

/// Row `cy` of the chroma of a 4:2:0 picture, in the depth of the stream. A
/// sample is the average of exactly the area it covers in `plane`, or the one
/// that covers its area if chroma has fewer samples.
fn chroma_row(plane: &Plane, chroma: Chroma, cy: usize, sums: &mut [u32], out: &mut [u16]) {
    let (across, down) = match chroma {
        Chroma::Yuv411 | Chroma::Yuv410 => {
            let rows = if chroma == Chroma::Yuv411 { [2 * cy, 2 * cy + 1] } else { [cy / 2; 2] };
            let last = plane.height().saturating_sub(1);
            if plane.height() == 0 || plane.width() == 0 {
                return;
            }
            let rows = rows.map(|y| plane.row(y.min(last)));
            for (x, to) in out.iter_mut().enumerate() {
                let x = (x / 2).min(plane.width() - 1);
                *to = ((u32::from(rows[0].get(x)) + u32::from(rows[1].get(x)) + 1) >> 1) as u16;
            }
            return;
        }
        Chroma::Yuv420 | Chroma::Monochrome => (1, 1),
        Chroma::Yuv422 => (1, 2),
        Chroma::Yuv440 => (2, 1),
        Chroma::Yuv444 => (2, 2),
    };
    sums.fill(0);
    for y in cy * down..(cy + 1) * down {
        if y >= plane.height() {
            break;
        }
        with_row!(plane.row(y), row => {
            if across == 1 {
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum += u32::from(value);
                }
            } else {
                for (sum, pair) in sums.iter_mut().zip(row.chunks_exact(2)) {
                    *sum += u32::from(pair[0]) + u32::from(pair[1]);
                }
            }
        });
    }
    // Two or four samples, or only one.
    let shift = (across * down as u32).trailing_zeros();
    for (to, &sum) in out.iter_mut().zip(&*sums) {
        *to = ((sum + (1 << shift >> 1)) >> shift) as u16;
    }
}

/// Packs a frame as luma, followed by chroma at half resolution in both
/// directions, Cb and Cr in turn. Each sample takes the `N` bytes that `put`
/// makes of it once it has the given depth.
fn pack<const N: usize>(frame: &Frame, depth: u32, put: impl Fn(u16) -> [u8; N]) -> PackedFrame {
    let (width, height) = (frame.info.width, frame.info.height);
    let source = frame.info.bit_depth as u32;
    let stride = width * N;
    let mut data = vec![0u8; frame_size(width, height, N == 2)];
    let (luma, chroma) = data.split_at_mut(stride * height);
    let rows = frame.y.height().min(height);
    for (y, out) in (0..rows).zip(luma.chunks_exact_mut(stride.max(1))) {
        with_row!(frame.y.row(y), row => {
            for (to, &from) in out.chunks_exact_mut(N).zip(row) {
                to.copy_from_slice(&put(to_depth(from, source, depth)));
            }
        });
    }
    let (cw, ch) = (width / 2, height / 2);
    // Without chroma there is no colour, which is the middle of the range.
    let mut planes = [&frame.u, &frame.v].map(|plane| (plane, vec![1u16 << (source - 1); cw]));
    let mut sums = vec![0u32; cw];
    for (cy, out) in (0..ch).zip(chroma.chunks_exact_mut(stride.max(1))) {
        for (plane, row) in &mut planes {
            if let (Some(plane), true) = (plane, frame.info.chroma != Chroma::Monochrome) {
                chroma_row(plane, frame.info.chroma, cy, &mut sums, row);
            }
        }
        let [(_, u), (_, v)] = &planes;
        for ((to, &u), &v) in out.chunks_exact_mut(2 * N).zip(u).zip(v) {
            to[..N].copy_from_slice(&put(to_depth(u, source, depth)));
            to[N..].copy_from_slice(&put(to_depth(v, source, depth)));
        }
    }
    PackedFrame { stride, data }
}

/// NV12: full luma, then interleaved U and V at half resolution in both
/// directions. Chroma is downsampled from whatever the stream carries, so a
/// 4:2:2 or 4:4:4 picture still renders correctly in a 4:2:0 renderer.
pub fn to_nv12(frame: &Frame) -> PackedFrame {
    pack(frame, 8, |value| [value as u8])
}

/// P010: 10-bit samples left aligned in 16-bit words, chroma interleaved.
pub fn to_p010(frame: &Frame) -> PackedFrame {
    pack(frame, 10, |value| (value << 6).to_le_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrameInfo, Plane};

    fn plane(width: usize, height: usize, sample: impl Fn(usize, usize) -> u16) -> Plane {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                data.push(sample(x, y));
            }
        }
        Plane::new(data, width, height)
    }

    fn frame(width: usize, height: usize, bit_depth: u8, chroma: Chroma) -> Frame {
        let (sub_w, sub_h) = chroma.subsampling();
        Frame {
            info: FrameInfo {
                width,
                height,
                bit_depth,
                chroma,
            },
            y: plane(width, height, |x, y| (x + y) as u16),
            u: Some(plane(width / sub_w, height / sub_h, |_, _| 100)),
            v: Some(plane(width / sub_w, height / sub_h, |_, _| 200)),
        }
    }

    #[test]
    fn nv12_interleaves_chroma() {
        let packed = to_nv12(&frame(4, 4, 8, Chroma::Yuv420));
        assert_eq!(packed.stride, 4);
        assert_eq!(packed.data.len(), 24);
        assert_eq!(packed.data[0], 0);
        assert_eq!(packed.data[1], 1);
        assert_eq!(packed.data[16], 100);
        assert_eq!(packed.data[17], 200);
    }

    #[test]
    fn four_two_two_chroma_is_averaged_vertically() {
        let mut picture = frame(4, 4, 8, Chroma::Yuv422);
        picture.u = Some(plane(2, 4, |x, y| (10 * y + x) as u16));
        let packed = to_nv12(&picture);
        assert_eq!([16, 18, 20, 22].map(|i| packed.data[i]), [5, 6, 25, 26]);
    }

    #[test]
    fn four_four_four_chroma_is_averaged_in_both_directions() {
        let mut picture = frame(4, 4, 8, Chroma::Yuv444);
        picture.u = Some(plane(4, 4, |x, y| (x + 2 * y) as u16 * 10));
        let packed = to_nv12(&picture);
        assert_eq!(packed.data[16], 15);
    }

    #[test]
    fn four_four_zero_chroma_is_averaged_horizontally() {
        let mut picture = frame(4, 4, 8, Chroma::Yuv440);
        picture.u = Some(plane(4, 2, |x, _| (x as u16) * 10));
        let packed = to_nv12(&picture);
        assert_eq!(packed.data[16], 5);
    }

    #[test]
    fn ten_bit_is_narrowed_when_needed() {
        let mut picture = frame(2, 2, 10, Chroma::Yuv420);
        picture.y = plane(2, 2, |_, _| 1023);
        let packed = to_nv12(&picture);
        assert_eq!(packed.data[0], 255);
        let packed = to_p010(&picture);
        assert_eq!(packed.data[0] as u16 | ((packed.data[1] as u16) << 8), 1023 << 6);
    }

    #[test]
    fn monochrome_chroma_is_neutral() {
        let mut picture = frame(2, 2, 8, Chroma::Monochrome);
        picture.u = None;
        picture.v = None;
        let packed = to_nv12(&picture);
        assert_eq!(packed.data[4], 128);
        assert_eq!(packed.data[5], 128);
    }

    #[test]
    fn frame_size_matches_the_packed_layout() {
        assert_eq!(frame_size(4, 4, false), 24);
        assert_eq!(frame_size(4, 4, true), 48);
    }

    /// One chroma sample by its definition: the average of what its four luma
    /// samples have.
    fn chroma_at(plane: &dyn Fn(usize, usize) -> u16, chroma: Chroma, cx: usize, cy: usize) -> u16 {
        let (sub_w, sub_h) = chroma.subsampling();
        let sum: usize = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .map(|(dx, dy)| plane((2 * cx + dx) / sub_w, (2 * cy + dy) / sub_h) as usize)
            .iter()
            .sum();
        ((sum + 2) / 4) as u16
    }

    #[test]
    fn every_format_matches_the_definition() {
        let formats =
            [Chroma::Yuv420, Chroma::Yuv422, Chroma::Yuv440, Chroma::Yuv444, Chroma::Yuv411, Chroma::Yuv410];
        for chroma in formats {
            for depth in [8u8, 9, 10, 12] {
                for (width, height) in [(2usize, 2usize), (34, 6), (48, 4), (35, 7)] {
                    let max = (1usize << depth) - 1;
                    let value = move |seed: usize| {
                        move |x: usize, y: usize| ((x * 7919 + y * 104_729 + seed * 31) % (max + 1)) as u16
                    };
                    let (sub_w, sub_h) = chroma.subsampling();
                    let (cw, ch) = (width.div_ceil(sub_w), height.div_ceil(sub_h));
                    let mut picture = frame(width, height, depth, chroma);
                    picture.y = plane(width, height, value(1));
                    picture.u = Some(plane(cw, ch, value(2)));
                    picture.v = Some(plane(cw, ch, value(3)));
                    let mut frames = vec![picture];
                    if depth == 8 {
                        // The same in bytes, and in the middle of a larger buffer.
                        let mut picture = frames[0].clone();
                        let bytes = |w: usize, h: usize, seed| {
                            let mut data = vec![0xee; (w + 5) * (h + 3)];
                            for (y, row) in data.chunks_mut(w + 5).skip(2).take(h).enumerate() {
                                for (x, to) in row[3..3 + w].iter_mut().enumerate() {
                                    *to = value(seed)(x, y) as u8;
                                }
                            }
                            Plane::of(std::sync::Arc::new(data), 0, w + 5, [3, 2, w, h])
                        };
                        picture.y = bytes(width, height, 1);
                        picture.u = Some(bytes(cw, ch, 2));
                        picture.v = Some(bytes(cw, ch, 3));
                        frames.push(picture);
                    }
                    for picture in &frames {
                        let (nv12, p010) = (to_nv12(picture), to_p010(picture));
                        let check = |at: usize, value: u16| {
                            let word = u16::from_le_bytes([p010.data[2 * at], p010.data[2 * at + 1]]);
                            assert_eq!(nv12.data[at] as u16, to_depth(value, depth as u32, 8));
                            assert_eq!(word, to_depth(value, depth as u32, 10) << 6);
                        };
                        for y in 0..height {
                            for x in 0..width {
                                check(y * width + x, value(1)(x, y));
                            }
                        }
                        for cy in 0..height / 2 {
                            for cx in 0..width / 2 {
                                let at = height * width + cy * width + 2 * cx;
                                check(at, chroma_at(&value(2), chroma, cx, cy));
                                check(at + 1, chroma_at(&value(3), chroma, cx, cy));
                            }
                        }
                    }
                }
            }
        }
    }
}
