//! Conversions from a decoded planar frame to the packed formats a renderer
//! accepts. These are plain pixel format conversions, not platform APIs, so
//! every integration shares them.

use crate::{Chroma, Frame, Plane};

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
fn to_depth(value: u16, bit_depth: u32, target: u32) -> u32 {
    let value = value as u32;
    if bit_depth > target {
        let shift = bit_depth - target;
        ((value + (1 << (shift - 1))) >> shift).min((1 << target) - 1)
    } else if bit_depth < target {
        value << (target - bit_depth)
    } else {
        value
    }
}

/// One 4:2:0 chroma sample of output `(cx, cy)` from the source plane, averaged
/// over exactly the area the format subsamples.
fn chroma_sample(frame: &Frame, plane: Option<&Plane>, cx: usize, cy: usize) -> u16 {
    let depth = frame.info.bit_depth as u32;
    let Some(plane) = plane else {
        return (1u16 << (depth - 1)).min(plane_max(depth));
    };
    let (horizontal, vertical) = match frame.info.chroma {
        Chroma::Yuv420 => (1, 1),
        Chroma::Yuv422 => (2, 1),
        Chroma::Yuv440 => (2, 1),
        Chroma::Yuv444 => (2, 2),
        Chroma::Monochrome => {
            return (1u16 << (depth - 1)).min(plane_max(depth));
        }
    };
    let mut sum = 0u32;
    let mut count = 0u32;
    for dy in 0..vertical {
        for dx in 0..horizontal {
            let x = (cx * horizontal + dx).min(plane.stride.saturating_sub(1));
            let y = (cy * vertical + dy).min(plane.height.saturating_sub(1));
            if let Some(&value) = plane.data.get(y * plane.stride + x) {
                sum += value as u32;
                count += 1;
            }
        }
    }
    if count == 0 {
        return 0;
    }
    ((sum + count / 2) / count) as u16
}

fn plane_max(depth: u32) -> u16 {
    ((1u32 << depth) - 1) as u16
}

/// NV12: full luma, then interleaved U and V at half resolution in both
/// directions. Chroma is downsampled from whatever the stream carries, so a
/// 4:2:2 or 4:4:4 picture still renders correctly in a 4:2:0 renderer.
pub fn to_nv12(frame: &Frame) -> PackedFrame {
    let width = frame.info.width;
    let height = frame.info.height;
    let depth = frame.info.bit_depth as u32;
    let mut data = vec![0u8; frame_size(width, height, false)];
    for y in 0..height {
        let src = frame.y.row(y);
        let row = &mut data[y * width..y * width + width];
        for (dst, &value) in row.iter_mut().zip(src.iter()) {
            *dst = to_depth(value, depth, 8) as u8;
        }
    }
    let cw = width / 2;
    let ch = height / 2;
    let base = width * height;
    for cy in 0..ch {
        for cx in 0..cw {
            let uu = to_depth(chroma_sample(frame, frame.u.as_ref(), cx, cy), depth, 8) as u8;
            let vv = to_depth(chroma_sample(frame, frame.v.as_ref(), cx, cy), depth, 8) as u8;
            let index = base + cy * width + cx * 2;
            data[index] = uu;
            data[index + 1] = vv;
        }
    }
    PackedFrame {
        stride: width,
        data,
    }
}

/// P010: 10-bit samples left aligned in 16-bit words, chroma interleaved.
pub fn to_p010(frame: &Frame) -> PackedFrame {
    let width = frame.info.width;
    let height = frame.info.height;
    let depth = frame.info.bit_depth as u32;
    let mut data = vec![0u8; frame_size(width, height, true)];
    let mut put = |offset: usize, value: u32| {
        let word = ((value as u16).min(1023)) << 6;
        data[offset..offset + 2].copy_from_slice(&word.to_le_bytes());
    };
    for y in 0..height {
        let src = frame.y.row(y);
        for (x, &value) in src.iter().enumerate() {
            put((y * width + x) * 2, to_depth(value, depth, 10));
        }
    }
    let cw = width / 2;
    let ch = height / 2;
    let base = width * height * 2;
    for cy in 0..ch {
        for cx in 0..cw {
            let index = base + (cy * width + cx * 2) * 2;
            put(index, to_depth(chroma_sample(frame, frame.u.as_ref(), cx, cy), depth, 10));
            put(
                index + 2,
                to_depth(chroma_sample(frame, frame.v.as_ref(), cx, cy), depth, 10),
            );
        }
    }
    PackedFrame {
        stride: width * 2,
        data,
    }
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
        Plane {
            stride: width,
            height,
            data,
        }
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
    fn four_two_two_chroma_is_averaged_horizontally() {
        let mut picture = frame(4, 4, 8, Chroma::Yuv422);
        picture.u = Some(plane(2, 4, |x, _| if x == 0 { 10 } else { 20 }));
        let packed = to_nv12(&picture);
        assert_eq!(packed.data[16], 15);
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
}
