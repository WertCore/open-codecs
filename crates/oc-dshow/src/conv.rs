//! Convert a decoded picture into the uncompressed formats a renderer accepts.

use oc_hevc::picture::Picture;

/// A packed output frame: tight rows, no padding.
pub struct Frame {
    pub stride: usize,
    pub data: Vec<u8>,
}

/// Bytes in one frame of `w` by `h` luma samples for the given output form.
pub fn frame_size(width: usize, height: usize, ten_bit: bool) -> usize {
    if ten_bit {
        width * height * 3
    } else {
        width * height * 3 / 2
    }
}

fn to_depth(value: u16, bit_depth: u32, target: u32) -> u32 {
    let v = value as u32;
    if bit_depth > target {
        let shift = bit_depth - target;
        (v + (1 << (shift - 1))) >> shift
    } else if bit_depth < target {
        v << (target - bit_depth)
    } else {
        v
    }
}

/// Average the chroma of one output 4:2:0 sample from the source plane.
fn chroma_sample(plane: &[u16], stride: usize, bit_depth: u32, sx: usize, sy: usize) -> u32 {
    let mut sum = 0u32;
    let mut count = 0u32;
    for dy in 0..2 {
        for dx in 0..2 {
            match plane.get((sy + dy) * stride + sx + dx) {
                Some(&v) => {
                    sum += v as u32;
                    count += 1;
                }
                None => {}
            }
        }
    }
    if count == 0 {
        return 0;
    }
    let average = (sum + count / 2) / count;
    to_depth(average as u16, bit_depth, if bit_depth > 10 { 10 } else { bit_depth })
}

fn chroma_planes(pic: &Picture) -> (&[u16], &[u16], usize, usize) {
    (
        &pic.u.data,
        &pic.v.data,
        pic.u.width,
        pic.u.height,
    )
}

/// NV12: full luma, then interleaved U and V at half resolution in both directions.
///
/// Chroma is averaged down from whatever the stream carries, so a 4:2:2 or 4:4:4
/// picture still renders correctly in a 4:2:0 renderer such as the EVR.
pub fn to_nv12(pic: &Picture) -> Frame {
    let width = pic.visible_width;
    let height = pic.visible_height;
    let depth = pic.bit_depth;
    let mut data = vec![0u8; frame_size(width, height, false)];
    for y in 0..height {
        let src = &pic.y.data[y * pic.y.width..y * pic.y.width + width];
        let row = &mut data[y * width..y * width + width];
        for (dst, &value) in row.iter_mut().zip(src.iter()) {
            *dst = to_depth(value, depth, 8) as u8;
        }
    }
    let (u, v, stride, rows) = chroma_planes(pic);
    let cw = width / 2;
    let ch = height / 2;
    let base = width * height;
    for cy in 0..ch {
        for cx in 0..cw {
            let sx = (cx * 2).min(stride.saturating_sub(1));
            let sy = (cy * 2).min(rows.saturating_sub(1));
            let uu = chroma_sample(u, stride, depth, sx, sy) as u8;
            let vv = chroma_sample(v, stride, depth, sx, sy) as u8;
            let index = base + cy * width + cx * 2;
            data[index] = uu;
            data[index + 1] = vv;
        }
    }
    Frame {
        stride: width,
        data,
    }
}

/// P010: 10-bit samples left-aligned in 16-bit words, chroma interleaved.
pub fn to_p010(pic: &Picture) -> Frame {
    let width = pic.visible_width;
    let height = pic.visible_height;
    let depth = pic.bit_depth;
    let mut data = vec![0u8; frame_size(width, height, true)];
    let mut put = |offset: usize, value: u32| {
        let word = ((value as u16).min(1023)) << 6;
        data[offset..offset + 2].copy_from_slice(&word.to_le_bytes());
    };
    for y in 0..height {
        let src = &pic.y.data[y * pic.y.width..y * pic.y.width + width];
        for (x, &value) in src.iter().enumerate() {
            put((y * width + x) * 2, to_depth(value, depth, 10));
        }
    }
    let (u, v, stride, rows) = chroma_planes(pic);
    let cw = width / 2;
    let ch = height / 2;
    let base = width * height * 2;
    for cy in 0..ch {
        for cx in 0..cw {
            let sx = (cx * 2).min(stride.saturating_sub(1));
            let sy = (cy * 2).min(rows.saturating_sub(1));
            let index = base + (cy * width + cx * 2) * 2;
            put(index, chroma_sample(u, stride, depth, sx, sy));
            put(index + 2, chroma_sample(v, stride, depth, sx, sy));
        }
    }
    Frame {
        stride: width * 2,
        data,
    }
}