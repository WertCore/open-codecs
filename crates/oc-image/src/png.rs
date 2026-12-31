//! PNG decoder (ISO/IEC 15948), 1/2/4/8/16-bit, all colour types, Adam7.

use crate::inflate::{crc32, zlib_decode_at_most};
use crate::{Image, Result};

/// Start and step of the columns and rows in each pass of Adam7.
const PASSES: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

pub fn is_png(data: &[u8]) -> bool {
    data.len() >= 8 && &data[..8] == b"\x89PNG\r\n\x1a\n"
}

pub fn decode(data: &[u8]) -> Result<Image> {
    if !is_png(data) {
        return Err("png: bad signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut depth = 0u8;
    let mut color = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &data[pos + 4..pos + 8];
        pos += 8;
        if pos.checked_add(len).map_or(true, |e| e + 4 > data.len()) {
            return Err("png: truncated chunk".into());
        }
        let body = &data[pos..pos + len];
        let crc = u32::from_be_bytes(data[pos + len..pos + len + 4].try_into().unwrap());
        let mut check = Vec::with_capacity(4 + len);
        check.extend_from_slice(kind);
        check.extend_from_slice(body);
        if crc32(&check) != crc {
            return Err(format!("png: CRC mismatch in {} chunk", String::from_utf8_lossy(kind)).into());
        }
        pos += len + 4;
        match kind {
            b"IHDR" => {
                if len != 13 {
                    return Err("png: bad IHDR length".into());
                }
                width = u32::from_be_bytes(body[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(body[4..8].try_into().unwrap()) as usize;
                depth = body[8];
                color = body[9];
                if body[10] != 0 || body[11] != 0 {
                    return Err("png: unsupported compression/filter method".into());
                }
                interlace = body[12];
                if interlace > 1 {
                    return Err("png: unknown interlace method".into());
                }
                if width == 0 || height == 0 {
                    return Err("png: zero dimensions".into());
                }
                let ok = match color {
                    0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
                    2 | 4 | 6 => matches!(depth, 8 | 16),
                    3 => matches!(depth, 1 | 2 | 4 | 8),
                    _ => false,
                };
                if !ok {
                    return Err("png: invalid colour type / bit depth".into());
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                if len % 3 != 0 || len > 768 {
                    return Err("png: bad PLTE length".into());
                }
                palette = body.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"tRNS" => trns = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }
    if !saw_ihdr || !saw_iend {
        return Err("png: missing IHDR or IEND".into());
    }
    if idat.is_empty() {
        return Err("png: missing IDAT".into());
    }
    let channels = match color {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    if width.checked_mul(height).map_or(true, |pixels| pixels > crate::MAX_PIXELS) {
        return Err("png: picture is too large".into());
    }
    // One byte for the filter comes before each row. More data than that has no
    // meaning, and may be endless.
    let rows = |w: usize, h: usize| if w == 0 { 0 } else { h * (1 + (w * channels * depth as usize).div_ceil(8)) };
    let expected: usize = match interlace {
        0 => rows(width, height),
        _ => PASSES
            .iter()
            .map(|&(x, y, dx, dy)| {
                rows(width.saturating_sub(x).div_ceil(dx), height.saturating_sub(y).div_ceil(dy))
            })
            .sum(),
    };
    let (raw, _) = zlib_decode_at_most(&idat, expected)?;
    if raw.len() < expected {
        return Err("png: image data too short".into());
    }
    let mut rgba = vec![0u8; width * height * 4];
    let mut min_alpha = 255u8;
    if interlace == 0 {
        decode_pass(
            &raw, width, height, channels, depth, color, &palette, &trns, &mut rgba, &mut min_alpha,
        )?;
    } else {
        rgba = decode_interlaced(&raw, width, height, channels, depth, color, &palette, &trns)?;
        min_alpha = 255;
        for px in rgba.chunks_exact(4) {
            min_alpha &= px[3];
        }
    }
    Ok(Image {
        width,
        height,
        rgba,
        has_alpha: min_alpha != 255,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_pass(
    raw: &[u8],
    pw: usize,
    ph: usize,
    channels: usize,
    depth: u8,
    color: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
    out: &mut [u8],
    min_alpha: &mut u8,
) -> Result<()> {
    let (pw, ph) = (pw, ph);
    let bpp_bits = channels * depth as usize;
    let row_bytes = (pw * bpp_bits + 7) / 8;
    let filter_bpp = ((bpp_bits + 7) / 8).max(1);
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    for y in 0..ph {
        let base = y * (row_bytes + 1);
        if base + 1 + row_bytes > raw.len() {
            return Err("png: image data too short".into());
        }
        let filter = raw[base];
        cur.copy_from_slice(&raw[base + 1..base + 1 + row_bytes]);
        match filter {
            0 => {}
            1 => {
                for i in filter_bpp..row_bytes {
                    cur[i] = cur[i].wrapping_add(cur[i - filter_bpp]);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    cur[i] = cur[i].wrapping_add(prev[i]);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let a = if i >= filter_bpp { cur[i - filter_bpp] as u16 } else { 0 };
                    let b = prev[i] as u16;
                    cur[i] = cur[i].wrapping_add(((a + b) / 2) as u8);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= filter_bpp { cur[i - filter_bpp] as i16 } else { 0 };
                    let b = prev[i] as i16;
                    let c = if i >= filter_bpp { prev[i - filter_bpp] as i16 } else { 0 };
                    let p = a + b - c;
                    let pa = (p - a).abs();
                    let pb = (p - b).abs();
                    let pc = (p - c).abs();
                    let pred = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c };
                    cur[i] = cur[i].wrapping_add(pred as u8);
                }
            }
            _ => return Err("png: invalid filter type".into()),
        }
        let out_row = y * pw;
        for x in 0..pw {
            let (r, g, b, a) = sample_pixel(&cur, x, depth, color, palette, trns)?;
            let at = (out_row + x) * 4;
            out[at] = r;
            out[at + 1] = g;
            out[at + 2] = b;
            out[at + 3] = a;
            *min_alpha &= a;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(())
}

fn decode_interlaced(
    raw: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    depth: u8,
    color: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; width * height * 4];
    let mut offset = 0usize;
    let bpp_bits = channels * depth as usize;
    for &(x0, y0, dx, dy) in &PASSES {
        let pw = if width > x0 { (width - x0 + dx - 1) / dx } else { 0 };
        let ph = if height > y0 { (height - y0 + dy - 1) / dy } else { 0 };
        if pw == 0 || ph == 0 {
            continue;
        }
        let row_bytes = (pw * bpp_bits + 7) / 8;
        let filter_bpp = ((bpp_bits + 7) / 8).max(1);
        let mut prev = vec![0u8; row_bytes];
        let mut cur = vec![0u8; row_bytes];
        for y in 0..ph {
            let base = offset + y * (row_bytes + 1);
            if base + 1 + row_bytes > raw.len() {
                return Err("png: interlace data too short".into());
            }
            let filter = raw[base];
            cur.copy_from_slice(&raw[base + 1..base + 1 + row_bytes]);
            match filter {
                0 => {}
                1 => {
                    for i in filter_bpp..row_bytes {
                        cur[i] = cur[i].wrapping_add(cur[i - filter_bpp]);
                    }
                }
                2 => {
                    for i in 0..row_bytes {
                        cur[i] = cur[i].wrapping_add(prev[i]);
                    }
                }
                3 => {
                    for i in 0..row_bytes {
                        let a = if i >= filter_bpp { cur[i - filter_bpp] as u16 } else { 0 };
                        let b = prev[i] as u16;
                        cur[i] = cur[i].wrapping_add(((a + b) / 2) as u8);
                    }
                }
                4 => {
                    for i in 0..row_bytes {
                        let a = if i >= filter_bpp { cur[i - filter_bpp] as i16 } else { 0 };
                        let b = prev[i] as i16;
                        let c = if i >= filter_bpp { prev[i - filter_bpp] as i16 } else { 0 };
                        let p = a + b - c;
                        let pa = (p - a).abs();
                        let pb = (p - b).abs();
                        let pc = (p - c).abs();
                        let pred = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c };
                        cur[i] = cur[i].wrapping_add(pred as u8);
                    }
                }
                _ => return Err("png: invalid filter type".into()),
            }
            let out_row = (y0 + y * dy) * width;
            for x in 0..pw {
                let (r, g, b, a) = sample_pixel(&cur, x, depth, color, palette, trns)?;
                let at = (out_row + x0 + x * dx) * 4;
                out[at] = r;
                out[at + 1] = g;
                out[at + 2] = b;
                out[at + 3] = a;
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        offset += ph * (row_bytes + 1);
    }
    Ok(out)
}

fn raw_sample(row: &[u8], bit_index: usize, depth: u8) -> u32 {
    match depth {
        16 => {
            let byte = bit_index / 8;
            ((row[byte] as u32) << 8) | row[byte + 1] as u32
        }
        8 => row[bit_index / 8] as u32,
        4 => ((row[bit_index / 8] >> (4 - (bit_index % 8))) & 0x0f) as u32,
        2 => ((row[bit_index / 8] >> (6 - (bit_index % 8))) & 0x03) as u32,
        1 => ((row[bit_index / 8] >> (7 - (bit_index % 8))) & 0x01) as u32,
        _ => 0,
    }
}

fn scale_sample(value: u32, depth: u8) -> u8 {
    match depth {
        8 => value as u8,
        16 => (value >> 8) as u8,
        4 => (value * 17) as u8,
        2 => (value * 85) as u8,
        1 => (value * 255) as u8,
        _ => 0,
    }
}

fn sample_pixel(
    row: &[u8],
    x: usize,
    depth: u8,
    color: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
) -> Result<(u8, u8, u8, u8)> {
    let d = depth as usize;
    let channels = match color {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 1,
    };
    let bits = x * channels * d;
    let get = |channel: usize| raw_sample(row, bits + channel * d, depth);
    match color {
        0 => {
            let v = get(0);
            let g = scale_sample(v, depth);
            let a = if depth == 16 && trns.len() >= 2 {
                if v == u16::from_be_bytes([trns[0], trns[1]]) as u32 { 0 } else { 255 }
            } else if depth < 16 && trns.len() >= 2 && v == u16::from_be_bytes([trns[0], trns[1]]) as u32 {
                0
            } else {
                255
            };
            Ok((g, g, g, a))
        }
        2 => {
            let r = get(0);
            let g = get(1);
            let b = get(2);
            let a = if trns.len() >= 6 {
                let tr = u16::from_be_bytes([trns[0], trns[1]]) as u32;
                let tg = u16::from_be_bytes([trns[2], trns[3]]) as u32;
                let tb = u16::from_be_bytes([trns[4], trns[5]]) as u32;
                if r == tr && g == tg && b == tb { 0 } else { 255 }
            } else {
                255
            };
            Ok((scale_sample(r, depth), scale_sample(g, depth), scale_sample(b, depth), a))
        }
        3 => {
            let idx = get(0) as usize;
            let rgb = *palette.get(idx).ok_or("png: palette index out of range")?;
            let a = if idx < trns.len() { trns[idx] } else { 255 };
            Ok((rgb[0], rgb[1], rgb[2], a))
        }
        4 => {
            let g = scale_sample(get(0), depth);
            let a = scale_sample(get(1), depth);
            Ok((g, g, g, a))
        }
        6 => Ok((
            scale_sample(get(0), depth),
            scale_sample(get(1), depth),
            scale_sample(get(2), depth),
            scale_sample(get(3), depth),
        )),
        _ => Err("png: unsupported colour type".into()),
    }
}

/// Decode only the header dimensions.
pub fn image_size(data: &[u8]) -> Result<(usize, usize)> {
    if !is_png(data) || data.len() < 33 || &data[12..16] != b"IHDR" {
        return Err("png: bad signature".into());
    }
    let w = u32::from_be_bytes(data[16..20].try_into().unwrap()) as usize;
    let h = u32::from_be_bytes(data[20..24].try_into().unwrap()) as usize;
    if w == 0 || h == 0 {
        return Err("png: zero dimensions".into());
    }
    Ok((w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG file of the given size whose image data is `len` zeros.
    fn zeros(width: u32, height: u32, interlace: u8, len: usize) -> Vec<u8> {
        // Blocks that are stored, and then copies of 258 bytes, in fixed codes.
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8; 4], body: &[u8]| {
            out.extend((body.len() as u32).to_be_bytes());
            let data = [&kind[..], body].concat();
            out.extend(&data);
            out.extend(crc32(&data).to_be_bytes());
        };
        let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
        header.extend([8, 0, 0, 0, interlace]);
        chunk(b"IHDR", &header);
        chunk(b"IDAT", &crate::inflate::tests::zlib_zeros(len));
        chunk(b"IEND", b"");
        out
    }

    #[test]
    fn data_that_does_not_belong_to_the_picture_is_not_expanded() {
        for interlace in [0, 1] {
            // 12 rows of 13, or the passes of that: 172 bytes and 183.
            let image = decode(&zeros(13, 12, interlace, 50_000_000)).unwrap();
            assert_eq!((image.width, image.height, image.pixel(12, 11)), (13, 12, [0, 0, 0, 255]));
            assert!(decode(&zeros(13, 12, interlace, 160)).is_err());
            assert!(decode(&zeros(100_000, 100_000, interlace, 1000)).is_err());
            assert!(decode(&zeros(u32::MAX, u32::MAX, interlace, 1000)).is_err());
        }
    }
}
