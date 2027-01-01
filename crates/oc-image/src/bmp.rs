//! BMP decoder: uncompressed 1/4/8/16/24/32-bit, top-down or bottom-up,
//! BITFIELDS masks.

use crate::{Image, Result};

pub fn is_bmp(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == b'B' && data[1] == b'M'
}

fn mask_shift(mask: u32) -> (u32, u32) {
    if mask == 0 {
        return (0, 0);
    }
    let shift = mask.trailing_zeros();
    let max = mask >> shift;
    (shift, max)
}

fn masked(value: u32, mask: u32) -> u8 {
    let (shift, max) = mask_shift(mask);
    if max == 0 {
        return 0;
    }
    let v = (value & mask) >> shift;
    ((v * 255 + max / 2) / max) as u8
}

pub fn decode(data: &[u8]) -> Result<Image> {
    if !is_bmp(data) || data.len() < 26 {
        return Err("bmp: bad signature".into());
    }
    let offset = u32::from_le_bytes(data[10..14].try_into().unwrap()) as usize;
    let dib = u32::from_le_bytes(data[14..18].try_into().unwrap()) as usize;
    if dib < 12 || 14 + dib > data.len() {
        return Err("bmp: bad header".into());
    }
    let (width, height, bpp, compression) = if dib == 12 {
        let w = u16::from_le_bytes(data[18..20].try_into().unwrap()) as i32;
        let h = u16::from_le_bytes(data[20..22].try_into().unwrap()) as i32;
        let bpp = u16::from_le_bytes(data[24..26].try_into().unwrap()) as u32;
        (w, h, bpp, 0u32)
    } else {
        if dib < 40 {
            return Err("bmp: unsupported header".into());
        }
        let w = i32::from_le_bytes(data[18..22].try_into().unwrap());
        let h = i32::from_le_bytes(data[22..26].try_into().unwrap());
        let bpp = u16::from_le_bytes(data[28..30].try_into().unwrap()) as u32;
        let compression = u32::from_le_bytes(data[30..34].try_into().unwrap());
        (w, h, bpp, compression)
    };
    let top_down = height < 0;
    let width = width.unsigned_abs() as usize;
    let height = height.unsigned_abs() as usize;
    if width == 0 || height == 0 || width > 65536 || height > 65536 {
        return Err("bmp: invalid dimensions".into());
    }
    crate::area(width, height)?;
    let mut masks_off = 14 + 40;
    let (mut rmask, mut gmask, mut bmask, mut amask) = (0u32, 0u32, 0u32, 0u32);
    if compression == 3 {
        if dib >= 52 {
            rmask = u32::from_le_bytes(data[54..58].try_into().unwrap());
            gmask = u32::from_le_bytes(data[58..62].try_into().unwrap());
            bmask = u32::from_le_bytes(data[62..66].try_into().unwrap());
            if dib >= 56 {
                amask = u32::from_le_bytes(data[66..70].try_into().unwrap());
            }
        } else if 14 + dib + 12 <= data.len() {
            rmask = u32::from_le_bytes(data[14 + dib..18 + dib].try_into().unwrap());
            gmask = u32::from_le_bytes(data[18 + dib..22 + dib].try_into().unwrap());
            bmask = u32::from_le_bytes(data[22 + dib..26 + dib].try_into().unwrap());
            masks_off = 14 + dib + 12;
        }
    } else if compression != 0 && !(compression == 1 && bpp == 8) && !(compression == 2 && bpp == 4) {
        return Err(format!("bmp: unsupported compression {compression}").into());
    }
    let alpha_is_mask = compression == 3 || compression == 6;
    if alpha_is_mask && amask == 0 {
        amask = if bpp == 32 { 0 } else { 0 };
    }
    let mut palette: Vec<[u8; 3]> = Vec::new();
    if bpp <= 8 {
        let pal_off = if dib == 12 { 14 + 12 } else { 14 + dib };
        let count = if dib >= 40 {
            let used = u32::from_le_bytes(data[46..50].try_into().unwrap()) as usize;
            if used > 0 { used } else { 1usize << bpp }
        } else {
            1usize << bpp
        };
        let palette_entry_size = if dib >= 40 { 4usize } else { 3 };
        // A pixel cannot name more than that.
        for i in 0..count.min(256) {
            let at = pal_off + i * palette_entry_size;
            if at + 3 > data.len() {
                break;
            }
            palette.push([data[at + 2], data[at + 1], data[at]]);
        }
    }
    let _ = masks_off;
    let row_bytes = ((width * bpp as usize + 31) / 32) * 4;
    let stride = match compression {
        1 | 2 => {
            // RLE8 / RLE4: decode indices into a byte canvas.
            let mut idx = vec![0u8; width * height];
            let mut p = offset.min(data.len());
            let mut x = 0usize;
            let mut y = 0usize;
            let mut done = false;
            while p + 1 < data.len() && !done {
                let a = data[p] as usize;
                let b = data[p + 1] as usize;
                p += 2;
                if a > 0 {
                    if compression == 1 {
                        for _ in 0..a {
                            if x < width && y < height {
                                idx[(height - 1 - y) * width + x] = b as u8;
                            }
                            x += 1;
                        }
                    } else {
                        let hi = (b >> 4) as u8;
                        let lo = (b & 0xf) as u8;
                        for i in 0..a {
                            let v = if i % 2 == 0 { hi } else { lo };
                            if x < width && y < height {
                                idx[(height - 1 - y) * width + x] = v;
                            }
                            x += 1;
                        }
                    }
                } else if b == 0 {
                    x = 0;
                    y += 1;
                } else if b == 1 {
                    done = true;
                } else if b == 2 {
                    if p + 1 >= data.len() {
                        break;
                    }
                    x += data[p] as usize;
                    y += data[p + 1] as usize;
                    p += 2;
                } else {
                    let count = b;
                    if p + count > data.len() {
                        break;
                    }
                    for i in 0..count {
                        let v = if compression == 1 {
                            data[p + i]
                        } else if i % 2 == 0 {
                            data[p + i / 2] >> 4
                        } else {
                            data[p + i / 2] & 0xf
                        };
                        if x < width && y < height {
                            idx[(height - 1 - y) * width + x] = v;
                        }
                        x += 1;
                    }
                    p += count;
                    if count % 2 == 1 {
                        p += 1;
                    }
                    if p + 1 <= data.len() && count > 0 {
                        p = (p + 1) & !1;
                    }
                }
            }
            let mut rgba = vec![0u8; width * height * 4];
            for (i, &v) in idx.iter().enumerate() {
                let rgb = palette.get(v as usize).copied().unwrap_or([0, 0, 0]);
                rgba[i * 4..i * 4 + 3].copy_from_slice(&rgb);
                rgba[i * 4 + 3] = 255;
            }
            return Ok(Image { width, height, rgba, has_alpha: false });
        }
        _ => row_bytes,
    };
    if offset + stride * height > data.len() {
        return Err("bmp: pixel data truncated".into());
    }
    let mut rgba = vec![0u8; width * height * 4];
    let mut has_alpha = false;
    for y in 0..height {
        let src_row = if top_down { y } else { height - 1 - y };
        let row = &data[offset + src_row * stride..offset + src_row * stride + stride];
        for x in 0..width {
            let (r, g, b, a) = match bpp {
                1 => {
                    let v = ((row[x / 8] >> (7 - x % 8)) & 1) as usize;
                    let rgb = palette.get(v).copied().unwrap_or([0, 0, 0]);
                    (rgb[0], rgb[1], rgb[2], 255)
                }
                4 => {
                    let byte = row[x / 2];
                    let v = if x % 2 == 0 { byte >> 4 } else { byte & 0xf } as usize;
                    let rgb = palette.get(v).copied().unwrap_or([0, 0, 0]);
                    (rgb[0], rgb[1], rgb[2], 255)
                }
                8 => {
                    let v = row[x] as usize;
                    let rgb = palette.get(v).copied().unwrap_or([0, 0, 0]);
                    (rgb[0], rgb[1], rgb[2], 255)
                }
                16 => {
                    let v = u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]) as u32;
                    if compression == 3 {
                        (masked(v, rmask), masked(v, gmask), masked(v, bmask), if amask != 0 { masked(v, amask) } else { 255 })
                    } else {
                        (((v >> 10) & 31) as u8 * 255 / 31, ((v >> 5) & 31) as u8 * 255 / 31, (v & 31) as u8 * 255 / 31, 255)
                    }
                }
                24 => (row[x * 3 + 2], row[x * 3 + 1], row[x * 3], 255),
                32 => {
                    let v = u32::from_le_bytes(row[x * 4..x * 4 + 4].try_into().unwrap());
                    if compression == 3 && amask != 0 {
                        (masked(v, rmask), masked(v, gmask), masked(v, bmask), masked(v, amask))
                    } else if compression == 3 {
                        (masked(v, rmask), masked(v, gmask), masked(v, bmask), 255)
                    } else {
                        (row[x * 4 + 2], row[x * 4 + 1], row[x * 4], if alpha_is_mask { row[x * 4 + 3] } else { 255 })
                    }
                }
                _ => return Err(format!("bmp: unsupported bit depth {bpp}").into()),
            };
            let at = (y * width + x) * 4;
            rgba[at] = r;
            rgba[at + 1] = g;
            rgba[at + 2] = b;
            rgba[at + 3] = a;
            if a != 255 {
                has_alpha = true;
            }
        }
    }
    Ok(Image { width, height, rgba, has_alpha })
}
