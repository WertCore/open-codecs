//! GIF87a/GIF89a decoder: first frame (with transparency), full canvas.

use crate::{Image, Result};

pub fn is_gif(data: &[u8]) -> bool {
    data.len() >= 6 && (&data[..6] == b"GIF87a" || &data[..6] == b"GIF89a")
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn u8(&mut self) -> Result<u8> {
        let b = *self.data.get(self.pos).ok_or("gif: truncated")?;
        self.pos += 1;
        Ok(b)
    }
    fn u16(&mut self) -> Result<u16> {
        let a = self.u8()? as u16;
        let b = self.u8()? as u16;
        Ok(a | (b << 8))
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err("gif: truncated".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    /// Concatenate data sub-blocks until the zero terminator.
    fn sub_blocks(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        loop {
            let n = self.u8()? as usize;
            if n == 0 {
                return Ok(out);
            }
            out.extend_from_slice(self.bytes(n)?);
        }
    }
    fn skip_sub_blocks(&mut self) -> Result<()> {
        loop {
            let n = self.u8()? as usize;
            if n == 0 {
                return Ok(());
            }
            self.bytes(n)?;
        }
    }
}

/// Decode the first frame of an animated (or still) GIF.
pub fn decode(data: &[u8]) -> Result<Image> {
    if !is_gif(data) {
        return Err("gif: bad signature".into());
    }
    let mut r = Reader { data, pos: 6 };
    let width = r.u16()? as usize;
    let height = r.u16()? as usize;
    if width == 0 || height == 0 {
        return Err("gif: zero dimensions".into());
    }
    let area = crate::area(width, height)?;
    let packed = r.u8()?;
    let _bg = r.u8()?;
    let _aspect = r.u8()?;
    let mut global: Vec<[u8; 3]> = Vec::new();
    if packed & 0x80 != 0 {
        let n = 1usize << ((packed & 7) + 1);
        global = r.bytes(n * 3)?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    }
    let mut transparent: Option<u8> = None;
    let mut canvas = vec![[0u8, 0, 0, 0u8]; area];
    loop {
        let intro = r.u8()?;
        match intro {
            0x21 => {
                let label = r.u8()?;
                if label == 0xf9 {
                    let block = r.sub_blocks()?;
                    if block.len() >= 4 {
                        let flags = block[0];
                        transparent = if flags & 1 != 0 { Some(block[3]) } else { None };
                    }
                } else {
                    r.skip_sub_blocks()?;
                }
            }
            0x2c => {
                let left = r.u16()? as usize;
                let top = r.u16()? as usize;
                let fw = r.u16()? as usize;
                let fh = r.u16()? as usize;
                let flags = r.u8()?;
                let mut palette = global.clone();
                if flags & 0x80 != 0 {
                    let n = 1usize << ((flags & 7) + 1);
                    palette = r.bytes(n * 3)?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                }
                let interlaced = flags & 0x40 != 0;
                let min_code = r.u8()? as usize;
                if min_code > 11 {
                    return Err("gif: invalid LZW code size".into());
                }
                let lzw = r.sub_blocks()?;
                // It can be larger than the canvas, which shows a part of it.
                let indices = lzw_decode(&lzw, min_code, crate::area(fw, fh)?)?;
                if palette.is_empty() {
                    return Err("gif: frame has no colour table".into());
                }
                let mut rows = vec![0usize; fh];
                if interlaced {
                    let mut y = 0usize;
                    let starts = [0usize, 4, 2, 1];
                    let steps = [8usize, 8, 4, 2];
                    for p in 0..4 {
                        let mut row = starts[p];
                        while row < fh {
                            rows[y] = row;
                            y += 1;
                            row += steps[p];
                        }
                    }
                } else {
                    for (i, row) in rows.iter_mut().enumerate() {
                        *row = i;
                    }
                }
                // Pixels that are missing at the end stay as the canvas is.
                for (line, &gy) in indices.chunks(fw.max(1)).zip(&rows) {
                    for (x, &idx) in line.iter().enumerate() {
                        let dx = left + x;
                        let dy = top + gy;
                        if dx >= width || dy >= height {
                            continue;
                        }
                        if Some(idx) == transparent {
                            continue;
                        }
                        if let Some(rgb) = palette.get(idx as usize) {
                            canvas[dy * width + dx] = [rgb[0], rgb[1], rgb[2], 255];
                        }
                    }
                }
                break;
            }
            0x3b => return Err("gif: no image frame".into()),
            _ => return Err("gif: unexpected block".into()),
        }
    }
    let mut rgba = vec![0u8; width * height * 4];
    let mut has_alpha = false;
    for (i, px) in canvas.iter().enumerate() {
        rgba[i * 4..i * 4 + 4].copy_from_slice(px);
        if px[3] != 255 {
            has_alpha = true;
        }
    }
    Ok(Image { width, height, rgba, has_alpha })
}

fn lzw_decode(data: &[u8], min_code: usize, expected: usize) -> Result<Vec<u8>> {
    let clear = 1usize << min_code;
    let eoi = clear + 1;
    let mut prefix = vec![0u16; 4096];
    let mut suffix = vec![0u8; 4096];
    let mut first = vec![0u8; 4096];
    for i in 0..clear {
        suffix[i] = i as u8;
        first[i] = i as u8;
    }
    let mut next = eoi + 1;
    let mut code_size = min_code + 1;
    let mut bit_pos = 0usize;
    let total_bits = data.len() * 8;
    let mut out = Vec::new();
    let mut prev: Option<usize> = None;
    loop {
        if bit_pos + code_size > total_bits || out.len() == expected {
            break;
        }
        let mut code = 0usize;
        for i in 0..code_size {
            let bit = (data[(bit_pos + i) / 8] >> ((bit_pos + i) % 8)) & 1;
            code |= (bit as usize) << i;
        }
        bit_pos += code_size;
        if code == clear {
            next = eoi + 1;
            code_size = min_code + 1;
            prev = None;
            continue;
        }
        if code == eoi {
            break;
        }
        let mut stack: Vec<u8> = Vec::new();
        let mut cur = code;
        if cur >= next {
            // Only the entry that this very code makes can be named before it is
            // there; any other would lead to itself.
            let (Some(p), true) = (prev, cur == next && next < 4096) else {
                return Err("gif: bad LZW code".into());
            };
            stack.push(first[p]);
            cur = p;
        }
        while cur >= clear {
            if stack.len() > 4096 {
                return Err("gif: bad LZW table".into());
            }
            stack.push(suffix[cur]);
            cur = prefix[cur] as usize;
        }
        stack.push(suffix[cur]);
        stack.reverse();
        let first_byte = stack[0];
        for &b in &stack {
            if out.len() < expected {
                out.push(b);
            }
        }
        if let Some(p) = prev {
            if next < 4096 {
                prefix[next] = p as u16;
                suffix[next] = first_byte;
                first[next] = first[p];
                next += 1;
                if next == 1 << code_size && code_size < 12 {
                    code_size += 1;
                }
            }
        }
        prev = Some(code);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A canvas of 4 x 2 with a frame of the given size and LZW data: codes of
    /// three bits for the colours 0 to 3, a clear code (4) and an end code (5).
    fn file(width: u16, height: u16, codes: &[u8]) -> Vec<u8> {
        let mut out = b"GIF89a\x04\0\x02\0\x81\0\0".to_vec();
        out.extend([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);
        out.extend([0x2c, 0, 0, 0, 0]);
        out.extend(width.to_le_bytes());
        out.extend(height.to_le_bytes());
        out.extend([0, 2]);
        // A clear code before each keeps the codes at three bits.
        let bits: Vec<bool> =
            codes.iter().flat_map(|&code| [4, code]).flat_map(|code| (0..3).map(move |b| code >> b & 1 == 1)).collect();
        let data: Vec<u8> = bits.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit as u8)).collect();
        out.push(data.len() as u8);
        out.extend(data);
        out.extend([0, 0x3b]);
        out
    }

    #[test]
    fn a_frame_can_differ_from_the_canvas() {
        let image = decode(&file(4, 2, &[0, 1, 2, 3, 3, 2, 1, 0, 5])).unwrap();
        assert_eq!((image.pixel(1, 0), image.pixel(0, 1), image.has_alpha), ([2, 2, 2, 255], [4, 4, 4, 255], false));
        // Wider and higher than the canvas: what is outside is not shown.
        let image = decode(&file(5, 3, &[0, 1, 2, 3, 3, 2, 1, 0, 0, 0, 5])).unwrap();
        assert_eq!((image.width, image.height, image.pixel(0, 1)), (4, 2, [3, 3, 3, 255]));
        // Data that ends early leaves the rest of the canvas as it is.
        let image = decode(&file(4, 2, &[1, 1, 5])).unwrap();
        assert_eq!((image.pixel(1, 0), image.pixel(2, 0)), ([2, 2, 2, 255], [0; 4]));
    }

    #[test]
    fn codes_that_do_not_exist_are_refused() {
        // 6 is the first entry of the table, and is not there before two codes.
        assert!(decode(&file(4, 2, &[6, 5])).is_err());
        // Without clear codes: 4 (clear), 1, then 7 while the table ends at 6.
        let raw = |codes: &[(u32, u32)]| {
            let mut out = file(8, 8, &[]);
            out.truncate(out.len() - 3);
            let bits: Vec<bool> =
                codes.iter().flat_map(|&(code, len)| (0..len).map(move |b| code >> b & 1 == 1)).collect();
            let data: Vec<u8> = bits.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit as u8)).collect();
            out.push(data.len() as u8);
            out.extend(data);
            out.extend([0, 0x3b]);
            out
        };
        assert!(decode(&raw(&[(4, 3), (1, 3), (6, 3), (5, 3)])).is_ok());
        assert!(decode(&raw(&[(4, 3), (1, 3), (7, 3), (7, 3), (7, 4)])).is_err());
    }

    #[test]
    fn a_huge_frame_in_a_small_file_is_refused() {
        assert!(decode(&file(65535, 65535, &[0, 1, 5])).is_err());
        let mut canvas = file(4, 2, &[0, 5]);
        canvas[6..10].fill(0xFF);
        assert!(decode(&canvas).is_err());
        // One that is large, but possible, takes only what its data has.
        let image = decode(&file(16384, 16384, &[2, 5])).unwrap();
        assert_eq!((image.width, image.pixel(0, 0)), (4, [3, 3, 3, 255]));
    }
}
