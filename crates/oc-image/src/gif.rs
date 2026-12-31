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
    if width * height > crate::MAX_PIXELS {
        return Err("gif: picture is too large".into());
    }
    let packed = r.u8()?;
    let _bg = r.u8()?;
    let _aspect = r.u8()?;
    let mut global: Vec<[u8; 3]> = Vec::new();
    if packed & 0x80 != 0 {
        let n = 1usize << ((packed & 7) + 1);
        global = r.bytes(n * 3)?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    }
    let mut transparent: Option<u8> = None;
    let mut canvas = vec![[0u8, 0, 0, 0u8]; width * height];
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
                let indices = lzw_decode(&lzw, min_code, fw * fh)?;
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
                for (sy, &gy) in rows.iter().enumerate() {
                    for x in 0..fw {
                        let idx = indices[sy * fw + x];
                        let dx = left + x;
                        let dy = top + gy;
                        if dx >= width || dy >= height {
                            continue;
                        }
                        if Some(idx as u8) == transparent {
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
    let mut out = Vec::with_capacity(expected.min(1 << 24));
    let mut prev: Option<usize> = None;
    loop {
        if bit_pos + code_size > total_bits {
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
            let Some(p) = prev else {
                return Err("gif: bad LZW code".into());
            };
            stack.push(first[p]);
            cur = p;
        }
        while cur >= clear {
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
    out.resize(expected, 0);
    Ok(out)
}
