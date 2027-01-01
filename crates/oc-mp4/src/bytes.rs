//! Big-endian byte reader and ISO BMFF box helpers.

use std::io;

pub type Result<T> = io::Result<T>;

pub fn err(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub fn fourcc(t: &[u8; 4]) -> String {
    t.iter()
        .map(|&b| {
            if (0x20..0x7f).contains(&b) {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

pub fn parse_fourcc(s: &str) -> [u8; 4] {
    let src = s.as_bytes();
    let mut out = [b' '; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        if i < src.len() {
            *slot = src[i];
        }
    }
    out
}

pub struct Buf<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Buf<'a> {
    pub fn new(d: &'a [u8]) -> Self {
        Buf { d, p: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.d.len().saturating_sub(self.p)
    }

    pub fn u8(&mut self) -> Result<u8> {
        if self.remaining() < 1 {
            return Err(err("unexpected end of box"));
        }
        let v = self.d[self.p];
        self.p += 1;
        Ok(v)
    }

    pub fn u16(&mut self) -> Result<u16> {
        if self.remaining() < 2 {
            return Err(err("unexpected end of box"));
        }
        let v = u16::from_be_bytes([self.d[self.p], self.d[self.p + 1]]);
        self.p += 2;
        Ok(v)
    }

    pub fn u24(&mut self) -> Result<u32> {
        if self.remaining() < 3 {
            return Err(err("unexpected end of box"));
        }
        let v = ((self.d[self.p] as u32) << 16)
            | ((self.d[self.p + 1] as u32) << 8)
            | self.d[self.p + 2] as u32;
        self.p += 3;
        Ok(v)
    }

    pub fn u32(&mut self) -> Result<u32> {
        if self.remaining() < 4 {
            return Err(err("unexpected end of box"));
        }
        let v = u32::from_be_bytes([
            self.d[self.p],
            self.d[self.p + 1],
            self.d[self.p + 2],
            self.d[self.p + 3],
        ]);
        self.p += 4;
        Ok(v)
    }

    pub fn u64(&mut self) -> Result<u64> {
        let hi = self.u32()? as u64;
        let lo = self.u32()? as u64;
        Ok((hi << 32) | lo)
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        if self.remaining() < n {
            return Err(err("unexpected end of box"));
        }
        self.p += n;
        Ok(())
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(err("unexpected end of box"));
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }

    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.d[self.p..];
        self.p = self.d.len();
        s
    }

    pub fn full_box(&mut self) -> Result<(u8, u32)> {
        let v = self.u8()?;
        let flags = self.u24()?;
        Ok((v, flags))
    }

    pub fn cstring(&mut self, len: usize) -> Result<String> {
        let bytes = self.take(len)?;
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(len);
        Ok(String::from_utf8_lossy(&bytes[..end]).to_string())
    }

    pub fn fourcc(&mut self) -> Result<[u8; 4]> {
        let b = self.take(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }
}

/// Iterates the child boxes contained in data, returning (type, payload).
pub fn child_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 8 <= data.len() {
        let size = u32::from_be_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as u64;
        let (size, header) = match size {
            0 => ((data.len() - p) as u64, 8usize),
            1 => {
                if p + 16 > data.len() {
                    break;
                }
                let mut s = 0u64;
                for k in 0..8 {
                    s = (s << 8) | data[p + 8 + k] as u64;
                }
                (s, 16usize)
            }
            s => (s, 8usize),
        };
        // A child ends within its parent. Compared before it becomes a `usize`,
        // which has 32 bits on some targets.
        if size < header as u64 || size > (data.len() - p) as u64 {
            break;
        }
        let start = p + header;
        let end = p + size as usize;
        let typ = [data[p + 4], data[p + 5], data[p + 6], data[p + 7]];
        out.push((typ, &data[start..end]));
        p += size as usize;
    }
    out
}

pub fn find_child<'a>(data: &'a [u8], name: &str) -> Option<&'a [u8]> {
    let want = parse_fourcc(name);
    child_boxes(data)
        .into_iter()
        .find(|(t, _)| *t == want)
        .map(|(_, payload)| payload)
}

pub fn find_children<'a>(data: &'a [u8], name: &str) -> Vec<&'a [u8]> {
    let want = parse_fourcc(name);
    child_boxes(data)
        .into_iter()
        .filter(|(t, _)| *t == want)
        .map(|(_, payload)| payload)
        .collect()
}
