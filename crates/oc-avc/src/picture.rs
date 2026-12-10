//! Picture storage.

/// One image plane. Samples are kept in 16-bit words so 8-bit streams
/// share the representation used elsewhere in the workspace; only the
/// low bits are used for 8-bit content.
#[derive(Clone, Debug)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u16>,
}

impl Plane {
    pub fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0; width * height] }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u16 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: u16) {
        self.data[y * self.width + x] = v;
    }

    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> u16 {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.get(x, y)
    }
}

/// A fully decoded picture.
#[derive(Clone, Debug)]
pub struct Picture {
    /// Coded size (rounded up to macroblocks).
    pub width: usize,
    pub height: usize,
    /// Visible size (after SPS cropping).
    pub visible_width: usize,
    pub visible_height: usize,
    pub crop_left: usize,
    pub crop_top: usize,
    pub bit_depth: u32,
    /// SPS chroma_format_idc: 0 mono, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub chroma_format_idc: u32,
    pub sub_w: usize,
    pub sub_h: usize,
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
    pub poc: i32,
    /// Per-MB metadata (filled when the picture completes; needed for
    /// collocated motion derivation in direct prediction).
    pub mb_infos: Vec<crate::mbinfo::MbInfo>,
    /// POCs of this picture's reference lists (for temporal direct).
    pub ref_poc_l0: Vec<i32>,
    pub ref_poc_l1: Vec<i32>,
}

impl Picture {
    pub fn new(width: usize, height: usize, visible_width: usize, visible_height: usize, bit_depth: u32, chroma_format_idc: u32) -> Picture {
        let (sub_w, sub_h) = Self::subsampling(chroma_format_idc);
        let cw = width.div_ceil(sub_w);
        let ch = height.div_ceil(sub_h);
        Picture {
            width,
            height,
            visible_width,
            visible_height,
            crop_left: 0,
            crop_top: 0,
            bit_depth,
            chroma_format_idc,
            sub_w,
            sub_h,
            y: Plane::new(width, height),
            u: Plane::new(cw, ch),
            v: Plane::new(cw, ch),
            poc: 0,
            mb_infos: Vec::new(),
            ref_poc_l0: Vec::new(),
            ref_poc_l1: Vec::new(),
        }
    }

    pub fn plane(&self, c: usize) -> &Plane {
        match c {
            0 => &self.y,
            1 => &self.u,
            _ => &self.v,
        }
    }

    pub fn plane_mut(&mut self, c: usize) -> &mut Plane {
        match c {
            0 => &mut self.y,
            1 => &mut self.u,
            _ => &mut self.v,
        }
    }

    pub fn subsampling(chroma_format_idc: u32) -> (usize, usize) {
        match chroma_format_idc {
            0 => (1, 1),
            2 => (2, 1),
            3 => (1, 1),
            _ => (2, 2),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_plane_sizes() {
        let p = Picture::new(16, 16, 16, 16, 8, 1);
        assert_eq!((p.u.width, p.u.height), (8, 8));
        let p = Picture::new(16, 16, 16, 16, 8, 3);
        assert_eq!((p.u.width, p.u.height), (16, 16));
    }
}
