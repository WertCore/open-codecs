//! Picture storage.

/// One 8-bit image plane.
#[derive(Clone, Debug)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// A read-only view of a plane: `data` may hold only the first rows
/// (those already final), while `width` and `height` are the plane's.
#[derive(Clone, Copy, Debug)]
pub struct PlaneRef<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
}

impl Plane {
    pub fn view(&self) -> PlaneRef<'_> {
        PlaneRef {
            data: &self.data,
            width: self.width,
            height: self.height,
        }
    }

    pub fn new(width: usize, height: usize) -> Plane {
        Plane {
            width,
            height,
            data: vec![0; width * height],
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: u8) {
        self.data[y * self.width + x] = v;
    }

    #[inline]
    pub fn get_clamped(&self, x: isize, y: isize) -> u8 {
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
    /// Decoder-unique identity (reference-picture comparisons).
    pub id: i32,
    /// Per-MB metadata (filled when the picture completes; needed for
    /// collocated motion in direct prediction).
    pub mb_infos: Vec<crate::mbinfo::MbInfo>,
}

impl Picture {
    pub fn new(
        width: usize,
        height: usize,
        visible_width: usize,
        visible_height: usize,
        bit_depth: u32,
        chroma_format_idc: u32,
    ) -> Picture {
        let (sub_w, sub_h) = Self::subsampling(chroma_format_idc);
        let (cw, ch) = if chroma_format_idc == 0 {
            (0, 0)
        } else {
            (width.div_ceil(sub_w), height.div_ceil(sub_h))
        };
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
            id: -1,
            mb_infos: Vec::new(),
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
