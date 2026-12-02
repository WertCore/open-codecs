//! Sample adaptive offset (H.265 7.3.8.3 and 8.7.3).
//!
//! The syntax is read per coding tree block before its quadtree, and the
//! offsets are applied to the deblocked picture afterwards. Filtering always
//! reads the picture as it was before any offset was added, so a copy of the
//! deblocked planes is kept as the input.

use crate::picture::Picture;

/// Sample adaptive offset parameters of one coding tree block.
#[derive(Clone, Copy, Default)]
pub struct SaoInfo {
    /// Offset type of each component, two bits per component.
    /// 0 disables the offset, 1 selects band offset, 2 edge offset.
    pub type_idx: u8,
    /// Edge offset class of each component, two bits per component.
    pub eo_class: u8,
    /// Offsets of the four classes of each component.
    pub offsets: [[i32; 4]; 3],
    /// First band of the band offset of each component.
    pub band_position: [u8; 3],
}

impl SaoInfo {
    pub fn offset_type(&self, c: usize) -> u8 {
        (self.type_idx >> (2 * c)) & 3
    }

    pub fn set_offset_type(&mut self, c: usize, value: u8) {
        let shift = 2 * c;
        self.type_idx = (self.type_idx & !(3 << shift)) | ((value & 3) << shift);
    }

    pub fn edge_class(&self, c: usize) -> u8 {
        (self.eo_class >> (2 * c)) & 3
    }

    pub fn set_edge_class(&mut self, c: usize, value: u8) {
        let shift = 2 * c;
        self.eo_class = (self.eo_class & !(3 << shift)) | ((value & 3) << shift);
    }
}

/// Applies the sample adaptive offset to every coding tree block of a picture.
///
/// `infos` holds one entry per coding tree block in raster scan order, and
/// `log2_ctb` is the size of a coding tree block in luma samples.
#[allow(clippy::too_many_arguments)]
pub fn apply(
    pic: &mut Picture,
    infos: &[SaoInfo],
    log2_ctb: u32,
    sao_luma: bool,
    sao_chroma: bool,
    filter_across_slices: bool,
) {
    let ctb = 1usize << log2_ctb;
    let width = pic.width;
    let height = pic.height;
    let wctb = (width + ctb - 1) / ctb;
    let hctb = (height + ctb - 1) / ctb;
    let bit_depth = pic.bit_depth;
    let max = (1i32 << bit_depth) - 1;
    let bypass = pic.info.bypass.clone();
    let slice_id = pic.info.slice_id.clone();
    let width4 = pic.info.width4;
    let bypass_at = |x: usize, y: usize| -> bool {
        bypass[(y / 4) * width4 + x / 4] != 0
    };
    // Input of the filter: the picture as it stands after deblocking.
    let input = [pic.y.clone(), pic.u.clone(), pic.v.clone()];
    for c in 0..3 {
        if (c == 0 && !sao_luma) || (c > 0 && !sao_chroma) {
            continue;
        }
        let sub = if c == 0 { 0 } else { 1 };
        let (pw, ph) = (pic.plane(c).width, pic.plane(c).height);
        let cs = ctb >> sub;
        let source = &input[c];
        let dst = pic.plane_mut(c);
        for addr in 0..(wctb * hctb).min(infos.len()) {
            let info = infos[addr];
            let ty = info.offset_type(c);
            if ty == 0 {
                continue;
            }
            let x0 = (addr % wctb) * cs;
            let y0 = (addr / wctb) * cs;
            if x0 >= pw || y0 >= ph {
                continue;
            }
            let cw = cs.min(pw - x0);
            let ch = cs.min(ph - y0);
            if ty == 2 {
                // Edge offset compares the sample with two neighbours.
                let (h, v): ([isize; 2], [isize; 2]) = match info.edge_class(c) {
                    0 => ([-1, 1], [0, 0]),
                    1 => ([0, 0], [-1, 1]),
                    2 => ([-1, 1], [-1, 1]),
                    _ => ([1, -1], [-1, 1]),
                };
                let table = [
                    info.offsets[c][0],
                    info.offsets[c][1],
                    0,
                    info.offsets[c][2],
                    info.offsets[c][3],
                ];
                for j in 0..ch {
                    for i in 0..cw {
                        let (x, y) = (x0 + i, y0 + j);
                        if bypass_at(x << sub, y << sub) {
                            continue;
                        }
                        let mut outside = false;
                        let luma_id = slice_id[((y << sub) / 4) * width4 + ((x << sub) / 4)];
                        for k in 0..2 {
                            let xs = x as isize + h[k];
                            let ys = y as isize + v[k];
                            if xs < 0 || ys < 0 || xs >= pw as isize || ys >= ph as isize {
                                outside = true;
                                break;
                            }
                            // SAO edge offsets may not use a neighbour from a
                            // different slice when cross slice filtering is
                            // disabled (H.265 8.7.3, edge classification).
                            if !filter_across_slices {
                                let nx = (xs as usize) << sub;
                                let ny = (ys as usize) << sub;
                                if slice_id[(ny / 4) * width4 + (nx / 4)] != luma_id {
                                    outside = true;
                                    break;
                                }
                            }
                        }
                        if outside {
                            continue;
                        }
                        let p = source.get(x, y) as i32;
                        let a = source.get((x as isize + h[0]) as usize, (y as isize + v[0]) as usize) as i32;
                        let b = source.get((x as isize + h[1]) as usize, (y as isize + v[1]) as usize) as i32;
                        let off = table[(sign(p - a) + sign(p - b) + 2) as usize];
                        if off != 0 {
                            dst.set(x, y, (p + off).clamp(0, max) as u16);
                        }
                    }
                }
            } else {
                // Band offset shifts samples that fall into four bands.
                let shift = bit_depth.saturating_sub(5);
                let first = info.band_position[c] as usize;
                let mut band_table = [0i32; 32];
                for k in 0..4 {
                    band_table[(k + first) & 31] = k as i32 + 1;
                }
                for j in 0..ch {
                    for i in 0..cw {
                        let (x, y) = (x0 + i, y0 + j);
                        if bypass_at(x << sub, y << sub) {
                            continue;
                        }
                        let p = source.get(x, y) as i32;
                        let band = band_table[(p >> shift).min(31) as usize];
                        if band > 0 {
                            let off = info.offsets[c][(band - 1) as usize];
                            dst.set(x, y, (p + off).clamp(0, max) as u16);
                        }
                    }
                }
            }
        }
    }
}

fn sign(v: i32) -> i32 {
    if v < 0 {
        -1
    } else if v > 0 {
        1
    } else {
        0
    }
}