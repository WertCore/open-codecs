//! Sample reconstruction (H.264 8.3, 8.4.2, 8.5): prediction written
//! straight into the frame, with the residual added on top.

use crate::error::{Error, Result};
use crate::inter::{self, Combine, Weight};
use crate::intra::{self, Avail};
use crate::mbinfo::{flag, quad_of, MbInfo, Mv, ZORDER_TO_RASTER};
use crate::slice::{cell_of, Kind, Pred, Shape, SliceDecoder};
use crate::transform;
use crate::versions::versions;

/// How to combine the predictions from the two lists (8.4.2.3), or to weigh
/// the only one, for each component.
type Ops = [Combine; 3];

impl SliceDecoder<'_> {
    pub(crate) fn recon_pcm(&mut self) {
        let (mb_x, mb_y) = (self.mb_x, self.mb_y);
        let width = self.width_mbs * 16;
        let u = self.cur.frame.unpublished();
        let at = (mb_y * 16 - u.luma_line) * width + mb_x * 16;
        for (y, row) in self.mb.pcm[..256].chunks_exact(16).enumerate() {
            u.y[at + y * width..][..16].copy_from_slice(row);
        }
        if self.chroma {
            let width = width / 2;
            let at = (mb_y * 8 - u.chroma_line) * width + mb_x * 8;
            for (plane, pcm) in u.c.into_iter().zip(self.mb.pcm[256..].chunks_exact(64)) {
                for (y, row) in pcm.chunks_exact(8).enumerate() {
                    plane[at + y * width..][..8].copy_from_slice(row);
                }
            }
        }
        // I_PCM is an intra macroblock to motion prediction.
        self.mb.motion = crate::mbinfo::Motion::INTRA;
        self.store_motion();
    }

    // ------------------------------------------------------------------
    // Intra
    // ------------------------------------------------------------------

    versions! {
        pub(crate) fn recon_intra / recon_intra_as(&mut self, info: &MbInfo) -> Result<()>
    }

    #[inline(always)]
    fn recon_intra_as<const AVX2: bool>(&mut self, info: &MbInfo) -> Result<()> {
        self.mb.motion = crate::mbinfo::Motion::INTRA;
        self.store_motion();
        // Neighbours whose samples intra prediction may use (8.3.1.2).
        let constrained = self.pps.constrained_intra_pred_flag;
        let usable = |f: u16| f != 0 && (!constrained || f & flag::INTRA != 0);
        let nb = &self.nb;
        let [a, b, c, d] = [nb.flags_a, nb.flags_b, nb.flags_c, nb.flags_d].map(usable);
        let whole = Avail {
            left: a,
            top: b,
            top_left: d,
            top_right: c,
        };
        let (mb_x, mb_y) = (self.mb_x, self.mb_y);
        let stride = self.width_mbs * 16;
        let u = self.cur.frame.unpublished();
        let origin = (mb_y * 16 - u.luma_line) * stride + mb_x * 16;
        let mb = &mut *self.mb;
        match mb.kind {
            Kind::I4x4 => {
                // Blocks whose above right neighbour is decoded before them;
                // the others in the macroblock have to do without.
                const TOP_RIGHT: u16 = 0b0101_0111_0101_0000;
                for (z, b4) in ZORDER_TO_RASTER.into_iter().enumerate() {
                    let (x, y) = (b4 % 4, b4 / 4);
                    let avail = Avail {
                        left: x > 0 || a,
                        top: y > 0 || b,
                        top_left: match (x, y) {
                            (0, 0) => d,
                            (0, _) => a,
                            (_, 0) => b,
                            _ => true,
                        },
                        top_right: match (x, y) {
                            (3, 0) => c,
                            (_, 0) => b,
                            _ => TOP_RIGHT >> b4 & 1 != 0,
                        },
                    };
                    let at = origin + 4 * (y * stride + x);
                    let mode = mb.modes[cell_of(b4)] as u8;
                    intra::pred4x4(u.y, at, stride, mode, avail);
                    if mb.coded >> b4 & 1 != 0 {
                        let coeffs = &mut mb.luma[16 * z..][..16];
                        add_4x4(coeffs, mb.dc_only >> b4 & 1 != 0, u.y, at, stride);
                    }
                }
            }
            Kind::I8x8 => {
                for q in 0..4 {
                    let (x, y) = (q % 2, q / 2);
                    let avail = Avail {
                        left: x > 0 || a,
                        top: y > 0 || b,
                        top_left: [d, b, a, true][q],
                        top_right: [b, c, true, false][q],
                    };
                    let at = origin + 8 * (y * stride + x);
                    let mode = mb.modes[cell_of(ZORDER_TO_RASTER[4 * q])] as u8;
                    intra::pred8x8(u.y, at, stride, mode, avail);
                    add_8x8(&mut mb.luma, mb.coded, mb.dc_only, q, u.y, at, stride);
                }
            }
            Kind::I16 { mode } => intra::pred16x16(u.y, origin, stride, mode, whole),
            _ => {}
        }
        if self.chroma {
            let stride = stride / 2;
            let at = (mb_y * 8 - u.chroma_line) * stride + mb_x * 8;
            for plane in u.c {
                intra::pred_chroma(plane, at, stride, info.chroma_pred_mode, whole);
            }
        }
        if info.is(flag::INTRA16) {
            self.residual_luma(info, true);
        }
        self.residual_chroma(info);
        Ok(())
    }

    // ------------------------------------------------------------------
    // Residual
    // ------------------------------------------------------------------

    versions! {
        /// Luma residual for Intra_16x16 (with DC) and inter macroblocks.
        pub(crate) fn residual_luma / residual_luma_as(&mut self, info: &MbInfo, intra16: bool)
    }

    #[inline(always)]
    fn residual_luma_as<const AVX2: bool>(&mut self, info: &MbInfo, intra16: bool) {
        let mb = &mut *self.mb;
        let coded = mb.coded & 0xffff;
        if coded == 0 && (!intra16 || info.cbf_dc & 1 == 0 && self.pps.entropy_coding_mode_flag) {
            return;
        }
        let stride = self.width_mbs * 16;
        let u = self.cur.frame.unpublished();
        let origin = (self.mb_y * 16 - u.luma_line) * stride + self.mb_x * 16;
        if intra16 {
            let qp = self.qp;
            transform::luma_dc_16x16(&mut mb.dc, self.ls.ls4[0][qp as usize % 6][0], qp);
            for (z, b) in ZORDER_TO_RASTER.into_iter().enumerate() {
                let at = origin + 4 * (b / 4 * stride + b % 4);
                let dc = mb.dc[b] as i16;
                if coded >> b & 1 != 0 {
                    let coeffs = &mut mb.luma[16 * z..][..16];
                    coeffs[0] = dc;
                    add_4x4(coeffs, false, u.y, at, stride);
                } else if dc != 0 {
                    transform::dc_add(dc, u.y, at, stride, 4);
                }
            }
        } else if info.is(flag::TRANSFORM8) {
            for q in 0..4 {
                let at = origin + 8 * (q / 2 * stride + q % 2);
                add_8x8(&mut mb.luma, coded, mb.dc_only, q, u.y, at, stride);
            }
        } else {
            for (z, b) in ZORDER_TO_RASTER.into_iter().enumerate() {
                if coded >> b & 1 != 0 {
                    let at = origin + 4 * (b / 4 * stride + b % 4);
                    let coeffs = &mut mb.luma[16 * z..][..16];
                    add_4x4(coeffs, mb.dc_only >> b & 1 != 0, u.y, at, stride);
                }
            }
        }
    }

    versions! {
        pub(crate) fn residual_chroma / residual_chroma_as(&mut self, info: &MbInfo)
    }

    #[inline(always)]
    fn residual_chroma_as<const AVX2: bool>(&mut self, info: &MbInfo) {
        if !self.chroma || info.cbp >> 4 == 0 {
            return;
        }
        let mb = &mut *self.mb;
        let stride = self.width_mbs * 8;
        let u = self.cur.frame.unpublished();
        let origin = (self.mb_y * 8 - u.chroma_line) * stride + self.mb_x * 8;
        for (comp, plane) in u.c.into_iter().enumerate() {
            let coded = mb.coded >> (16 + 4 * comp) & 15;
            let dc = &mut mb.cdc[comp];
            if coded == 0 && *dc == [0; 4] {
                continue;
            }
            let qpc = self.qpc[comp];
            let list = comp + if info.is(flag::INTRA) { 1 } else { 4 };
            transform::chroma_dc_420(dc, self.ls.ls4[list][qpc % 6][0], qpc as i32);
            for (b, &dc) in dc.iter().enumerate() {
                let at = origin + 4 * (b / 2 * stride + b % 2);
                if coded >> b & 1 != 0 {
                    let coeffs = &mut mb.chroma[comp][16 * b..][..16];
                    coeffs[0] = dc as i16;
                    add_4x4(coeffs, false, plane, at, stride);
                } else if dc != 0 {
                    transform::dc_add(dc as i16, plane, at, stride, 4);
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Inter
    // ------------------------------------------------------------------

    pub(crate) fn recon_inter(&mut self, info: &MbInfo) -> Result<()> {
        if info.is(flag::UNIFORM) {
            return self.predict(0, 0, 16, 16);
        }
        match self.mb.kind {
            Kind::Inter { shape, .. } if shape != Shape::S16x16 => {
                for p in 0..2 {
                    let (x, y, w, h) = self.part_rect(p);
                    self.predict(x, y, w, h)?;
                }
            }
            Kind::Direct if info.is(flag::WHOLE_8X8) => {
                // Direct prediction often leaves two halves.
                let same = |p: usize, q: usize| {
                    let m = &self.mb.motion;
                    let first = |q: usize| ZORDER_TO_RASTER[4 * q];
                    (0..2).all(|l| {
                        m.ref_idx[l][p] == m.ref_idx[l][q] && m.mv[l][first(p)] == m.mv[l][first(q)]
                    })
                };
                if same(0, 1) && same(2, 3) {
                    self.predict(0, 0, 16, 8)?;
                    self.predict(0, 8, 16, 8)?;
                } else if same(0, 2) && same(1, 3) {
                    self.predict(0, 0, 8, 16)?;
                    self.predict(8, 0, 8, 16)?;
                } else {
                    for q in 0..4 {
                        self.predict(8 * (q % 2), 8 * (q / 2), 8, 8)?;
                    }
                }
            }
            Kind::Direct => (0..4).try_for_each(|q| self.predict_direct(q))?,
            _ => {
                for p in 0..4 {
                    if self.mb.subs[p].pred == Pred::Direct {
                        self.predict_direct(p)?;
                        continue;
                    }
                    for k in 0..self.mb.subs[p].count() {
                        let (x, y, w, h) = self.sub_rect(p, k);
                        self.predict(x, y, w, h)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn predict_direct(&mut self, q: usize) -> Result<()> {
        let (x, y) = (8 * (q % 2), 8 * (q / 2));
        if self.sps.direct_8x8_inference_flag {
            return self.predict(x, y, 8, 8);
        }
        for k in 0..4 {
            self.predict(x + 4 * (k % 2), y + 4 * (k / 2), 4, 4)?;
        }
        Ok(())
    }

    /// Explicit weights of a reference index, if the slice has any.
    fn weight(&self, list: usize, r: i8) -> Option<&crate::slice::RefWeight> {
        self.weights[list].get(r as usize)
    }

    /// Weighted sample prediction (8.4.2.3) for a pair of references: None
    /// is the plain prediction or average.
    #[inline]
    fn ops(&self, refs: [i8; 2]) -> Option<Ops> {
        if refs[0] < 0 || refs[1] < 0 {
            let list = (refs[0] < 0) as usize;
            let w = self.weight(list, refs[list])?;
            if w.identity == [true; 3] {
                return None;
            }
            return Some(w.w.map(Combine::Uni));
        }
        if !self.implicit.is_empty() {
            let (w0, w1) = self.implicit[(refs[0] as usize & 31) * 32 + (refs[1] as usize & 31)];
            if w0 == w1 {
                return None;
            }
            let of = |w: i32| Weight { w, o: 0, log_wd: 5 };
            return Some([Combine::Bi(of(w0), of(w1)); 3]);
        }
        let (w0, w1) = (self.weight(0, refs[0])?, self.weight(1, refs[1])?);
        if w0.identity == [true; 3] && w1.identity == [true; 3] {
            return None;
        }
        Some([0, 1, 2].map(|c| Combine::Bi(w0.w[c], w1.w[c])))
    }

    /// Inter prediction of a block with one motion (8.4.2).
    fn predict(&mut self, x: usize, y: usize, w: usize, h: usize) -> Result<()> {
        let b4 = y + x / 4;
        let q = quad_of(b4);
        let m = &self.mb.motion;
        let refs = [m.ref_idx[0][q], m.ref_idx[1][q]];
        let mvs: [Mv; 2] = [m.mv[0][b4], m.mv[1][b4]];
        let ops = self.ops(refs);
        let (px, py) = (self.mb_x * 16 + x, self.mb_y * 16 + y);
        let stride = self.width_mbs * 16;
        let chroma = self.chroma;
        let lists = self.refs;
        let block = inter::Block {
            x: px as i32,
            y: py as i32,
            w,
            h,
        };
        let u = self.cur.frame.unpublished();
        let at = (py - u.luma_line) * stride + px;
        let at_c = if chroma {
            (py / 2 - u.chroma_line) * (stride / 2) + px / 2
        } else {
            0
        };
        let [cb, cr] = u.c;
        let Some(ops) = ops else {
            // The first prediction goes into the frame and a second one is
            // averaged with it there.
            let mut average = false;
            for list in 0..2 {
                if refs[list] >= 0 {
                    let r = lists[list].get(refs[list] as usize);
                    let r = r.ok_or(Error::Invalid("reference index has no picture"))?;
                    let luma = (&mut u.y[at..], stride);
                    let c = chroma.then(|| ([&mut cb[at_c..], &mut cr[at_c..]], stride / 2));
                    block.predict(&r.pic, mvs[list], luma, c, average)?;
                    average = true;
                }
            }
            if !average {
                return Err(Error::Invalid("inter partition without prediction list"));
            }
            return Ok(());
        };
        let mut luma = [[0u8; 256]; 2];
        let mut cpred = [[[0u8; 64]; 2]; 2];
        let mut used = 0;
        for list in 0..2 {
            if refs[list] >= 0 {
                let r = lists[list].get(refs[list] as usize);
                let r = r.ok_or(Error::Invalid("reference index has no picture"))?;
                let [c0, c1] = &mut cpred[used];
                let c = chroma.then_some(([&mut c0[..], &mut c1[..]], w / 2));
                block.predict(&r.pic, mvs[list], (&mut luma[used], w), c, false)?;
                used += 1;
            }
        }
        inter::combine_block(&mut u.y[at..], stride, &luma[0], &luma[1], w, h, ops[0]);
        if chroma {
            for (k, plane) in [cb, cr].into_iter().enumerate() {
                inter::combine_block(
                    &mut plane[at_c..],
                    stride / 2,
                    &cpred[0][k],
                    &cpred[1][k],
                    w / 2,
                    h / 2,
                    ops[k + 1],
                );
            }
        }
        Ok(())
    }
}

/// Add the residual of a 4x4 block and clear its coefficients.
#[inline]
fn add_4x4(coeffs: &mut [i16], dc_only: bool, dst: &mut [u8], at: usize, stride: usize) {
    if dc_only {
        transform::dc_add(std::mem::take(&mut coeffs[0]), dst, at, stride, 4);
    } else {
        let coeffs = coeffs.try_into().expect("16 coefficients");
        transform::idct4_add(coeffs, dst, at, stride);
    }
}

/// The same for quadrant `q` of a macroblock with 8x8 transforms, if it has
/// coefficients. With CAVLC they are spread over the bits of its four 4x4
/// blocks, and only the first of those can hold the DC coefficient.
#[inline]
fn add_8x8(
    luma: &mut [i16; 256],
    coded: u32,
    dc_only: u32,
    q: usize,
    dst: &mut [u8],
    at: usize,
    stride: usize,
) {
    let first = ZORDER_TO_RASTER[4 * q];
    let bits = coded >> first & 0x33;
    if bits == 0 {
        return;
    }
    let coeffs = &mut luma[64 * q..][..64];
    if bits == 1 && dc_only >> first & 1 != 0 {
        transform::dc_add(std::mem::take(&mut coeffs[0]), dst, at, stride, 8);
    } else {
        let coeffs = coeffs.try_into().expect("64 coefficients");
        transform::idct8_add(coeffs, dst, at, stride);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn above_right_blocks_come_first_in_z_order() {
        for b in 4..16usize {
            let (x, y) = (b % 4, b / 4);
            let earlier = x < 3 && ZORDER_TO_RASTER[(y - 1) * 4 + x + 1] < ZORDER_TO_RASTER[b];
            assert_eq!(0b0101_0111_0101_0000u16 >> b & 1 != 0, earlier, "block {b}");
        }
    }
}
