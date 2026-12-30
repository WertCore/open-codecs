//! Motion vectors and reference indices (H.264 8.4.1).

use crate::error::{Error, Result};
use crate::mbinfo::{flag, quad_of, MbInfo, Motion, Mv, NO_PIC, ZORDER_TO_RASTER};
use crate::slice::{
    cell, cell_of, fill, Kind, Pred, Shape, SliceDecoder, CELLS, GRID, REF_UNAVAILABLE,
};

/// Reference index and vector of the partitions A, B and C beside, above and
/// above right of a partition (8.4.1.3.2), with D in place of an unavailable
/// C. An unavailable partition has [`REF_UNAVAILABLE`], one that does not use
/// the list -1; the vector is zero in both cases.
#[derive(Clone, Copy)]
struct Abc {
    refs: [i8; 3],
    mvs: [Mv; 3],
}

impl Abc {
    /// Median prediction (8.4.1.3.1) for reference index `r`.
    #[inline]
    fn median(&self, r: i8) -> Mv {
        let [a, b, c] = self.mvs;
        let same = self.refs.map(|x| x == r);
        match same {
            [true, false, false] => return a,
            [false, true, false] => return b,
            [false, false, true] => return c,
            // Only A is available, so it stands in for B and C as well.
            [false, false, false]
                if self.refs[1] == REF_UNAVAILABLE && self.refs[2] == REF_UNAVAILABLE =>
            {
                return a
            }
            _ => {}
        }
        [median(a[0], b[0], c[0]), median(a[1], b[1], c[1])]
    }

    /// Prediction of partition `p` of a 16x8 or 8x16 macroblock (8.4.1.3):
    /// the neighbour on its own side, if it has the same reference.
    #[inline]
    fn directional(&self, r: i8, shape: Shape, p: usize) -> Mv {
        let k = match (shape, p) {
            (Shape::S16x8, 0) => 1,
            (Shape::S16x8, _) | (Shape::S8x16, 0) => 0,
            (Shape::S8x16, _) => 2,
            (Shape::S16x16, _) => return self.median(r),
        };
        if self.refs[k] == r {
            self.mvs[k]
        } else {
            self.median(r)
        }
    }
}

#[inline]
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

/// MinPositive (8-191).
fn min_positive(x: i8, y: i8) -> i8 {
    if x >= 0 && y >= 0 {
        x.min(y)
    } else {
        x.max(y)
    }
}

/// Predictor plus difference (8.4.1). Vector components lie within -8192 to
/// 8191.75 luma samples at every level (A.3.1 l; the vertical limit is no
/// wider), which is 16 bits in quarter samples.
#[inline]
fn add_mvd(mvp: Mv, d: [i32; 2]) -> Result<Mv> {
    match (
        i16::try_from((mvp[0] as i32).wrapping_add(d[0])),
        i16::try_from((mvp[1] as i32).wrapping_add(d[1])),
    ) {
        (Ok(x), Ok(y)) => Ok([x, y]),
        _ => Err(Error::Invalid("motion vector out of range")),
    }
}

/// Spatial direct prediction of the whole macroblock (8.4.1.2.2): what
/// colZeroFlag does not change.
#[derive(Clone, Copy)]
struct Spatial {
    refs: [i8; 2],
    mvs: [Mv; 2],
}

impl<'a> SliceDecoder<'a> {
    /// A, B and C or D of the macroblock taken as one 16x16 partition.
    fn abc_16x16(&mut self, list: usize) -> Abc {
        let nb = self.nb;
        let width = self.width_mbs;
        let u = self.cur.frame.unpublished();
        let of = |flags: u16, addr: usize, b: usize| {
            if flags == 0 {
                (REF_UNAVAILABLE, [0; 2])
            } else {
                let m = &u.motion[addr - u.row * width];
                (m.ref_idx[list][quad_of(b)], m.mv[list][b])
            }
        };
        let a = of(nb.flags_a, nb.a, 3);
        let b = of(nb.flags_b, nb.b, 12);
        let c = if nb.flags_c != 0 {
            of(nb.flags_c, nb.c, 12)
        } else {
            of(nb.flags_d, nb.d, 15)
        };
        Abc {
            refs: [a.0, b.0, c.0],
            mvs: [a.1, b.1, c.1],
        }
    }

    /// Put the neighbours' motion around the macroblock in the grids of
    /// `list`. Its own blocks are unavailable until they are derived.
    fn load_motion(&mut self, list: usize) {
        let nb = self.nb;
        let width = self.width_mbs;
        let u = self.cur.frame.unpublished();
        let of = |flags: u16, addr: usize| {
            (flags != 0).then(|| {
                let m = &u.motion[addr - u.row * width];
                (&m.ref_idx[list], &m.mv[list])
            })
        };
        let (refs, mv) = (&mut self.mb.refs[list], &mut self.mb.mv[list]);
        *refs = [REF_UNAVAILABLE; CELLS];
        mv[..GRID].fill([0; 2]);
        if let Some((r, v)) = of(nb.flags_d, nb.d) {
            (refs[cell(-1, -1)], mv[cell(-1, -1)]) = (r[3], v[15]);
        }
        if let Some((r, v)) = of(nb.flags_b, nb.b) {
            refs[cell(0, -1)..][..4].copy_from_slice(&[r[2], r[2], r[3], r[3]]);
            mv[cell(0, -1)..][..4].copy_from_slice(&v[12..]);
        }
        if let Some((r, v)) = of(nb.flags_c, nb.c) {
            (refs[cell(4, -1)], mv[cell(4, -1)]) = (r[2], v[12]);
        }
        let left = of(nb.flags_a, nb.a);
        for k in 0..4 {
            let at = cell(-1, k as isize);
            (refs[at], mv[at]) = match left {
                Some((r, v)) => (r[1 + 2 * (k / 2)], v[4 * k + 3]),
                None => (REF_UNAVAILABLE, [0; 2]),
            };
        }
    }

    /// A, B and C or D of a partition `w` blocks wide at grid cell `at`.
    #[inline]
    fn abc(&self, list: usize, at: usize, w: usize) -> Abc {
        let (refs, mv) = (&self.mb.refs[list], &self.mb.mv[list]);
        let mut c = at - GRID + w;
        if refs[c] == REF_UNAVAILABLE {
            c = at - GRID - 1;
        }
        // The cells of the macroblock itself may hold old vectors, but C is
        // the only one that can be an underived cell.
        let mv_c = if refs[c] < 0 { [0; 2] } else { mv[c] };
        Abc {
            refs: [refs[at - 1], refs[at - GRID], refs[c]],
            mvs: [mv[at - 1], mv[at - GRID], mv_c],
        }
    }

    /// Give a partition of `w` x `h` blocks at raster block `b` its motion.
    #[inline]
    fn put(&mut self, b: usize, w: usize, h: usize, refs: [i8; 2], mvs: [Mv; 2]) {
        let at = cell_of(b);
        for list in 0..if self.slice_type == 1 { 2 } else { 1 } {
            fill(&mut self.mb.refs[list], at, w, h, refs[list]);
            fill(&mut self.mb.mv[list], at, w, h, mvs[list]);
        }
    }

    /// Copy the grids to the macroblock's motion.
    fn gather(&mut self) {
        let mb = &mut *self.mb;
        mb.motion = Motion::INTRA;
        for list in 0..if self.slice_type == 1 { 2 } else { 1 } {
            for y in 0..4 {
                let row = cell(0, y as isize);
                mb.motion.mv[list][4 * y..][..4].copy_from_slice(&mb.mv[list][row..row + 4]);
            }
            for q in 0..4 {
                let r = mb.refs[list][cell(q % 2 * 2, q / 2 * 2)];
                mb.motion.ref_idx[list][q as usize] = r;
                mb.motion.ref_pic[list][q as usize] = self.ref_ids[list][(r + 1) as usize & 63];
            }
        }
    }

    /// The motion of a macroblock that has only one.
    #[inline]
    fn set_uniform(&mut self, info: &mut MbInfo, refs: [i8; 2], mvs: [Mv; 2]) {
        info.flags |= flag::UNIFORM | flag::WHOLE_8X8;
        self.mb.motion = Motion {
            mv: mvs.map(|mv| [mv; 16]),
            ref_idx: refs.map(|r| [r; 4]),
            ref_pic: [0, 1].map(|l| [self.ref_ids[l][(refs[l] + 1) as usize & 63]; 4]),
        };
    }

    /// Store the macroblock's motion for its neighbours and later pictures.
    #[inline]
    pub(crate) fn store_motion(&mut self) {
        let u = self.cur.frame.unpublished();
        u.motion[self.addr - u.row * self.width_mbs] = self.mb.motion;
    }

    /// P_Skip (8.4.1.1).
    pub(crate) fn skip_motion(&mut self, info: &mut MbInfo) -> Result<()> {
        if self.refs[0].is_empty() {
            return Err(Error::Invalid("P_Skip without reference pictures"));
        }
        let abc = self.abc_16x16(0);
        let zero =
            |k: usize| abc.refs[k] == REF_UNAVAILABLE || (abc.refs[k] == 0 && abc.mvs[k] == [0; 2]);
        let mv = if zero(0) || zero(1) {
            [0; 2]
        } else {
            abc.median(0)
        };
        self.set_uniform(info, [0, -1], [mv, [0; 2]]);
        self.store_motion();
        Ok(())
    }

    pub(crate) fn derive_motion(&mut self, info: &mut MbInfo) -> Result<()> {
        let lists = if self.slice_type == 1 { 2 } else { 1 };
        match self.mb.kind {
            Kind::Direct => self.direct_16x16(info)?,
            Kind::Inter { shape, pred } => {
                let n = if shape == Shape::S16x16 { 1 } else { 2 };
                if n == 2 {
                    (0..lists).for_each(|list| self.load_motion(list));
                    info.flags |= flag::WHOLE_8X8;
                }
                for (p, pred) in pred[..n].iter().enumerate() {
                    let (x, y, w, h) = self.part_rect(p);
                    let (b, w, h) = (y + x / 4, w / 4, h / 4);
                    let mut refs = [-1i8; 2];
                    let mut mvs = [[0i16; 2]; 2];
                    for list in 0..lists {
                        if pred.uses(list) {
                            let r = self.mb.ref_idx[list][p];
                            self.check_ref(list, r)?;
                            let mvp = if n == 1 {
                                self.abc_16x16(list).median(r)
                            } else {
                                self.abc(list, cell_of(b), w).directional(r, shape, p)
                            };
                            refs[list] = r;
                            mvs[list] = add_mvd(mvp, self.mb.mvd[list][p * 4])?;
                        }
                    }
                    if n == 1 {
                        self.set_uniform(info, refs, mvs);
                    } else {
                        self.put(b, w, h, refs, mvs);
                    }
                }
                if n == 2 {
                    self.gather();
                }
            }
            Kind::Sub8x8 { .. } => {
                let direct = self.mb.subs.iter().any(|s| s.pred == Pred::Direct);
                let spatial = if direct { self.spatial()? } else { None };
                (0..lists).for_each(|list| self.load_motion(list));
                let mut whole = true;
                for p in 0..4 {
                    let sub = self.mb.subs[p];
                    if sub.pred == Pred::Direct {
                        whole &= self.sps.direct_8x8_inference_flag;
                        self.direct_8x8(p, spatial)?;
                        continue;
                    }
                    whole &= sub.whole();
                    for k in 0..sub.count() {
                        let (x, y, w, h) = self.sub_rect(p, k);
                        let (b, w, h) = (y + x / 4, w / 4, h / 4);
                        let mut refs = [-1i8; 2];
                        let mut mvs = [[0i16; 2]; 2];
                        for list in 0..lists {
                            if sub.pred.uses(list) {
                                let r = self.mb.ref_idx[list][p];
                                self.check_ref(list, r)?;
                                let mvp = self.abc(list, cell_of(b), w).median(r);
                                refs[list] = r;
                                mvs[list] = add_mvd(mvp, self.mb.mvd[list][p * 4 + k])?;
                            }
                        }
                        self.put(b, w, h, refs, mvs);
                    }
                }
                if whole {
                    info.flags |= flag::WHOLE_8X8;
                }
                self.gather();
            }
            _ => self.mb.motion = Motion::INTRA,
        }
        self.store_motion();
        Ok(())
    }

    fn check_ref(&self, list: usize, r: i8) -> Result<()> {
        if r < 0 || r as usize >= self.refs[list].len() {
            return Err(Error::Invalid("reference index has no picture"));
        }
        Ok(())
    }

    /// The co-located macroblock (8.4.1.2.1).
    fn collocated(&self) -> Result<&'a Motion> {
        let refs: &'a [_; 2] = self.refs;
        let col = refs[1].first();
        let col = col.ok_or(Error::Invalid("direct prediction without RefPicList1[0]"))?;
        col.pic.motion(self.addr)
    }

    /// 4x4 block of the co-located macroblock that stands for block `b`.
    #[inline]
    fn col_block(&self, b: usize) -> usize {
        if self.sps.direct_8x8_inference_flag {
            // The corner of its quadrant.
            [0, 3, 12, 15][quad_of(b)]
        } else {
            b
        }
    }

    /// The part of spatial direct prediction all blocks share, or None if
    /// the slice uses temporal direct prediction.
    fn spatial(&mut self) -> Result<Option<Spatial>> {
        if self.refs[1].is_empty() || self.refs[0].is_empty() {
            return Err(Error::Invalid(
                "direct prediction without reference pictures",
            ));
        }
        if !self.sh.direct_spatial_mv_pred_flag {
            return Ok(None);
        }
        let abc = [self.abc_16x16(0), self.abc_16x16(1)];
        let refs = [0, 1].map(|l| {
            let [a, b, c] = abc[l].refs;
            min_positive(a, min_positive(b, c)).max(-1)
        });
        if refs == [-1; 2] {
            return Ok(Some(Spatial {
                refs: [0; 2],
                mvs: [[0; 2]; 2],
            }));
        }
        let mvs = [0, 1].map(|l| {
            if refs[l] < 0 {
                [0; 2]
            } else {
                abc[l].median(refs[l])
            }
        });
        Ok(Some(Spatial { refs, mvs }))
    }

    /// Motion of block `b` under direct prediction.
    #[inline]
    fn direct_block(
        &self,
        col: &Motion,
        spatial: Option<Spatial>,
        b: usize,
    ) -> Result<([i8; 2], [Mv; 2])> {
        let b = self.col_block(b);
        let q = quad_of(b);
        // The list 0 motion of the co-located block, or that of list 1.
        let list = (col.ref_idx[0][q] < 0) as usize;
        let (ref_col, mv_col, pic_col) =
            (col.ref_idx[list][q], col.mv[list][b], col.ref_pic[list][q]);
        if let Some(Spatial { refs, mut mvs }) = spatial {
            // colZeroFlag (8.4.1.2.2).
            let still = |c: i16| (-1..=1).contains(&c);
            if ref_col == 0 && still(mv_col[0]) && still(mv_col[1]) && !self.refs[1][0].long_term {
                for (mv, r) in mvs.iter_mut().zip(refs) {
                    if r == 0 {
                        *mv = [0; 2];
                    }
                }
            }
            return Ok((refs, mvs));
        }
        // Temporal (8.4.1.2.3): the reference the co-located block has.
        let r0 = if ref_col < 0 || pic_col == NO_PIC {
            0
        } else {
            let id = |r: &crate::slice::RefPic| r.pic.id() == pic_col;
            self.refs[0].iter().position(id).unwrap_or(0)
        };
        let mvs = match self.dist_scale.get(r0).copied().flatten() {
            None => [mv_col, [0; 2]],
            Some(factor) => {
                let m0 = mv_col.map(|c| (factor * c as i32 + 128) >> 8);
                let m1 = [m0[0] - mv_col[0] as i32, m0[1] - mv_col[1] as i32];
                [add_mvd([0; 2], m0)?, add_mvd([0; 2], m1)?]
            }
        };
        Ok(([r0 as i8, 0], mvs))
    }

    /// Direct prediction of quadrant `q` into the grids.
    fn direct_8x8(&mut self, q: usize, spatial: Option<Spatial>) -> Result<()> {
        let col = self.collocated()?;
        if self.sps.direct_8x8_inference_flag {
            let b = ZORDER_TO_RASTER[4 * q];
            let (refs, mvs) = self.direct_block(col, spatial, b)?;
            self.put(b, 2, 2, refs, mvs);
        } else {
            for k in 0..4 {
                let b = ZORDER_TO_RASTER[4 * q + k];
                let (refs, mvs) = self.direct_block(col, spatial, b)?;
                self.put(b, 1, 1, refs, mvs);
            }
        }
        Ok(())
    }

    /// B_Skip and B_Direct_16x16 (8.4.1.2).
    fn direct_16x16(&mut self, info: &mut MbInfo) -> Result<()> {
        let spatial = self.spatial()?;
        let col = self.collocated()?;
        if self.sps.direct_8x8_inference_flag {
            let mut parts = [([0i8; 2], [[0i16; 2]; 2]); 4];
            for (q, part) in parts.iter_mut().enumerate() {
                *part = self.direct_block(col, spatial, ZORDER_TO_RASTER[4 * q])?;
            }
            if parts[1..].iter().all(|p| *p == parts[0]) {
                self.set_uniform(info, parts[0].0, parts[0].1);
                return Ok(());
            }
            info.flags |= flag::WHOLE_8X8;
            for (q, &(refs, mvs)) in parts.iter().enumerate() {
                self.put(ZORDER_TO_RASTER[4 * q], 2, 2, refs, mvs);
            }
        } else {
            for q in 0..4 {
                self.direct_8x8(q, spatial)?;
            }
        }
        self.gather();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_min_positive() {
        assert_eq!(median(1, 5, 3), 3);
        assert_eq!(median(-4, -9, 2), -4);
        assert_eq!(min_positive(-1, 3), 3);
        assert_eq!(min_positive(2, 1), 1);
        assert_eq!(min_positive(-1, -1), -1);
    }

    #[test]
    fn motion_vectors_stay_in_16_bits() {
        assert_eq!(add_mvd([32000, -5], [767, 5]).unwrap(), [32767, 0]);
        assert!(add_mvd([32000, 0], [768, 0]).is_err());
        assert!(add_mvd([-32768, 0], [-1, 0]).is_err());
        assert!(add_mvd([32767, 0], [i32::MAX, 0]).is_err());
        assert!(add_mvd([-32768, 0], [i32::MIN + 1, 0]).is_err());
    }

    #[test]
    fn median_prediction_rules() {
        const U: i8 = REF_UNAVAILABLE;
        let mvs = [[4, 4], [8, -8], [0, 2]];
        let p = |refs: [i8; 3], r| {
            let mvs = [0, 1, 2].map(|k| if refs[k] < 0 { [0; 2] } else { mvs[k] });
            Abc { refs, mvs }.median(r)
        };
        assert_eq!(p([0, 0, 0], 0), [4, 2]); // median per component
        assert_eq!(p([1, 0, 1], 0), [8, -8]); // the only one with this reference
        assert_eq!(p([1, U, U], 0), [4, 4]); // the only one available
        assert_eq!(p([1, U, -1], 0), [0, 0]); // C is available, but unused
        assert_eq!(p([U, 1, 1], 0), [0, 0]); // median with a zero for A
    }
}
