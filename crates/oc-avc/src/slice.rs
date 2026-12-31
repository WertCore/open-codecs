//! Slice data and macroblock layer decoding for progressive frames
//! (H.264 7.3.4, 7.3.5): CAVLC and CABAC parsing of the macroblock headers.
//! Residual blocks are read in [`crate::residual`], motion is derived in
//! [`crate::mvpred`] and samples are made in [`crate::recon`].
//!
//! What a macroblock needs from its neighbours is looked up once, when the
//! macroblock starts. Values that exist per 4x4 block go into a small grid
//! ([`cell`]) with the neighbours' blocks around the macroblock's own, so
//! the inner loops read their neighbours at fixed offsets.

use std::sync::Arc;

use crate::bitreader::BitReader;
use crate::cabac::Cabac;
use crate::decoder::SliceHeader;
use crate::error::{Error, Result};
use crate::frame::PictureDecoder;
use crate::inter::Weight;
use crate::mbinfo::{flag, EdgeCtx, MbInfo, Motion, Mv, NO_PIC};
use crate::param::{Pps, Sps};
use crate::shared::SharedPicture;
use crate::transform::LevelScale;
use crate::versions::versions;
use crate::vlc;

/// Largest coefficient level of 8-bit video, 2^(7 + bitDepth) - 1
/// (8.5.12 and 8.5.13; the smallest is -MAX_LEVEL - 1).
pub const MAX_LEVEL: i32 = (1 << 15) - 1;

/// One entry of a reference picture list.
#[derive(Clone, Debug)]
pub struct RefPic {
    pub pic: Arc<SharedPicture>,
    pub poc: i32,
    pub long_term: bool,
}

/// Per-slice parameters the deblocking filter needs.
#[derive(Clone, Copy, Debug, Default)]
pub struct SliceInfo {
    pub disable_deblocking_filter_idc: u32,
    pub filter_offset_a: i32,
    pub filter_offset_b: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Pred {
    L0,
    L1,
    Bi,
    Direct,
}

impl Pred {
    #[inline]
    pub(crate) fn uses(self, list: usize) -> bool {
        match self {
            Pred::L0 => list == 0,
            Pred::L1 => list == 1,
            Pred::Bi => true,
            Pred::Direct => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Shape {
    S16x16,
    S16x8,
    S8x16,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sub {
    /// Sub-macroblock partition size in luma samples.
    pub w: usize,
    pub h: usize,
    pub pred: Pred,
}

impl Sub {
    const DIRECT: Sub = Sub {
        w: 4,
        h: 4,
        pred: Pred::Direct,
    };
    pub(crate) fn count(&self) -> usize {
        (8 / self.w) * (8 / self.h)
    }
    pub(crate) fn whole(&self) -> bool {
        self.w == 8 && self.h == 8
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    I4x4,
    I8x8,
    I16 {
        mode: u8,
    },
    Pcm,
    /// B_Direct_16x16 and B_Skip.
    Direct,
    /// 16x16 / 16x8 / 8x16 inter.
    Inter {
        shape: Shape,
        pred: [Pred; 2],
    },
    /// P_8x8, P_8x8ref0 (`ref0`), B_8x8.
    Sub8x8 {
        ref0: bool,
    },
}

const CBP_INTRA: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];
const CBP_INTER: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];
const CBP_INTRA_MONO: [u8; 16] = [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9];
const CBP_INTER_MONO: [u8; 16] = [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9];

/// Table 8-15: QPC as a function of qPI (0..=51).
pub fn chroma_qp(qpi: i32) -> i32 {
    const T: [i32; 22] = [
        29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
    ];
    let q = qpi.clamp(0, 51);
    if q < 30 {
        q
    } else {
        T[(q - 30) as usize]
    }
}

/// Index of 4x4 block column `x`, row `y` (each from -1; `x` up to 4) in a
/// grid of blocks: the macroblock's own surrounded by its neighbours'.
#[inline(always)]
pub(crate) const fn cell(x: isize, y: isize) -> usize {
    ((y + 1) * GRID as isize + x + 1) as usize
}
/// Cells from one block to the one below.
pub(crate) const GRID: usize = 8;
pub(crate) const CELLS: usize = 5 * GRID;

/// [`cell`] of raster block `b` of the macroblock.
#[inline(always)]
pub(crate) const fn cell_of(b: usize) -> usize {
    (b / 4 + 1) * GRID + b % 4 + 1
}

/// Set a `w` x `h` block rectangle of a grid.
#[inline(always)]
pub(crate) fn fill<T: Copy>(grid: &mut [T; CELLS], at: usize, w: usize, h: usize, v: T) {
    for y in 0..h {
        grid[at + y * GRID..][..w].fill(v);
    }
}

/// Reference index of a grid cell that is not available, or not yet: it
/// belongs to no slice in reach or follows in decoding order (6.4.8).
pub(crate) const REF_UNAVAILABLE: i8 = -2;

/// The macroblock being decoded. Fields are set where they are used, so what
/// a macroblock type has no use for may hold values of an earlier one.
pub(crate) struct MbState {
    pub kind: Kind,
    pub subs: [Sub; 4],
    pub qp_delta: i32,
    /// ref_idx per mbPartIdx and list.
    pub ref_idx: [[i8; 4]; 2],
    /// mvd per (mbPartIdx * 4 + subMbPartIdx) and list.
    pub mvd: [[[i32; 2]; 16]; 2],
    /// Scaled coefficients, transposed, of the 4x4 blocks in z-order or of
    /// the 8x8 blocks. All zero between macroblocks: the inverse transform
    /// clears what it used.
    pub luma: [i16; 256],
    /// The same for Cb and Cr.
    pub chroma: [[i16; 64]; 2],
    /// DC levels of Intra_16x16 luma (raster) and of chroma.
    pub dc: [i32; 16],
    pub cdc: [[i32; 4]; 2],
    /// Blocks with coefficients: luma raster bits 0..16, then four bits of
    /// each chroma component.
    pub coded: u32,
    /// Those of them whose only coefficient is the first.
    pub dc_only: u32,
    /// Grid of total_coeff / coded_block_flag; chroma grids are 4 wide.
    pub nz: [u8; CELLS],
    pub nz_c: [[u8; 12]; 2],
    /// Intra4x4PredMode grid; -1 is "not available for Intra pred".
    pub modes: [i8; CELLS],
    /// Absolute mvd per list (CABAC).
    pub mvd_abs: [[[u8; 2]; CELLS]; 2],
    /// ref_idx > 0 per list and 8x8, a 3 wide grid (CABAC).
    pub ref_gt0: [[u8; 9]; 2],
    /// Motion of the macroblock and the grids it is predicted in.
    pub motion: Motion,
    pub mv: [[Mv; CELLS]; 2],
    pub refs: [[i8; CELLS]; 2],
    pub pcm: [u8; 384],
}

impl MbState {
    pub(crate) fn new() -> Box<MbState> {
        Box::new(MbState {
            kind: Kind::Pcm,
            subs: [Sub::DIRECT; 4],
            qp_delta: 0,
            ref_idx: [[0; 4]; 2],
            mvd: [[[0; 2]; 16]; 2],
            luma: [0; 256],
            chroma: [[0; 64]; 2],
            dc: [0; 16],
            cdc: [[0; 4]; 2],
            coded: 0,
            dc_only: 0,
            nz: [0; CELLS],
            nz_c: [[0; 12]; 2],
            modes: [2; CELLS],
            mvd_abs: [[[0; 2]; CELLS]; 2],
            ref_gt0: [[0; 9]; 2],
            motion: Motion::INTRA,
            mv: [[[0; 2]; CELLS]; 2],
            refs: [[REF_UNAVAILABLE; CELLS]; 2],
            pcm: [0; 384],
        })
    }
}

/// Neighbouring macroblocks A (left), B (above), C (above right) and D
/// (above left) of the current one (6.4.9): their addresses, valid where the
/// flags are not 0.
#[derive(Clone, Copy, Default)]
pub(crate) struct Neighbours {
    pub a: usize,
    pub b: usize,
    pub c: usize,
    pub d: usize,
    pub flags_a: u16,
    pub flags_b: u16,
    pub flags_c: u16,
    pub flags_d: u16,
}

enum Ent<'b> {
    Cavlc(BitReader<'b>),
    Cabac(Cabac<'b>),
}

/// Weights of one reference index, per component, and whether they change
/// nothing (8.4.2.3).
#[derive(Clone, Copy)]
pub(crate) struct RefWeight {
    pub w: [Weight; 3],
    pub identity: [bool; 3],
}

pub struct SliceDecoder<'a> {
    pub(crate) cur: &'a mut PictureDecoder,
    pub(crate) sh: &'a SliceHeader,
    pub(crate) sps: &'a Sps,
    pub(crate) pps: &'a Pps,
    slice_num: u32,
    pub(crate) slice_type: u32,
    pub(crate) refs: &'a [Vec<RefPic>; 2],
    /// [`Motion::ref_pic`] by refIdx + 1.
    pub(crate) ref_ids: [[u8; 64]; 2],
    /// Explicit weights per list and refIdx; empty without them.
    pub(crate) weights: [Vec<RefWeight>; 2],
    /// Implicit weights of list 0 and 1 by refIdxL0 * 32 + refIdxL1; empty
    /// without them.
    pub(crate) implicit: Vec<(i32, i32)>,
    /// DistScaleFactor per refIdxL0 for temporal direct prediction, None
    /// where vectors are not scaled.
    pub(crate) dist_scale: Vec<Option<i32>>,
    pub(crate) ls: &'a LevelScale,
    pub(crate) width_mbs: usize,
    pub(crate) mb_x: usize,
    pub(crate) mb_y: usize,
    pub(crate) addr: usize,
    pub(crate) qp: i32,
    /// QPC of Cb and Cr for `qp` (8.5.8).
    pub(crate) qpc: [usize; 2],
    last_dqp_nonzero: bool,
    pub(crate) chroma: bool,
    pub(crate) nb: Neighbours,
    pub(crate) left: EdgeCtx,
    pub(crate) mb: Box<MbState>,
}

impl<'a> SliceDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cur: &'a mut PictureDecoder,
        sh: &'a SliceHeader,
        sps: &'a Sps,
        pps: &'a Pps,
        ls: &'a LevelScale,
        slice_num: u32,
        refs: &'a [Vec<RefPic>; 2],
        mb: Box<MbState>,
    ) -> Result<SliceDecoder<'a>> {
        if sps.chroma_format_idc > 1 {
            return Err(Error::Unsupported("chroma_format_idc 2/3 (4:2:2 / 4:4:4)"));
        }
        let qp = slice_qp(pps, sh.slice_qp_delta)?;
        if sps.chroma_format_idc != cur.chroma_format_idc
            || sps.width_mbs() != cur.width_mbs
            || sps.frame_height_mbs() != cur.height_mbs
        {
            return Err(Error::Invalid(
                "slice parameter sets do not match the current picture",
            ));
        }
        let slice_type = sh.slice_type;
        let mut ref_ids = [[NO_PIC; 64]; 2];
        for (ids, list) in ref_ids.iter_mut().zip(refs) {
            for (id, r) in ids[1..].iter_mut().zip(list) {
                *id = r.pic.id();
            }
        }
        let explicit = (slice_type == 0 && pps.weighted_pred_flag)
            || (slice_type == 1 && pps.weighted_bipred_idc == 1);
        let weights = [&sh.pred_weight_l0, &sh.pred_weight_l1].map(|table| {
            let entries = if explicit { &table[..] } else { &[] };
            let (ld, cd) = (sh.luma_log2_weight_denom, sh.chroma_log2_weight_denom);
            let weigh = |w: i32, o: i32, log_wd: u32| Weight { w, o, log_wd };
            let entry = |p: &crate::decoder::PredWeight| {
                let mut w = [
                    weigh(1 << ld, 0, ld),
                    weigh(1 << cd, 0, cd),
                    weigh(1 << cd, 0, cd),
                ];
                if p.luma_flag {
                    w[0] = weigh(p.luma_weight, p.luma_offset, ld);
                }
                if p.chroma_flag {
                    for k in 0..2 {
                        w[k + 1] = weigh(p.chroma_weight[k], p.chroma_offset[k], cd);
                    }
                }
                RefWeight {
                    w,
                    identity: w.map(|w| w.w == 1 << w.log_wd && w.o == 0),
                }
            };
            entries.iter().map(entry).collect()
        });
        let mut implicit = Vec::new();
        let mut dist_scale = Vec::new();
        if slice_type == 1 {
            let dist = |r0: &RefPic, r1: &RefPic| dist_scale_factor(cur.poc, r0, r1);
            if pps.weighted_bipred_idc == 2 {
                implicit = vec![(32, 32); 32 * 32];
                for (i, r0) in refs[0].iter().take(32).enumerate() {
                    for (k, r1) in refs[1].iter().take(32).enumerate() {
                        // 8.4.2.3.1; a long term picture on either side
                        // keeps the weights equal.
                        let factor = dist(r0, r1).filter(|_| !r1.long_term).map(|d| d >> 2);
                        if let Some(w1 @ -64..=128) = factor {
                            implicit[i * 32 + k] = (64 - w1, w1);
                        }
                    }
                }
            }
            if let (false, Some(r1)) = (sh.direct_spatial_mv_pred_flag, refs[1].first()) {
                dist_scale = refs[0].iter().map(|r0| dist(r0, r1)).collect();
            }
        }
        let width_mbs = cur.width_mbs;
        Ok(SliceDecoder {
            cur,
            sh,
            sps,
            pps,
            slice_num,
            slice_type,
            refs,
            ref_ids,
            weights,
            implicit,
            dist_scale,
            ls,
            width_mbs,
            mb_x: 0,
            mb_y: 0,
            addr: 0,
            qp,
            qpc: qpc_pair(pps, qp),
            last_dqp_nonzero: false,
            chroma: sps.chroma_format_idc == 1,
            nb: Neighbours::default(),
            left: EdgeCtx::NONE,
            mb,
        })
    }

    /// The macroblock buffers, for the next slice.
    pub(crate) fn into_state(self) -> Box<MbState> {
        self.mb
    }

    /// Decode the slice data starting at RBSP bit `bit_pos`.
    pub fn decode(&mut self, rbsp: &[u8], bit_pos: usize) -> Result<()> {
        let total = self.width_mbs * self.cur.height_mbs;
        let mut addr = self.sh.first_mb_in_slice as usize;
        if addr >= total {
            return Err(Error::Invalid("first_mb_in_slice out of range"));
        }
        self.addr = addr;
        self.mb_x = addr % self.width_mbs;
        self.mb_y = addr / self.width_mbs;
        if self.pps.entropy_coding_mode_flag {
            let pos = bit_pos.div_ceil(8) * 8;
            let col = if self.slice_type == 2 {
                0
            } else {
                self.sh.cabac_init_idc as usize + 1
            };
            if col > 3 {
                return Err(Error::Invalid("cabac_init_idc > 2"));
            }
            let mut ent = Ent::Cabac(Cabac::new(rbsp, pos, self.qp, col)?);
            loop {
                if addr >= total {
                    return Err(Error::Invalid("slice runs past the last macroblock"));
                }
                self.set_mb(addr)?;
                let Ent::Cabac(c) = &mut ent else {
                    unreachable!()
                };
                if self.slice_type != 2 && self.cabac_skip_flag(c) {
                    self.decode_skip()?;
                } else {
                    self.decode_mb(&mut ent)?;
                }
                let Ent::Cabac(c) = &mut ent else {
                    unreachable!()
                };
                if c.terminate() == 1 {
                    break;
                }
                if c.exhausted() {
                    return Err(Error::UnexpectedEof);
                }
                addr += 1;
            }
        } else {
            let mut r = BitReader::new(rbsp);
            r.set_bit_pos(bit_pos);
            let end = r.rbsp_end();
            let mut ent = Ent::Cavlc(r);
            loop {
                let mut more = true;
                if self.slice_type != 2 {
                    let Ent::Cavlc(r) = &mut ent else {
                        unreachable!()
                    };
                    let run = r.ue()? as usize;
                    more = run == 0 || r.bit_pos() < end;
                    for _ in 0..run {
                        if addr >= total {
                            return Err(Error::Invalid("mb_skip_run past the last macroblock"));
                        }
                        self.set_mb(addr)?;
                        self.decode_skip()?;
                        addr += 1;
                    }
                }
                if more {
                    if addr >= total {
                        return Err(Error::Invalid("slice runs past the last macroblock"));
                    }
                    self.set_mb(addr)?;
                    self.decode_mb(&mut ent)?;
                    addr += 1;
                }
                let Ent::Cavlc(r) = &ent else { unreachable!() };
                if r.bit_pos() >= end {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Move to macroblock `addr` and find its neighbours. Each macroblock is
    /// contained in exactly one slice (6.3; redundant pictures are rejected),
    /// so a second copy is damage. Decoding it would also change rows that
    /// other threads may already be predicting from.
    #[inline]
    fn set_mb(&mut self, addr: usize) -> Result<()> {
        let infos = &self.cur.mb_infos;
        if infos[addr].decoded() {
            return Err(Error::Invalid("macroblock coded twice in one picture"));
        }
        let w = self.width_mbs;
        if addr != self.addr {
            // The first macroblock of a slice was located by `decode`.
            if addr == self.addr + 1 && self.mb_x + 1 < w {
                self.mb_x += 1;
            } else {
                self.mb_x = addr % w;
                self.mb_y = addr / w;
            }
        }
        self.addr = addr;
        // Macroblocks later in the slice are not decoded, so being in the
        // same slice is all that availability takes.
        let flags = |present: bool, a: usize| {
            if present && infos[a].slice == self.slice_num {
                infos[a].flags
            } else {
                0
            }
        };
        let (left, up, right) = (self.mb_x > 0, addr >= w, self.mb_x + 1 < w);
        let at = |back: usize| addr.wrapping_sub(back);
        self.nb = Neighbours {
            a: at(1),
            b: at(w),
            c: at(w - 1),
            d: at(w + 1),
            flags_a: flags(left, at(1)),
            flags_b: flags(up, at(w)),
            flags_c: flags(up && right, at(w - 1)),
            flags_d: flags(up && left, at(w + 1)),
        };
        Ok(())
    }

    // ------------------------------------------------------------------
    // Macroblock decoding
    // ------------------------------------------------------------------

    /// Record the finished macroblock.
    #[inline]
    fn finish_mb(&mut self, info: MbInfo, edges: (EdgeCtx, EdgeCtx)) {
        (self.left, self.cur.top[self.mb_x]) = edges;
        self.cur.mb_infos[self.addr] = info;
        if self.mb_x + 1 == self.width_mbs {
            self.cur.row_done();
        }
    }

    fn decode_skip(&mut self) -> Result<()> {
        let mut info = MbInfo {
            slice: self.slice_num,
            flags: flag::AVAILABLE | flag::SKIP,
            qp: self.qp as i8,
            qpc: self.qpc.map(|qp| qp as i8),
            ..MbInfo::NONE
        };
        if self.slice_type == 1 {
            info.flags |= flag::DIRECT16;
            self.mb.kind = Kind::Direct;
            self.derive_motion(&mut info)?;
        } else {
            self.skip_motion(&mut info)?;
        }
        self.recon_inter(&info)?;
        self.last_dqp_nonzero = false;
        self.finish_mb(info, (EdgeCtx::NONE, EdgeCtx::NONE));
        Ok(())
    }

    fn decode_mb(&mut self, ent: &mut Ent) -> Result<()> {
        let mut info = MbInfo {
            slice: self.slice_num,
            flags: flag::AVAILABLE,
            ..MbInfo::NONE
        };
        self.mb.qp_delta = 0;
        self.mb.coded = 0;
        self.mb.dc_only = 0;
        match ent {
            Ent::Cavlc(r) => self.parse_cavlc(r, &mut info)?,
            Ent::Cabac(c) => self.parse_cabac(c, &mut info)?,
        }
        if self.mb.kind == Kind::Pcm {
            self.last_dqp_nonzero = false;
            info.qpc = qpc_pair(self.pps, 0).map(|qp| qp as i8);
            info.cbp = 0x2f;
            info.cbf_dc = 7;
            info.nonzero = 0xffff;
            self.recon_pcm();
            let edge = EdgeCtx {
                nz: [16; 4],
                nz_c: [[16; 2]; 2],
                ..EdgeCtx::NONE
            };
            self.finish_mb(info, (edge, edge));
            return Ok(());
        }
        self.last_dqp_nonzero = self.mb.qp_delta != 0;
        info.qp = self.qp as i8;
        info.qpc = self.qpc.map(|qp| qp as i8);
        info.nonzero = self.mb.coded as u16;
        if info.is(flag::TRANSFORM8) {
            // One transform block covers four blocks.
            let any = info.nonzero;
            info.nonzero = 0;
            for q in [0x0033, 0x00cc, 0x3300, 0xcc00] {
                if any & q != 0 {
                    info.nonzero |= q;
                }
            }
        }
        if info.is(flag::INTRA) {
            self.recon_intra(&info)?;
        } else {
            self.derive_motion(&mut info)?;
            self.recon_inter(&info)?;
            self.residual_luma(&info, false);
            self.residual_chroma(&info);
        }
        let edges = self.edges(&info);
        self.finish_mb(info, edges);
        Ok(())
    }

    /// What the macroblocks to the right and below will ask about this one.
    fn edges(&self, info: &MbInfo) -> (EdgeCtx, EdgeCtx) {
        let mb = &*self.mb;
        let (mut right, mut bottom) = (EdgeCtx::NONE, EdgeCtx::NONE);
        let has_nz = info.cbp != 0 || info.is(flag::INTRA16);
        let has_mvd =
            self.pps.entropy_coding_mode_flag && !info.is(flag::INTRA) && mb.kind != Kind::Direct;
        for k in 0..4 {
            let (r, b) = (cell(3, k as isize), cell(k as isize, 3));
            if has_nz {
                (right.nz[k], bottom.nz[k]) = (mb.nz[r], mb.nz[b]);
            }
            if info.is(flag::INTRA_NXN) {
                (right.modes[k], bottom.modes[k]) = (mb.modes[r], mb.modes[b]);
            }
            if has_mvd {
                for l in 0..2 {
                    right.mvd[l][k] = mb.mvd_abs[l][r];
                    bottom.mvd[l][k] = mb.mvd_abs[l][b];
                }
            }
        }
        for l in 0..2 {
            if info.cbp >> 4 == 2 {
                right.nz_c[l] = [mb.nz_c[l][6], mb.nz_c[l][10]];
                bottom.nz_c[l] = [mb.nz_c[l][9], mb.nz_c[l][10]];
            }
            if has_mvd {
                right.ref_gt0[l] = [mb.ref_gt0[l][5], mb.ref_gt0[l][8]];
                bottom.ref_gt0[l] = [mb.ref_gt0[l][7], mb.ref_gt0[l][8]];
            }
        }
        (right, bottom)
    }

    /// mb_qp_delta (7.4.5) sets QPY for this macroblock and the next.
    pub(crate) fn apply_qp_delta(&mut self) -> Result<()> {
        let delta = self.mb.qp_delta;
        if !(-26..=25).contains(&delta) {
            return Err(Error::Invalid("mb_qp_delta out of range"));
        }
        if delta != 0 {
            self.qp = (self.qp + delta + 52) % 52;
            self.qpc = qpc_pair(self.pps, self.qp);
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // mb_type tables
    // ------------------------------------------------------------------

    fn set_intra_type(&mut self, t: u32, info: &mut MbInfo) -> Result<()> {
        info.flags |= flag::INTRA;
        match t {
            0 => {
                self.mb.kind = Kind::I4x4; // may become I8x8 after transform_size_8x8_flag
                info.flags |= flag::INTRA_NXN;
            }
            1..=24 => {
                let v = t - 1;
                self.mb.kind = Kind::I16 {
                    mode: (v % 4) as u8,
                };
                info.flags |= flag::INTRA16;
                info.cbp = (((v / 4) % 3) << 4) as u8 | if t >= 13 { 15 } else { 0 };
            }
            25 => {
                self.mb.kind = Kind::Pcm;
                info.flags |= flag::PCM;
            }
            _ => return Err(Error::Invalid("mb_type out of range")),
        }
        Ok(())
    }

    fn set_p_type(&mut self, t: u32) -> Result<()> {
        self.mb.kind = match t {
            0 => Kind::Inter {
                shape: Shape::S16x16,
                pred: [Pred::L0, Pred::L0],
            },
            1 => Kind::Inter {
                shape: Shape::S16x8,
                pred: [Pred::L0, Pred::L0],
            },
            2 => Kind::Inter {
                shape: Shape::S8x16,
                pred: [Pred::L0, Pred::L0],
            },
            3 => Kind::Sub8x8 { ref0: false },
            4 => Kind::Sub8x8 { ref0: true },
            _ => return Err(Error::Invalid("P mb_type out of range")),
        };
        Ok(())
    }

    fn set_b_type(&mut self, t: u32, info: &mut MbInfo) -> Result<()> {
        use Pred::*;
        const PAIRS: [[Pred; 2]; 9] = [
            [L0, L0],
            [L1, L1],
            [L0, L1],
            [L1, L0],
            [L0, Bi],
            [L1, Bi],
            [Bi, L0],
            [Bi, L1],
            [Bi, Bi],
        ];
        self.mb.kind = match t {
            0 => {
                info.flags |= flag::DIRECT16;
                Kind::Direct
            }
            1 => Kind::Inter {
                shape: Shape::S16x16,
                pred: [L0, L0],
            },
            2 => Kind::Inter {
                shape: Shape::S16x16,
                pred: [L1, L1],
            },
            3 => Kind::Inter {
                shape: Shape::S16x16,
                pred: [Bi, Bi],
            },
            4..=21 => Kind::Inter {
                shape: if t % 2 == 0 {
                    Shape::S16x8
                } else {
                    Shape::S8x16
                },
                pred: PAIRS[((t - 4) / 2) as usize],
            },
            22 => Kind::Sub8x8 { ref0: false },
            _ => return Err(Error::Invalid("B mb_type out of range")),
        };
        Ok(())
    }

    fn sub_type(&self, t: u32) -> Result<Sub> {
        if self.slice_type == 0 {
            Ok(match t {
                0 => Sub {
                    w: 8,
                    h: 8,
                    pred: Pred::L0,
                },
                1 => Sub {
                    w: 8,
                    h: 4,
                    pred: Pred::L0,
                },
                2 => Sub {
                    w: 4,
                    h: 8,
                    pred: Pred::L0,
                },
                3 => Sub {
                    w: 4,
                    h: 4,
                    pred: Pred::L0,
                },
                _ => return Err(Error::Invalid("P sub_mb_type out of range")),
            })
        } else {
            use Pred::*;
            const T: [(usize, usize, Pred); 13] = [
                (4, 4, Direct),
                (8, 8, L0),
                (8, 8, L1),
                (8, 8, Bi),
                (8, 4, L0),
                (4, 8, L0),
                (8, 4, L1),
                (4, 8, L1),
                (8, 4, Bi),
                (4, 8, Bi),
                (4, 4, L0),
                (4, 4, L1),
                (4, 4, Bi),
            ];
            let &(w, h, pred) = T
                .get(t as usize)
                .ok_or(Error::Invalid("B sub_mb_type out of range"))?;
            Ok(Sub { w, h, pred })
        }
    }

    /// Number of mb partitions, for all types but [`Kind::Sub8x8`].
    pub(crate) fn parts(&self) -> (usize, [Pred; 2]) {
        match self.mb.kind {
            Kind::Inter {
                shape: Shape::S16x16,
                pred,
            } => (1, pred),
            Kind::Inter { pred, .. } => (2, pred),
            _ => (0, [Pred::Direct; 2]),
        }
    }

    /// Partition rectangle (x, y, w, h) inside the macroblock.
    pub(crate) fn part_rect(&self, p: usize) -> (usize, usize, usize, usize) {
        match self.mb.kind {
            Kind::Inter {
                shape: Shape::S16x8,
                ..
            } => (0, 8 * p, 16, 8),
            Kind::Inter {
                shape: Shape::S8x16,
                ..
            } => (8 * p, 0, 8, 16),
            Kind::Inter { .. } => (0, 0, 16, 16),
            _ => (8 * (p % 2), 8 * (p / 2), 8, 8),
        }
    }

    pub(crate) fn sub_rect(&self, p: usize, s: usize) -> (usize, usize, usize, usize) {
        let sub = self.mb.subs[p];
        let per_row = 8 / sub.w;
        (
            8 * (p % 2) + (s % per_row) * sub.w,
            8 * (p / 2) + (s / per_row) * sub.h,
            sub.w,
            sub.h,
        )
    }

    fn no_sub_lt_8x8(&self) -> bool {
        self.mb.subs.iter().all(|s| {
            if s.pred == Pred::Direct {
                self.sps.direct_8x8_inference_flag
            } else {
                s.whole()
            }
        })
    }

    fn num_ref(&self, list: usize) -> usize {
        let n = if list == 0 {
            self.sh.num_ref_idx_l0_active_minus1
        } else {
            self.sh.num_ref_idx_l1_active_minus1
        };
        n as usize + 1
    }

    fn transform8_allowed(&self) -> bool {
        self.pps.transform_8x8_mode_flag
            && match self.mb.kind {
                Kind::Sub8x8 { .. } => self.no_sub_lt_8x8(),
                Kind::Direct => self.sps.direct_8x8_inference_flag,
                Kind::Inter { .. } => true,
                _ => false,
            }
    }

    /// Intra4x4PredMode or Intra8x8PredMode of the block at grid cell `at`,
    /// `n` cells wide (8.3.1.1, 8.3.2.1), given rem_intra_pred_mode if
    /// prev_intra_pred_mode_flag is 0.
    #[inline]
    fn intra_mode(&mut self, at: usize, n: usize, rem: Option<i8>) {
        let modes = &mut self.mb.modes;
        // Without an available neighbour both predict DC.
        let pred = match modes[at - 1].min(modes[at - GRID]) {
            -1 => 2,
            mode => mode,
        };
        let mode = match rem {
            None => pred,
            Some(rem) => rem + (rem >= pred) as i8,
        };
        fill(modes, at, n, n, mode);
    }

    /// Put the neighbours' modes around the macroblock.
    fn load_modes(&mut self) {
        let mode_of = |flags: u16, stored: i8| {
            let intra_only = self.pps.constrained_intra_pred_flag && flags & flag::INTRA == 0;
            if flags == 0 || intra_only {
                -1
            } else {
                stored
            }
        };
        let top = &self.cur.top[self.mb_x];
        for k in 0..4 {
            self.mb.modes[cell(-1, k as isize)] = mode_of(self.nb.flags_a, self.left.modes[k]);
            self.mb.modes[cell(k as isize, -1)] = mode_of(self.nb.flags_b, top.modes[k]);
        }
    }

    // ------------------------------------------------------------------
    // CAVLC macroblock layer
    // ------------------------------------------------------------------

    fn parse_cavlc(&mut self, r: &mut BitReader, info: &mut MbInfo) -> Result<()> {
        let t = r.ue()?;
        match self.slice_type {
            2 => self.set_intra_type(t, info)?,
            0 if t < 5 => self.set_p_type(t)?,
            0 => self.set_intra_type(t - 5, info)?,
            _ if t < 23 => self.set_b_type(t, info)?,
            _ => self.set_intra_type(t - 23, info)?,
        }
        if self.mb.kind == Kind::Pcm {
            while !r.byte_aligned() {
                if r.bit()? != 0 {
                    return Err(Error::Invalid("pcm_alignment_zero_bit not zero"));
                }
            }
            let n = if self.chroma { 384 } else { 256 };
            for k in 0..n {
                self.mb.pcm[k] = r.u(8)? as u8;
            }
            return Ok(());
        }
        let te = |r: &mut BitReader, n: usize| -> Result<i8> {
            let v = if n > 1 { vlc::te(r, n as u32 - 1)? } else { 0 };
            if v as usize >= n {
                return Err(Error::Invalid("ref_idx out of range"));
            }
            Ok(v as i8)
        };
        if let Kind::Sub8x8 { ref0 } = self.mb.kind {
            for p in 0..4 {
                self.mb.subs[p] = self.sub_type(r.ue()?)?;
            }
            for list in 0..2 {
                for p in 0..4 {
                    if self.mb.subs[p].pred.uses(list) {
                        let n = if ref0 { 1 } else { self.num_ref(list) };
                        self.mb.ref_idx[list][p] = te(r, n)?;
                    }
                }
            }
            for list in 0..2 {
                for p in 0..4 {
                    let s = self.mb.subs[p];
                    if s.pred.uses(list) {
                        for k in 0..s.count() {
                            self.mb.mvd[list][p * 4 + k] = [r.se()?, r.se()?];
                        }
                    }
                }
            }
        } else if info.is(flag::INTRA) {
            if info.is(flag::INTRA_NXN) {
                let mut n = 1;
                if self.pps.transform_8x8_mode_flag && r.bit()? == 1 {
                    info.flags |= flag::TRANSFORM8;
                    self.mb.kind = Kind::I8x8;
                    n = 2;
                }
                self.load_modes();
                for z in (0..16).step_by(n * n) {
                    let rem = if r.bit()? == 1 {
                        None
                    } else {
                        Some(r.u(3)? as i8)
                    };
                    self.intra_mode(cell_of(crate::mbinfo::ZORDER_TO_RASTER[z]), n, rem);
                }
            }
            if self.chroma {
                let m = r.ue()?;
                if m > 3 {
                    return Err(Error::Invalid("intra_chroma_pred_mode > 3"));
                }
                info.chroma_pred_mode = m as u8;
            }
        } else {
            let (n, preds) = self.parts();
            for list in 0..2 {
                for (p, pred) in preds[..n].iter().enumerate() {
                    if pred.uses(list) {
                        self.mb.ref_idx[list][p] = te(r, self.num_ref(list))?;
                    }
                }
            }
            for list in 0..2 {
                for (p, pred) in preds[..n].iter().enumerate() {
                    if pred.uses(list) {
                        self.mb.mvd[list][p * 4] = [r.se()?, r.se()?];
                    }
                }
            }
        }
        if !info.is(flag::INTRA16) {
            let code = r.ue()? as usize;
            let intra = info.is(flag::INTRA);
            let table: &[u8] = match (self.chroma, intra) {
                (true, true) => &CBP_INTRA,
                (true, false) => &CBP_INTER,
                (false, true) => &CBP_INTRA_MONO,
                (false, false) => &CBP_INTER_MONO,
            };
            info.cbp = *table
                .get(code)
                .ok_or(Error::Invalid("coded_block_pattern out of range"))?;
            if info.cbp & 15 != 0 && self.transform8_allowed() && r.bit()? == 1 {
                info.flags |= flag::TRANSFORM8;
            }
        }
        if info.cbp != 0 || info.is(flag::INTRA16) {
            self.mb.qp_delta = r.se()?;
            self.apply_qp_delta()?;
            self.residual_cavlc(r, info)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // CABAC macroblock layer (9.3)
    // ------------------------------------------------------------------

    /// How many of the neighbours A and B are available and lack `flags`.
    #[inline]
    fn without(&self, flags: u16) -> usize {
        let lacks = |f: u16| (f != 0 && f & flags == 0) as usize;
        lacks(self.nb.flags_a) + lacks(self.nb.flags_b)
    }

    #[inline]
    fn cabac_skip_flag(&self, c: &mut Cabac) -> bool {
        let base = if self.slice_type == 1 { 24 } else { 11 };
        c.decision(base + self.without(flag::SKIP)) == 1
    }

    fn cabac_mb_type_i(&self, c: &mut Cabac, prefix_ctx: bool, off: usize) -> u32 {
        if prefix_ctx {
            // I slice: ctxIdxOffset 3.
            if c.decision(3 + self.without(flag::INTRA_NXN)) == 0 {
                return 0;
            }
            if c.terminate() == 1 {
                return 25;
            }
            let luma = c.decision(3 + 3);
            let chroma_nz = c.decision(3 + 4);
            let chroma = if chroma_nz == 1 {
                1 + c.decision(3 + 5)
            } else {
                0
            };
            let hi = c.decision(3 + 6);
            let lo = c.decision(3 + 7);
            1 + (hi * 2 + lo) + 4 * chroma + 12 * luma
        } else {
            if c.decision(off) == 0 {
                return 0;
            }
            if c.terminate() == 1 {
                return 25;
            }
            let luma = c.decision(off + 1);
            let chroma_nz = c.decision(off + 2);
            let chroma = if chroma_nz == 1 {
                1 + c.decision(off + 2)
            } else {
                0
            };
            let hi = c.decision(off + 3);
            let lo = c.decision(off + 3);
            1 + (hi * 2 + lo) + 4 * chroma + 12 * luma
        }
    }

    fn cabac_mb_type(&mut self, c: &mut Cabac, info: &mut MbInfo) -> Result<()> {
        match self.slice_type {
            2 => {
                let t = self.cabac_mb_type_i(c, true, 3);
                self.set_intra_type(t, info)
            }
            0 => {
                if c.decision(14) == 1 {
                    let t = self.cabac_mb_type_i(c, false, 17);
                    return self.set_intra_type(t, info);
                }
                let t = if c.decision(15) == 0 {
                    if c.decision(16) == 0 {
                        0
                    } else {
                        3
                    }
                } else if c.decision(17) == 1 {
                    1
                } else {
                    2
                };
                self.set_p_type(t)
            }
            _ => {
                if c.decision(27 + self.without(flag::DIRECT16)) == 0 {
                    return self.set_b_type(0, info);
                }
                if c.decision(27 + 3) == 0 {
                    let t = 1 + c.decision(27 + 5);
                    return self.set_b_type(t, info);
                }
                let b2 = c.decision(27 + 4);
                let t = if b2 == 0 {
                    let b3 = c.decision(27 + 5);
                    let b4 = c.decision(27 + 5);
                    let b5 = c.decision(27 + 5);
                    3 + (b3 << 2 | b4 << 1 | b5)
                } else {
                    let b3 = c.decision(27 + 5);
                    let b4 = c.decision(27 + 5);
                    match (b3, b4) {
                        (1, 1) => {
                            if c.decision(27 + 5) == 0 {
                                11
                            } else {
                                22
                            }
                        }
                        (1, 0) => {
                            if c.decision(27 + 5) == 1 {
                                let t = self.cabac_mb_type_i(c, false, 32);
                                return self.set_intra_type(t, info);
                            }
                            20 + c.decision(27 + 5)
                        }
                        _ => {
                            let b5 = c.decision(27 + 5);
                            let b6 = c.decision(27 + 5);
                            12 + (b4 << 2 | b5 << 1 | b6)
                        }
                    }
                };
                self.set_b_type(t, info)
            }
        }
    }

    fn cabac_sub_type(&self, c: &mut Cabac) -> Result<Sub> {
        let t = if self.slice_type == 0 {
            if c.decision(21) == 1 {
                0
            } else if c.decision(22) == 0 {
                1
            } else if c.decision(23) == 1 {
                2
            } else {
                3
            }
        } else if c.decision(36) == 0 {
            0
        } else if c.decision(37) == 0 {
            1 + c.decision(39)
        } else if c.decision(38) == 0 {
            let b3 = c.decision(39);
            let b4 = c.decision(39);
            3 + (b3 << 1 | b4)
        } else if c.decision(39) == 1 {
            11 + c.decision(39)
        } else {
            let b4 = c.decision(39);
            let b5 = c.decision(39);
            7 + (b4 << 1 | b5)
        };
        self.sub_type(t)
    }

    /// ref_idx of the partition whose first 8x8 block is `at` in the 3 wide
    /// grid of 8x8 blocks.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn cabac_ref_idx(&self, c: &mut Cabac, list: usize, at: usize) -> Result<i8> {
        let n = self.num_ref(list);
        if n <= 1 {
            return Ok(0);
        }
        let gt0 = &self.mb.ref_gt0[list];
        let mut v = 0;
        if c.decision(54 + (gt0[at - 1] + 2 * gt0[at - 3]) as usize) == 1 {
            v = 1;
            if c.decision(54 + 4) == 1 {
                v = 2;
                while c.decision(54 + 5) == 1 {
                    v += 1;
                    if v > 32 {
                        return Err(Error::Invalid("ref_idx too large"));
                    }
                }
            }
        }
        if v as usize >= n {
            return Err(Error::Invalid("ref_idx out of range"));
        }
        Ok(v)
    }

    /// mvd of the partition at (x, y), w x h blocks.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn cabac_mvd(
        &mut self,
        c: &mut Cabac,
        list: usize,
        (x, y, w, h): (usize, usize, usize, usize),
    ) -> Result<[i32; 2]> {
        let at = cell_of(y + x / 4);
        let grid = &mut self.mb.mvd_abs[list];
        let (a, b) = (grid[at - 1], grid[at - GRID]);
        let mut mvd = [0; 2];
        for (comp, v) in mvd.iter_mut().enumerate() {
            let sum = a[comp] as u32 + b[comp] as u32;
            let base = if comp == 0 { 40 } else { 47 };
            *v = cabac_mvd_comp(c, base, (sum > 2) as usize + (sum > 32) as usize)?;
        }
        let abs = mvd.map(|v| v.unsigned_abs().min(255) as u8);
        fill(grid, at, w / 4, h / 4, abs);
        Ok(mvd)
    }

    #[cfg_attr(target_arch = "x86_64", inline(always))]
    fn cabac_cbp(&self, c: &mut Cabac, info: &mut MbInfo) {
        // An unavailable neighbour counts as having luma coefficients and no
        // chroma ones.
        let cbp_of = |flags: u16, a: usize| {
            if flags == 0 {
                0x0f
            } else {
                self.cur.mb_infos[a].cbp as usize
            }
        };
        let a = cbp_of(self.nb.flags_a, self.nb.a);
        let b = cbp_of(self.nb.flags_b, self.nb.b);
        let zero = |cbp: usize, bit: usize| !cbp >> bit & 1;
        let mut luma = c.decision(73 + zero(a, 1) + 2 * zero(b, 2)) as usize;
        luma |= (c.decision(73 + zero(luma, 0) + 2 * zero(b, 3)) as usize) << 1;
        luma |= (c.decision(73 + zero(a, 3) + 2 * zero(luma, 0)) as usize) << 2;
        luma |= (c.decision(73 + zero(luma, 2) + 2 * zero(luma, 1)) as usize) << 3;
        let mut chroma = 0;
        if self.chroma {
            let (a, b) = (a >> 4, b >> 4);
            if c.decision(77 + (a != 0) as usize + 2 * (b != 0) as usize) == 1 {
                chroma = 1 + c.decision(77 + 4 + (a == 2) as usize + 2 * (b == 2) as usize) as u8;
            }
        }
        info.cbp = luma as u8 | chroma << 4;
    }

    fn cabac_transform8(&self, c: &mut Cabac) -> bool {
        let has = |f: u16| (f & flag::TRANSFORM8 != 0) as usize;
        c.decision(399 + has(self.nb.flags_a) + has(self.nb.flags_b)) == 1
    }

    /// Put the neighbours' ref_idx flags and mvd around the macroblock.
    fn load_mvd(&mut self) {
        let edges = [
            (self.nb.flags_a, &self.left),
            (self.nb.flags_b, &self.cur.top[self.mb_x]),
        ]
        .map(|(flags, edge)| if flags == 0 { &EdgeCtx::NONE } else { edge });
        for l in 0..if self.slice_type == 1 { 2 } else { 1 } {
            let [a, b] = edges;
            let grid = &mut self.mb.mvd_abs[l];
            *grid = [[0; 2]; CELLS];
            grid[cell(0, -1)..][..4].copy_from_slice(&b.mvd[l]);
            for k in 0..4 {
                grid[cell(-1, k as isize)] = a.mvd[l][k];
            }
            let (a, b) = (a.ref_gt0[l], b.ref_gt0[l]);
            self.mb.ref_gt0[l] = [0, b[0], b[1], a[0], 0, 0, a[1], 0, 0];
        }
    }

    versions! {
        fn parse_cabac / parse_cabac_as(&mut self, c: &mut Cabac, info: &mut MbInfo) -> Result<()>
    }

    #[inline(always)]
    fn parse_cabac_as<const AVX2: bool>(&mut self, c: &mut Cabac, info: &mut MbInfo) -> Result<()> {
        self.cabac_mb_type(c, info)?;
        if self.mb.kind == Kind::Pcm {
            // pcm samples start at the next byte boundary after the
            // terminating bin; the engine restarts after them (9.3.1.2).
            let start = c.position().div_ceil(8);
            let n = if self.chroma { 384 } else { 256 };
            let samples = c.data().get(start..start + n);
            self.mb.pcm[..n].copy_from_slice(samples.ok_or(Error::UnexpectedEof)?);
            c.set_position((start + n) * 8);
            return c.start();
        }
        match self.mb.kind {
            Kind::Sub8x8 { .. } => {
                for p in 0..4 {
                    self.mb.subs[p] = self.cabac_sub_type(c)?;
                }
                self.load_mvd();
                for list in 0..2 {
                    for p in 0..4 {
                        if self.mb.subs[p].pred.uses(list) {
                            let at = 4 + p % 2 + 3 * (p / 2);
                            let v = self.cabac_ref_idx(c, list, at)?;
                            self.mb.ref_idx[list][p] = v;
                            self.mb.ref_gt0[list][at] = (v > 0) as u8;
                        }
                    }
                }
                for list in 0..2 {
                    for p in 0..4 {
                        let s = self.mb.subs[p];
                        if s.pred.uses(list) {
                            for k in 0..s.count() {
                                let rect = self.sub_rect(p, k);
                                self.mb.mvd[list][p * 4 + k] = self.cabac_mvd(c, list, rect)?;
                            }
                        }
                    }
                }
            }
            Kind::Inter { .. } => {
                self.load_mvd();
                let (n, preds) = self.parts();
                for list in 0..2 {
                    for (p, pred) in preds[..n].iter().enumerate() {
                        if pred.uses(list) {
                            let (x, y, w, h) = self.part_rect(p);
                            let at = 4 + x / 8 + 3 * (y / 8);
                            let v = self.cabac_ref_idx(c, list, at)?;
                            self.mb.ref_idx[list][p] = v;
                            for row in 0..h / 8 {
                                self.mb.ref_gt0[list][at + 3 * row..][..w / 8].fill((v > 0) as u8);
                            }
                        }
                    }
                }
                for list in 0..2 {
                    for (p, pred) in preds[..n].iter().enumerate() {
                        if pred.uses(list) {
                            let rect = self.part_rect(p);
                            self.mb.mvd[list][p * 4] = self.cabac_mvd(c, list, rect)?;
                        }
                    }
                }
            }
            Kind::Direct => {}
            _ => {
                if info.is(flag::INTRA_NXN) {
                    let mut n = 1;
                    if self.pps.transform_8x8_mode_flag && self.cabac_transform8(c) {
                        info.flags |= flag::TRANSFORM8;
                        self.mb.kind = Kind::I8x8;
                        n = 2;
                    }
                    self.load_modes();
                    for z in (0..16).step_by(n * n) {
                        let rem = if c.decision(68) == 1 {
                            None
                        } else {
                            let (b0, b1) = (c.decision(69), c.decision(69));
                            Some((b0 | b1 << 1 | c.decision(69) << 2) as i8)
                        };
                        self.intra_mode(cell_of(crate::mbinfo::ZORDER_TO_RASTER[z]), n, rem);
                    }
                }
                if self.chroma {
                    self.cabac_chroma_mode(c, info);
                }
            }
        }
        if !info.is(flag::INTRA16) {
            self.cabac_cbp(c, info);
            if info.cbp & 15 != 0 && self.transform8_allowed() && self.cabac_transform8(c) {
                info.flags |= flag::TRANSFORM8;
            }
        }
        if info.cbp != 0 || info.is(flag::INTRA16) {
            // mb_qp_delta (9.3.2.7, 9.3.3.1.1.5).
            let mut k = 0i32;
            if c.decision(60 + self.last_dqp_nonzero as usize) == 1 {
                k = 1;
                if c.decision(60 + 2) == 1 {
                    k = 2;
                    while c.decision(60 + 3) == 1 {
                        k += 1;
                        if k > 102 {
                            return Err(Error::Invalid("mb_qp_delta too large"));
                        }
                    }
                }
            }
            self.mb.qp_delta = if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) };
            self.apply_qp_delta()?;
            self.residual_cabac::<AVX2>(c, info)?;
        }
        Ok(())
    }

    fn cabac_chroma_mode(&self, c: &mut Cabac, info: &mut MbInfo) {
        // Only intra macroblocks other than I_PCM have a mode that is not 0.
        let cond = |flags: u16, a: usize| {
            (flags != 0 && self.cur.mb_infos[a].chroma_pred_mode != 0) as usize
        };
        let inc = cond(self.nb.flags_a, self.nb.a) + cond(self.nb.flags_b, self.nb.b);
        let mut m = 0;
        if c.decision(64 + inc) == 1 {
            m = 1;
            if c.decision(67) == 1 {
                m = 2 + c.decision(67) as u8;
            }
        }
        info.chroma_pred_mode = m;
    }
}

/// One component of an mvd (UEG3 with signedValFlag 1 and uCoff 9, 9.3.2.3).
#[cfg_attr(not(target_arch = "x86_64"), inline)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn cabac_mvd_comp(c: &mut Cabac, base: usize, inc: usize) -> Result<i32> {
    if c.decision(base + inc) == 0 {
        return Ok(0);
    }
    let mut v = 1;
    while v < 9 && c.decision(base + [3, 4, 5, 6, 6, 6, 6, 6][v - 1]) == 1 {
        v += 1;
    }
    let mut v = v as i32;
    if v >= 9 {
        let suffix = c.engine.exp_golomb(3);
        v += suffix.ok_or(Error::Invalid("mvd suffix too long"))?;
    }
    Ok(c.engine.bypass_sign(v))
}

/// DistScaleFactor (8-197, 8-201) of the current picture between two
/// references, or None where it does not apply: the pictures have the same
/// order count, or the list 0 picture is a long term one.
fn dist_scale_factor(poc: i32, r0: &RefPic, r1: &RefPic) -> Option<i32> {
    let td = r1.poc.saturating_sub(r0.poc).clamp(-128, 127);
    if td == 0 || r0.long_term {
        return None;
    }
    let tb = poc.saturating_sub(r0.poc).clamp(-128, 127);
    let tx = (16384 + (td / 2).abs()) / td;
    Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
}

fn qpc_pair(pps: &Pps, qp: i32) -> [usize; 2] {
    [
        pps.chroma_qp_index_offset,
        pps.second_chroma_qp_index_offset,
    ]
    .map(|offset| chroma_qp(qp + offset) as usize)
}

/// SliceQPY = 26 + pic_init_qp_minus26 + slice_qp_delta, 0 to 51 for
/// 8-bit luma (7.4.3).
pub(crate) fn slice_qp(pps: &Pps, slice_qp_delta: i32) -> Result<i32> {
    match (26 + pps.pic_init_qp_minus26).checked_add(slice_qp_delta) {
        Some(qp @ 0..=51) => Ok(qp),
        _ => Err(Error::Invalid("SliceQPY out of range")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chroma_qp_table() {
        assert_eq!(chroma_qp(29), 29);
        assert_eq!(chroma_qp(30), 29);
        assert_eq!(chroma_qp(39), 35);
        assert_eq!(chroma_qp(51), 39);
    }

    #[test]
    fn cbp_tables_are_permutations() {
        let mut a = CBP_INTRA.to_vec();
        a.sort();
        assert_eq!(a, (0..48).collect::<Vec<u8>>());
        let mut b = CBP_INTER.to_vec();
        b.sort();
        assert_eq!(b, (0..48).collect::<Vec<u8>>());
    }
}
