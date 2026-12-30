//! Slice data and macroblock layer decoding for progressive frames
//! (H.264 7.3.4, 7.3.5, 8.3, 8.4, 8.5, 9.2, 9.3): CAVLC and CABAC
//! parsing, intra mode / motion vector derivation (including spatial
//! and temporal direct prediction), and reconstruction prior to
//! deblocking.

use std::sync::Arc;

use crate::bitreader::BitReader;
use crate::cabac::Cabac;
use crate::decoder::{CurrentPicture, SliceHeader};
use crate::error::{Error, Result};
use crate::inter::{self, Weight};
use crate::intra::{self, Edge4, Edge8};
use crate::mbinfo::{quad_of, MbInfo, RASTER_TO_ZORDER, ZORDER_TO_RASTER};
use crate::param::{Pps, Sps};
use crate::transform::{self, LevelScale, ZIGZAG_4X4, ZIGZAG_8X8};
use crate::vlc;

/// Largest coefficient level of 8-bit video, 2^(7 + bitDepth) - 1
/// (8.5.12 and 8.5.13; the smallest is -MAX_LEVEL - 1).
pub const MAX_LEVEL: i32 = (1 << 15) - 1;

/// One entry of a reference picture list.
#[derive(Clone, Debug)]
pub struct RefPic {
    pub pic: Arc<crate::shared::SharedPicture>,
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
enum Pred {
    L0,
    L1,
    Bi,
    Direct,
}

impl Pred {
    fn uses(self, list: usize) -> bool {
        match self {
            Pred::L0 => list == 0,
            Pred::L1 => list == 1,
            Pred::Bi => true,
            Pred::Direct => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    S16x16,
    S16x8,
    S8x16,
}

#[derive(Clone, Copy, Debug)]
struct Sub {
    /// Sub-macroblock partition size in luma samples.
    w: usize,
    h: usize,
    pred: Pred,
}

impl Sub {
    const DIRECT: Sub = Sub {
        w: 4,
        h: 4,
        pred: Pred::Direct,
    };
    fn count(&self) -> usize {
        (8 / self.w) * (8 / self.h)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    I4x4,
    I8x8,
    I16 {
        mode: u8,
    },
    Pcm,
    PSkip,
    BSkip,
    /// 16x16 / 16x8 / 8x16 inter, and B_Direct_16x16 (both preds Direct).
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

/// Significance / last context increments for 8x8 frame blocks (Table 9-43).
const SIG8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8,
    7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14, 10, 9, 11, 12,
    13, 11, 14, 10, 12,
];
const LAST8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// Parsed macroblock syntax (everything needed for reconstruction
/// that is not kept in [`MbInfo`]).
struct MbData {
    kind: Kind,
    subs: [Sub; 4],
    prev_mode: [bool; 16],
    rem_mode: [u8; 16],
    /// ref_idx per mbPartIdx and list.
    ref_idx: [[i8; 4]; 2],
    /// mvd per (mbPartIdx * 4 + subMbPartIdx) and list.
    mvd: [[[i32; 2]; 16]; 2],
    qp_delta: i32,
    /// Luma 4x4 coefficients per z-order block, raster positions.
    luma: [[i32; 16]; 16],
    luma8: [[i32; 64]; 4],
    dc: [i32; 16],
    cdc: [[i32; 4]; 2],
    cac: [[[i32; 16]; 4]; 2],
    pcm: [u8; 384],
    /// Coefficient arrays hold data from a previous macroblock.
    coeffs_dirty: bool,
}

impl MbData {
    fn new() -> Box<MbData> {
        Box::new(MbData {
            kind: Kind::PSkip,
            subs: [Sub::DIRECT; 4],
            prev_mode: [false; 16],
            rem_mode: [0; 16],
            ref_idx: [[0; 4]; 2],
            mvd: [[[0; 2]; 16]; 2],
            qp_delta: 0,
            luma: [[0; 16]; 16],
            luma8: [[0; 64]; 4],
            dc: [0; 16],
            cdc: [[0; 4]; 2],
            cac: [[[0; 16]; 4]; 2],
            pcm: [0; 384],
            coeffs_dirty: false,
        })
    }

    fn clear(&mut self) {
        self.subs = [Sub::DIRECT; 4];
        self.prev_mode = [false; 16];
        self.rem_mode = [0; 16];
        self.ref_idx = [[0; 4]; 2];
        self.mvd = [[[0; 2]; 16]; 2];
        self.qp_delta = 0;
        if self.coeffs_dirty {
            self.luma = [[0; 16]; 16];
            self.luma8 = [[0; 64]; 4];
            self.dc = [0; 16];
            self.cdc = [[0; 4]; 2];
            self.cac = [[[0; 16]; 4]; 2];
            self.coeffs_dirty = false;
        }
    }
}

/// Neighbouring macroblock reference: the current one or a stored one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Nb {
    Cur,
    At(usize),
}

/// Motion of a neighbouring partition (8.4.1.3.2).
#[derive(Clone, Copy)]
struct NbMotion {
    avail: bool,
    ref_idx: i32,
    mv: [i32; 2],
}

const NB_NONE: NbMotion = NbMotion {
    avail: false,
    ref_idx: -1,
    mv: [0, 0],
};

enum Ent<'b> {
    Cavlc(BitReader<'b>),
    Cabac(Cabac<'b>),
}

pub struct SliceDecoder<'a> {
    cur: &'a mut CurrentPicture,
    sh: &'a SliceHeader,
    sps: Sps,
    pps: Pps,
    slice_num: u32,
    slice_type: u32,
    refs: [Vec<RefPic>; 2],
    /// Explicit weights per list and refIdx: [luma, Cb, Cr].
    weights: [Vec<[Weight; 3]>; 2],
    explicit: bool,
    implicit: bool,
    ls: LevelScale,
    width_mbs: usize,
    height_mbs: usize,
    mb_x: usize,
    mb_y: usize,
    addr: usize,
    qp: i32,
    last_dqp_nonzero: bool,
    chroma: bool,
    mb: Box<MbData>,
}

impl<'a> SliceDecoder<'a> {
    pub fn new(
        cur: &'a mut CurrentPicture,
        sh: &'a SliceHeader,
        sps: Sps,
        pps: Pps,
        slice_num: u32,
        refs: [Vec<RefPic>; 2],
    ) -> Result<SliceDecoder<'a>> {
        if sps.chroma_format_idc > 1 {
            return Err(Error::Unsupported("chroma_format_idc 2/3 (4:2:2 / 4:4:4)"));
        }
        let (lists4, lists8) = pps.scaling_matrices(&sps);
        let ls = LevelScale::new(&lists4, &lists8);
        let slice_type = sh.slice_type;
        let explicit = (slice_type == 0 && pps.weighted_pred_flag)
            || (slice_type == 1 && pps.weighted_bipred_idc == 1);
        let implicit = slice_type == 1 && pps.weighted_bipred_idc == 2;
        let mut weights: [Vec<[Weight; 3]>; 2] = [Vec::new(), Vec::new()];
        if explicit {
            for list in 0..2 {
                let table = if list == 0 {
                    &sh.pred_weight_l0
                } else {
                    &sh.pred_weight_l1
                };
                for w in table {
                    let ld = sh.luma_log2_weight_denom;
                    let cd = sh.chroma_log2_weight_denom;
                    let luma = if w.luma_flag {
                        Weight {
                            w: w.luma_weight,
                            o: w.luma_offset,
                            log_wd: ld,
                        }
                    } else {
                        Weight {
                            w: 1 << ld,
                            o: 0,
                            log_wd: ld,
                        }
                    };
                    let mut c = [Weight {
                        w: 1 << cd,
                        o: 0,
                        log_wd: cd,
                    }; 2];
                    if w.chroma_flag {
                        for k in 0..2 {
                            c[k] = Weight {
                                w: w.chroma_weight[k],
                                o: w.chroma_offset[k],
                                log_wd: cd,
                            };
                        }
                    }
                    weights[list].push([luma, c[0], c[1]]);
                }
            }
        }
        let width_mbs = cur.width_mbs;
        let height_mbs = cur.height_mbs;
        let qp = slice_qp(&pps, sh.slice_qp_delta)?;
        if sps.chroma_format_idc != cur.sps.chroma_format_idc
            || sps.width_mbs() != cur.width_mbs
            || sps.frame_height_mbs() != cur.height_mbs
        {
            return Err(Error::Invalid(
                "slice parameter sets do not match the current picture",
            ));
        }
        let chroma = sps.chroma_format_idc == 1;
        Ok(SliceDecoder {
            cur,
            sh,
            sps,
            pps,
            slice_num,
            slice_type,
            refs,
            weights,
            explicit,
            implicit,
            ls,
            width_mbs,
            height_mbs,
            mb_x: 0,
            mb_y: 0,
            addr: 0,
            qp,
            last_dqp_nonzero: false,
            chroma,
            mb: MbData::new(),
        })
    }

    /// Decode the slice data starting at RBSP bit `bit_pos`.
    pub fn decode(&mut self, rbsp: &[u8], bit_pos: usize) -> Result<()> {
        let total = self.width_mbs * self.height_mbs;
        let mut addr = self.sh.first_mb_in_slice as usize;
        if addr >= total {
            return Err(Error::Invalid("first_mb_in_slice out of range"));
        }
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
                let skip = if self.slice_type != 2 {
                    let Ent::Cabac(c) = &mut ent else {
                        unreachable!()
                    };
                    self.cabac_skip_flag(c)
                } else {
                    false
                };
                if skip {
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
            let mut ent = Ent::Cavlc(r);
            loop {
                let mut more = true;
                if self.slice_type != 2 {
                    let Ent::Cavlc(r) = &mut ent else {
                        unreachable!()
                    };
                    let run = r.ue()? as usize;
                    for _ in 0..run {
                        if addr >= total {
                            return Err(Error::Invalid("mb_skip_run past the last macroblock"));
                        }
                        self.set_mb(addr)?;
                        self.decode_skip()?;
                        addr += 1;
                    }
                    if run > 0 {
                        let Ent::Cavlc(r) = &ent else { unreachable!() };
                        more = r.more_rbsp_data();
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
                if !r.more_rbsp_data() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Move to macroblock `addr`. Each macroblock is contained in exactly
    /// one slice (6.3; redundant pictures are rejected), so a second copy
    /// is damage. Decoding it would also change rows that other threads may
    /// already be predicting from.
    fn set_mb(&mut self, addr: usize) -> Result<()> {
        if self.cur.mb_infos[addr].decoded() {
            return Err(Error::Invalid("macroblock coded twice in one picture"));
        }
        self.addr = addr;
        self.mb_x = addr % self.width_mbs;
        self.mb_y = addr / self.width_mbs;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Neighbour derivation (6.4.11, frames only)
    // ------------------------------------------------------------------

    fn avail_addr(&self, mx: isize, my: isize) -> Option<usize> {
        if mx < 0 || my < 0 || mx as usize >= self.width_mbs || my as usize >= self.height_mbs {
            return None;
        }
        let a = my as usize * self.width_mbs + mx as usize;
        if a >= self.addr {
            return None;
        }
        if self.cur.mb_infos[a].slice == self.slice_num {
            Some(a)
        } else {
            None
        }
    }

    /// mbAddrA / B / C / D of the current macroblock.
    fn mb_a(&self) -> Option<usize> {
        self.avail_addr(self.mb_x as isize - 1, self.mb_y as isize)
    }
    fn mb_b(&self) -> Option<usize> {
        self.avail_addr(self.mb_x as isize, self.mb_y as isize - 1)
    }
    fn mb_c(&self) -> Option<usize> {
        self.avail_addr(self.mb_x as isize + 1, self.mb_y as isize - 1)
    }
    fn mb_d(&self) -> Option<usize> {
        self.avail_addr(self.mb_x as isize - 1, self.mb_y as isize - 1)
    }

    /// Neighbouring luma location (6.4.12): macroblock and position inside it.
    fn loc(&self, x: i32, y: i32) -> Option<(Nb, usize, usize)> {
        let (nb, xw, yw) = if y < 0 {
            if x < 0 {
                (self.mb_d()?, x + 16, y + 16)
            } else if x < 16 {
                (self.mb_b()?, x, y + 16)
            } else {
                (self.mb_c()?, x - 16, y + 16)
            }
        } else if y < 16 {
            if x < 0 {
                (self.mb_a()?, x + 16, y)
            } else if x < 16 {
                return Some((Nb::Cur, x as usize, y as usize));
            } else {
                return None;
            }
        } else {
            return None;
        };
        Some((Nb::At(nb), xw as usize, yw as usize))
    }

    fn info<'s>(&'s self, cur: &'s MbInfo, nb: Nb) -> &'s MbInfo {
        match nb {
            Nb::Cur => cur,
            Nb::At(a) => &self.cur.mb_infos[a],
        }
    }

    // ------------------------------------------------------------------
    // Macroblock decoding
    // ------------------------------------------------------------------

    fn qpc_pair(&self, qp: i32) -> [i8; 2] {
        [
            chroma_qp(qp + self.pps.chroma_qp_index_offset) as i8,
            chroma_qp(qp + self.pps.second_chroma_qp_index_offset) as i8,
        ]
    }

    fn decode_skip(&mut self) -> Result<()> {
        let mut info = MbInfo {
            slice: self.slice_num,
            skip: true,
            qp: self.qp as i8,
            qpc: self.qpc_pair(self.qp),
            ..MbInfo::default()
        };
        self.mb.clear();
        if self.slice_type == 1 {
            self.mb.kind = Kind::BSkip;
            info.direct16 = true;
        } else {
            self.mb.kind = Kind::PSkip;
        }
        self.derive_motion(&mut info)?;
        self.recon_inter(&info)?;
        self.last_dqp_nonzero = false;
        self.cur.mb_infos[self.addr] = info;
        self.cur.mb_done(self.addr);
        Ok(())
    }

    fn decode_mb(&mut self, ent: &mut Ent) -> Result<()> {
        self.mb.clear();
        let mut info = MbInfo {
            slice: self.slice_num,
            ..MbInfo::default()
        };
        match ent {
            Ent::Cavlc(r) => self.parse_cavlc(r, &mut info)?,
            Ent::Cabac(c) => self.parse_cabac(c, &mut info)?,
        }
        if self.mb.kind == Kind::Pcm {
            self.last_dqp_nonzero = false;
            info.qp = 0;
            info.qpc = self.qpc_pair(0);
            info.nz = [16; 16];
            info.nz_c = [[16; 4]; 2];
            info.cbf_dc = 7;
            info.nonzero = [true; 16];
            self.recon_pcm();
            self.cur.mb_infos[self.addr] = info;
            self.cur.mb_done(self.addr);
            return Ok(());
        }
        let dqp = self.mb.qp_delta;
        if !(-26..=25).contains(&dqp) {
            return Err(Error::Invalid("mb_qp_delta out of range"));
        }
        self.last_dqp_nonzero = dqp != 0;
        self.qp = (self.qp + dqp + 52) % 52;
        info.qp = self.qp as i8;
        info.qpc = self.qpc_pair(self.qp);
        // Deblocking non-zero flags.
        if info.transform8 {
            for q in 0..4 {
                let any = if self.pps.entropy_coding_mode_flag {
                    info.cbp >> q & 1 != 0
                } else {
                    (0..4).any(|k| info.nz[ZORDER_TO_RASTER[q * 4 + k]] != 0)
                };
                for k in 0..4 {
                    info.nonzero[ZORDER_TO_RASTER[q * 4 + k]] = any;
                }
            }
        } else {
            for b in 0..16 {
                info.nonzero[b] = info.nz[b] != 0;
            }
        }
        if info.intra {
            self.derive_intra_modes(&mut info);
            self.recon_intra(&info)?;
        } else {
            self.derive_motion(&mut info)?;
            self.recon_inter(&info)?;
            self.residual_luma(&info, false);
            self.residual_chroma(&info);
        }
        self.cur.mb_infos[self.addr] = info;
        self.cur.mb_done(self.addr);
        Ok(())
    }

    // ------------------------------------------------------------------
    // mb_type tables
    // ------------------------------------------------------------------

    fn set_intra_type(&mut self, t: u32, info: &mut MbInfo) -> Result<()> {
        info.intra = true;
        match t {
            0 => {
                self.mb.kind = Kind::I4x4; // may become I8x8 after transform_size_8x8_flag
                info.intra_nxn = true;
            }
            1..=24 => {
                let v = t - 1;
                self.mb.kind = Kind::I16 {
                    mode: (v % 4) as u8,
                };
                info.intra16 = true;
                info.cbp = (((v / 4) % 3) << 4) as u8 | if t >= 13 { 15 } else { 0 };
            }
            25 => {
                self.mb.kind = Kind::Pcm;
                info.pcm = true;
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
                info.direct16 = true;
                Kind::Inter {
                    shape: Shape::S16x16,
                    pred: [Direct, Direct],
                }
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

    /// Number of mb partitions and the prediction mode of each.
    fn parts(&self) -> (usize, [Pred; 4]) {
        match self.mb.kind {
            Kind::Inter {
                shape: Shape::S16x16,
                pred,
            } => (1, [pred[0]; 4]),
            Kind::Inter { pred, .. } => (2, [pred[0], pred[1], pred[1], pred[1]]),
            Kind::Sub8x8 { .. } => (
                4,
                [
                    self.mb.subs[0].pred,
                    self.mb.subs[1].pred,
                    self.mb.subs[2].pred,
                    self.mb.subs[3].pred,
                ],
            ),
            _ => (0, [Pred::Direct; 4]),
        }
    }

    /// Partition rectangle (x, y, w, h) inside the macroblock.
    fn part_rect(&self, p: usize) -> (usize, usize, usize, usize) {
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

    fn sub_rect(&self, p: usize, s: usize) -> (usize, usize, usize, usize) {
        let (px, py, _, _) = self.part_rect(p);
        let sub = self.mb.subs[p];
        let per_row = 8 / sub.w;
        (
            px + (s % per_row) * sub.w,
            py + (s / per_row) * sub.h,
            sub.w,
            sub.h,
        )
    }

    fn no_sub_lt_8x8(&self) -> bool {
        self.mb.subs.iter().all(|s| {
            if s.pred == Pred::Direct {
                self.sps.direct_8x8_inference_flag
            } else {
                s.w == 8 && s.h == 8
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

    // ------------------------------------------------------------------
    // CAVLC macroblock layer
    // ------------------------------------------------------------------

    fn parse_cavlc(&mut self, r: &mut BitReader, info: &mut MbInfo) -> Result<()> {
        let t = r.ue()?;
        match self.slice_type {
            2 => self.set_intra_type(t, info)?,
            0 => {
                if t < 5 {
                    self.set_p_type(t)?
                } else {
                    self.set_intra_type(t - 5, info)?
                }
            }
            _ => {
                if t < 23 {
                    self.set_b_type(t, info)?
                } else {
                    self.set_intra_type(t - 23, info)?
                }
            }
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
        if let Kind::Sub8x8 { ref0 } = self.mb.kind {
            for p in 0..4 {
                self.mb.subs[p] = self.sub_type(r.ue()?)?;
            }
            for list in 0..2 {
                for p in 0..4 {
                    let s = self.mb.subs[p];
                    if s.pred.uses(list) {
                        let n = self.num_ref(list);
                        let v = if n > 1 && !ref0 {
                            vlc::te(r, n as u32 - 1)?
                        } else {
                            0
                        };
                        if v as usize >= n {
                            return Err(Error::Invalid("ref_idx out of range"));
                        }
                        self.mb.ref_idx[list][p] = v as i8;
                    }
                }
            }
            for list in 0..2 {
                for p in 0..4 {
                    let s = self.mb.subs[p];
                    if s.pred.uses(list) {
                        for k in 0..s.count() {
                            let x = r.se()?;
                            let y = r.se()?;
                            self.mb.mvd[list][p * 4 + k] = [x, y];
                        }
                    }
                }
            }
        } else {
            if info.intra_nxn && self.pps.transform_8x8_mode_flag && r.bit()? == 1 {
                info.transform8 = true;
                self.mb.kind = Kind::I8x8;
            }
            self.parse_mb_pred_cavlc(r, info)?;
        }
        if !info.intra16 {
            let code = r.ue()? as usize;
            let intra = info.intra;
            let cbp = if self.chroma {
                *(if intra {
                    &CBP_INTRA[..]
                } else {
                    &CBP_INTER[..]
                })
                .get(code)
                .ok_or(Error::Invalid("coded_block_pattern out of range"))?
            } else {
                *(if intra {
                    &CBP_INTRA_MONO[..]
                } else {
                    &CBP_INTER_MONO[..]
                })
                .get(code)
                .ok_or(Error::Invalid("coded_block_pattern out of range"))?
            };
            info.cbp = cbp;
            if cbp & 15 != 0 && self.transform8_allowed(info) && r.bit()? == 1 {
                info.transform8 = true;
            }
        }
        if info.cbp != 0 || info.intra16 {
            self.mb.qp_delta = r.se()?;
            self.mb.coeffs_dirty = true;
            self.residual_cavlc(r, info)?;
        }
        Ok(())
    }

    fn transform8_allowed(&self, info: &MbInfo) -> bool {
        self.pps.transform_8x8_mode_flag
            && !info.intra
            && match self.mb.kind {
                Kind::Sub8x8 { .. } => self.no_sub_lt_8x8(),
                Kind::Inter {
                    pred: [Pred::Direct, _],
                    ..
                } => self.sps.direct_8x8_inference_flag,
                _ => true,
            }
    }

    fn parse_mb_pred_cavlc(&mut self, r: &mut BitReader, _info: &mut MbInfo) -> Result<()> {
        match self.mb.kind {
            Kind::I4x4 | Kind::I8x8 => {
                let n = if self.mb.kind == Kind::I4x4 { 16 } else { 4 };
                for k in 0..n {
                    self.mb.prev_mode[k] = r.bit()? == 1;
                    if !self.mb.prev_mode[k] {
                        self.mb.rem_mode[k] = r.u(3)? as u8;
                    }
                }
                self.parse_chroma_mode_cavlc(r, _info)?;
            }
            Kind::I16 { .. } => self.parse_chroma_mode_cavlc(r, _info)?,
            Kind::Inter { pred, .. } if pred[0] != Pred::Direct => {
                let (n, preds) = self.parts();
                for list in 0..2 {
                    for p in 0..n {
                        if preds[p].uses(list) {
                            let nr = self.num_ref(list);
                            let v = if nr > 1 {
                                vlc::te(r, nr as u32 - 1)?
                            } else {
                                0
                            };
                            if v as usize >= nr {
                                return Err(Error::Invalid("ref_idx out of range"));
                            }
                            self.mb.ref_idx[list][p] = v as i8;
                        }
                    }
                }
                for list in 0..2 {
                    for p in 0..n {
                        if preds[p].uses(list) {
                            let x = r.se()?;
                            let y = r.se()?;
                            self.mb.mvd[list][p * 4] = [x, y];
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_chroma_mode_cavlc(&mut self, r: &mut BitReader, info: &mut MbInfo) -> Result<()> {
        if self.chroma {
            let m = r.ue()?;
            if m > 3 {
                return Err(Error::Invalid("intra_chroma_pred_mode > 3"));
            }
            info.chroma_pred_mode = m as u8;
        }
        Ok(())
    }

    /// nC for a luma 4x4 block at raster (bx, by) (9.2.1).
    fn nc_luma(&self, info: &MbInfo, bx: usize, by: usize) -> i32 {
        let get = |x: i32, y: i32| -> Option<i32> {
            let (nb, xw, yw) = self.loc(x, y)?;
            let m = self.info(info, nb);
            Some(if nb != Nb::Cur && m.skip {
                0
            } else if nb != Nb::Cur && m.pcm {
                16
            } else {
                m.nz[(yw / 4) * 4 + xw / 4] as i32
            })
        };
        let a = get(4 * bx as i32 - 1, 4 * by as i32);
        let b = get(4 * bx as i32, 4 * by as i32 - 1);
        match (a, b) {
            (Some(a), Some(b)) => (a + b + 1) >> 1,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            _ => 0,
        }
    }

    fn nc_chroma(&self, info: &MbInfo, comp: usize, bx: usize, by: usize) -> i32 {
        let get = |nb: Option<Nb>, b: usize| -> Option<i32> {
            let nb = nb?;
            let m = self.info(info, nb);
            Some(if nb != Nb::Cur && m.skip {
                0
            } else if nb != Nb::Cur && m.pcm {
                16
            } else {
                m.nz_c[comp][b] as i32
            })
        };
        let a = if bx > 0 {
            get(Some(Nb::Cur), by * 2)
        } else {
            get(self.mb_a().map(Nb::At), by * 2 + 1)
        };
        let b = if by > 0 {
            get(Some(Nb::Cur), bx)
        } else {
            get(self.mb_b().map(Nb::At), 2 + bx)
        };
        match (a, b) {
            (Some(a), Some(b)) => (a + b + 1) >> 1,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            _ => 0,
        }
    }

    fn residual_cavlc(&mut self, r: &mut BitReader, info: &mut MbInfo) -> Result<()> {
        let mut levels = [0i32; 16];
        if info.intra16 {
            let nc = self.nc_luma(info, 0, 0);
            vlc::residual_block(r, nc, 16, &mut levels)?;
            for k in 0..16 {
                self.mb.dc[ZIGZAG_4X4[k]] = levels[k];
            }
        }
        for z in 0..16 {
            let b = ZORDER_TO_RASTER[z];
            if info.cbp >> (z / 4) & 1 == 0 {
                info.nz[b] = 0;
                continue;
            }
            let nc = self.nc_luma(info, b % 4, b / 4);
            if info.intra16 {
                let t = vlc::residual_block(r, nc, 15, &mut levels)?;
                for k in 0..15 {
                    self.mb.luma[z][ZIGZAG_4X4[k + 1]] = levels[k];
                }
                info.nz[b] = t;
            } else if info.transform8 {
                let t = vlc::residual_block(r, nc, 16, &mut levels)?;
                for k in 0..16 {
                    self.mb.luma8[z / 4][ZIGZAG_8X8[4 * k + z % 4]] = levels[k];
                }
                info.nz[b] = t;
            } else {
                let t = vlc::residual_block(r, nc, 16, &mut levels)?;
                for k in 0..16 {
                    self.mb.luma[z][ZIGZAG_4X4[k]] = levels[k];
                }
                info.nz[b] = t;
            }
        }
        if self.chroma {
            let cbpc = info.cbp >> 4;
            if cbpc != 0 {
                for c in 0..2 {
                    vlc::residual_block(r, -1, 4, &mut levels)?;
                    self.mb.cdc[c].copy_from_slice(&levels[..4]);
                }
            }
            for c in 0..2 {
                for b in 0..4 {
                    if cbpc == 2 {
                        let nc = self.nc_chroma(info, c, b % 2, b / 2);
                        let t = vlc::residual_block(r, nc, 15, &mut levels)?;
                        for k in 0..15 {
                            self.mb.cac[c][b][ZIGZAG_4X4[k + 1]] = levels[k];
                        }
                        info.nz_c[c][b] = t;
                    }
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // CABAC macroblock layer (9.3)
    // ------------------------------------------------------------------

    fn cabac_skip_flag(&self, c: &mut Cabac) -> bool {
        let cond =
            |a: Option<usize>| a.map(|a| !self.cur.mb_infos[a].skip).unwrap_or(false) as usize;
        let inc = cond(self.mb_a()) + cond(self.mb_b());
        let base = if self.slice_type == 1 { 24 } else { 11 };
        c.decision(base + inc) == 1
    }

    fn cabac_mb_type_i(&self, c: &mut Cabac, prefix_ctx: bool, off: usize) -> u32 {
        if prefix_ctx {
            // I slice: ctxIdxOffset 3.
            let cond = |a: Option<usize>| {
                a.map(|a| !self.cur.mb_infos[a].intra_nxn).unwrap_or(false) as usize
            };
            let inc = cond(self.mb_a()) + cond(self.mb_b());
            if c.decision(3 + inc) == 0 {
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
                let cond = |a: Option<usize>| {
                    a.map(|a| !self.cur.mb_infos[a].direct16).unwrap_or(false) as usize
                };
                let inc = cond(self.mb_a()) + cond(self.mb_b());
                if c.decision(27 + inc) == 0 {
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

    fn cabac_ref_idx(
        &self,
        c: &mut Cabac,
        info: &MbInfo,
        list: usize,
        x: usize,
        y: usize,
    ) -> Result<i8> {
        let cond = |dx: i32, dy: i32| -> usize {
            match self.loc(x as i32 + dx, y as i32 + dy) {
                Some((nb, xw, yw)) => {
                    let m = self.info(info, nb);
                    if nb != Nb::Cur && (m.skip || m.intra) {
                        0
                    } else {
                        m.ref_gt0[list][quad_of((yw / 4) * 4 + xw / 4)] as usize
                    }
                }
                None => 0,
            }
        };
        let inc = cond(-1, 0) + 2 * cond(0, -1);
        let mut v = 0;
        if c.decision(54 + inc) == 1 {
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
        Ok(v)
    }

    fn cabac_mvd(
        &self,
        c: &mut Cabac,
        info: &MbInfo,
        list: usize,
        comp: usize,
        x: usize,
        y: usize,
    ) -> Result<i32> {
        let absn = |dx: i32, dy: i32| -> u32 {
            match self.loc(x as i32 + dx, y as i32 + dy) {
                Some((nb, xw, yw)) => {
                    let m = self.info(info, nb);
                    if nb != Nb::Cur && (m.skip || m.intra) {
                        0
                    } else {
                        m.mvd[list][(yw / 4) * 4 + xw / 4][comp] as u32
                    }
                }
                None => 0,
            }
        };
        let sum = absn(-1, 0) + absn(0, -1);
        let inc = if sum < 3 {
            0
        } else if sum > 32 {
            2
        } else {
            1
        };
        let base = if comp == 0 { 40 } else { 47 };
        if c.decision(base + inc) == 0 {
            return Ok(0);
        }
        let mut prefix = 1;
        while prefix < 9 && c.decision(base + [3, 4, 5, 6, 6, 6, 6, 6][prefix - 1]) == 1 {
            prefix += 1;
        }
        let mut v = prefix as i32;
        if prefix >= 9 {
            let mut k = 3;
            while c.bypass() == 1 {
                v += 1 << k;
                k += 1;
                if k > 24 {
                    return Err(Error::Invalid("mvd suffix too long"));
                }
            }
            while k > 0 {
                k -= 1;
                v += (c.bypass() as i32) << k;
            }
        }
        Ok(if c.bypass() == 1 { -v } else { v })
    }

    fn cabac_cbp(&self, c: &mut Cabac, info: &mut MbInfo) {
        let mut luma = 0u8;
        for b8 in 0..4usize {
            let (x, y) = (8 * (b8 % 2) as i32, 8 * (b8 / 2) as i32);
            let cond = |dx: i32, dy: i32, luma: u8| -> usize {
                match self.loc(x + dx, y + dy) {
                    None => 0,
                    Some((Nb::Cur, xw, yw)) => {
                        let q = (yw / 8) * 2 + xw / 8;
                        (luma >> q & 1 == 0) as usize
                    }
                    Some((Nb::At(a), xw, yw)) => {
                        let m = &self.cur.mb_infos[a];
                        if m.pcm {
                            0
                        } else if !m.skip && m.cbp >> ((yw / 8) * 2 + xw / 8) & 1 != 0 {
                            0
                        } else {
                            1
                        }
                    }
                }
            };
            let inc = cond(-1, 0, luma) + 2 * cond(0, -1, luma);
            luma |= (c.decision(73 + inc) as u8) << b8;
        }
        let mut chroma = 0u8;
        if self.chroma {
            let cond = |a: Option<usize>, bin: u8| -> usize {
                match a {
                    None => 0,
                    Some(a) => {
                        let m = &self.cur.mb_infos[a];
                        let cc = m.cbp >> 4;
                        if m.pcm {
                            1
                        } else if m.skip || (bin == 0 && cc == 0) || (bin == 1 && cc != 2) {
                            0
                        } else {
                            1
                        }
                    }
                }
            };
            let inc = cond(self.mb_a(), 0) + 2 * cond(self.mb_b(), 0);
            if c.decision(77 + inc) == 1 {
                let inc = cond(self.mb_a(), 1) + 2 * cond(self.mb_b(), 1);
                chroma = 1 + c.decision(77 + 4 + inc) as u8;
            }
        }
        info.cbp = luma | chroma << 4;
    }

    fn cabac_transform8(&self, c: &mut Cabac) -> bool {
        let cond =
            |a: Option<usize>| a.map(|a| self.cur.mb_infos[a].transform8).unwrap_or(false) as usize;
        c.decision(399 + cond(self.mb_a()) + cond(self.mb_b())) == 1
    }

    fn parse_cabac(&mut self, c: &mut Cabac, info: &mut MbInfo) -> Result<()> {
        self.cabac_mb_type(c, info)?;
        if self.mb.kind == Kind::Pcm {
            // pcm samples start at the next byte boundary after the
            // terminating bin; the engine restarts after them (9.3.1.2).
            let mut pos = c.position().div_ceil(8) * 8;
            let data = c.data();
            let n = if self.chroma { 384 } else { 256 };
            if pos / 8 + n > data.len() {
                return Err(Error::UnexpectedEof);
            }
            self.mb.pcm[..n].copy_from_slice(&data[pos / 8..pos / 8 + n]);
            pos += n * 8;
            c.set_position(pos);
            c.start()?;
            return Ok(());
        }
        if let Kind::Sub8x8 { .. } = self.mb.kind {
            for p in 0..4 {
                self.mb.subs[p] = self.cabac_sub_type(c)?;
            }
            for list in 0..2 {
                for p in 0..4 {
                    let s = self.mb.subs[p];
                    if s.pred.uses(list) {
                        let n = self.num_ref(list);
                        let (x, y) = (8 * (p % 2), 8 * (p / 2));
                        let v = if n > 1 {
                            self.cabac_ref_idx(c, info, list, x, y)?
                        } else {
                            0
                        };
                        if v as usize >= n {
                            return Err(Error::Invalid("ref_idx out of range"));
                        }
                        self.mb.ref_idx[list][p] = v;
                        info.ref_gt0[list][p] = v > 0;
                    }
                }
            }
            for list in 0..2 {
                for p in 0..4 {
                    let s = self.mb.subs[p];
                    if s.pred.uses(list) {
                        for k in 0..s.count() {
                            let (x, y, w, h) = self.sub_rect(p, k);
                            let mx = self.cabac_mvd(c, info, list, 0, x, y)?;
                            let my = self.cabac_mvd(c, info, list, 1, x, y)?;
                            self.mb.mvd[list][p * 4 + k] = [mx, my];
                            fill_mvd(info, list, x, y, w, h, mx, my);
                        }
                    }
                }
            }
        } else {
            if info.intra_nxn && self.pps.transform_8x8_mode_flag && self.cabac_transform8(c) {
                info.transform8 = true;
                self.mb.kind = Kind::I8x8;
            }
            match self.mb.kind {
                Kind::I4x4 | Kind::I8x8 => {
                    let n = if self.mb.kind == Kind::I4x4 { 16 } else { 4 };
                    for k in 0..n {
                        self.mb.prev_mode[k] = c.decision(68) == 1;
                        if !self.mb.prev_mode[k] {
                            let b0 = c.decision(69);
                            let b1 = c.decision(69);
                            let b2 = c.decision(69);
                            self.mb.rem_mode[k] = (b0 | b1 << 1 | b2 << 2) as u8;
                        }
                    }
                    self.cabac_chroma_mode(c, info);
                }
                Kind::I16 { .. } => self.cabac_chroma_mode(c, info),
                Kind::Inter { pred, .. } if pred[0] != Pred::Direct => {
                    let (n, preds) = self.parts();
                    for list in 0..2 {
                        for p in 0..n {
                            if preds[p].uses(list) {
                                let nr = self.num_ref(list);
                                let (x, y, w, h) = self.part_rect(p);
                                let v = if nr > 1 {
                                    self.cabac_ref_idx(c, info, list, x, y)?
                                } else {
                                    0
                                };
                                if v as usize >= nr {
                                    return Err(Error::Invalid("ref_idx out of range"));
                                }
                                self.mb.ref_idx[list][p] = v;
                                for q in 0..4 {
                                    let (qx, qy) = (8 * (q % 2), 8 * (q / 2));
                                    if qx >= x && qx < x + w && qy >= y && qy < y + h {
                                        info.ref_gt0[list][q] = v > 0;
                                    }
                                }
                            }
                        }
                    }
                    for list in 0..2 {
                        for p in 0..n {
                            if preds[p].uses(list) {
                                let (x, y, w, h) = self.part_rect(p);
                                let mx = self.cabac_mvd(c, info, list, 0, x, y)?;
                                let my = self.cabac_mvd(c, info, list, 1, x, y)?;
                                self.mb.mvd[list][p * 4] = [mx, my];
                                fill_mvd(info, list, x, y, w, h, mx, my);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !info.intra16 {
            self.cabac_cbp(c, info);
            if info.cbp & 15 != 0 && self.transform8_allowed(info) && self.cabac_transform8(c) {
                info.transform8 = true;
            }
        }
        if info.cbp != 0 || info.intra16 {
            // mb_qp_delta (9.3.2.7, 9.3.3.1.1.5).
            let inc = self.last_dqp_nonzero as usize;
            let mut k = 0u32;
            if c.decision(60 + inc) == 1 {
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
            self.mb.qp_delta = if k % 2 == 1 {
                k.div_ceil(2) as i32
            } else {
                -((k / 2) as i32)
            };
            self.mb.coeffs_dirty = true;
            self.residual_cabac(c, info)?;
        }
        Ok(())
    }

    fn cabac_chroma_mode(&self, c: &mut Cabac, info: &mut MbInfo) {
        if !self.chroma {
            return;
        }
        let cond = |a: Option<usize>| -> usize {
            match a {
                Some(a) => {
                    let m = &self.cur.mb_infos[a];
                    (m.intra && !m.pcm && m.chroma_pred_mode != 0) as usize
                }
                None => 0,
            }
        };
        let inc = cond(self.mb_a()) + cond(self.mb_b());
        let mut m = 0;
        if c.decision(64 + inc) == 1 {
            m = 1;
            if c.decision(67) == 1 {
                m = 2;
                if c.decision(67) == 1 {
                    m = 3;
                }
            }
        }
        info.chroma_pred_mode = m;
    }

    /// coded_block_flag ctxIdxInc condition for a neighbour (9.3.3.1.1.9).
    fn cbf_cond(
        &self,
        info: &MbInfo,
        nb: Option<Nb>,
        f: impl Fn(&MbInfo) -> Option<bool>,
    ) -> usize {
        match nb {
            None => info.intra as usize,
            Some(nb) => {
                let m = self.info(info, nb);
                if nb != Nb::Cur && m.pcm {
                    1
                } else if nb != Nb::Cur && m.skip {
                    0
                } else {
                    f(m).unwrap_or(false) as usize
                }
            }
        }
    }

    /// residual_block_cabac (7.3.5.3.3). Returns true when coded.
    #[allow(clippy::too_many_arguments)]
    fn cabac_block(
        c: &mut Cabac,
        cat: usize,
        cbf_inc: Option<usize>,
        max: usize,
        levels: &mut [i32],
        sig_base: usize,
        last_base: usize,
        abs_base: usize,
    ) -> Result<bool> {
        const CBF_OFF: [usize; 5] = [0, 4, 8, 12, 16];
        if let Some(inc) = cbf_inc {
            if c.decision(85 + CBF_OFF[cat] + inc) == 0 {
                return Ok(false);
            }
        }
        let mut sig = [false; 64];
        let mut num = max;
        let mut i = 0;
        while i + 1 < num {
            let (si, li) = if cat == 5 {
                (sig_base + SIG8[i] as usize, last_base + LAST8[i] as usize)
            } else if cat == 3 {
                (sig_base + i.min(2), last_base + i.min(2))
            } else {
                (sig_base + i, last_base + i)
            };
            if c.decision(si) == 1 {
                sig[i] = true;
                if c.decision(li) == 1 {
                    num = i + 1;
                }
            }
            i += 1;
        }
        sig[num - 1] = true;
        let mut eq1 = 0usize;
        let mut gt1 = 0usize;
        let gt1_cap = if cat == 3 { 3 } else { 4 };
        for i in (0..num).rev() {
            if !sig[i] {
                continue;
            }
            let inc0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
            let mut v: i32 = 0;
            if c.decision(abs_base + inc0) == 1 {
                let inc = 5 + gt1.min(gt1_cap);
                v = 1;
                while v < 14 && c.decision(abs_base + inc) == 1 {
                    v += 1;
                }
                if v >= 14 {
                    let mut k = 0;
                    while c.bypass() == 1 {
                        v += 1 << k;
                        k += 1;
                        if k > 24 {
                            return Err(Error::Invalid("coeff_abs_level suffix too long"));
                        }
                    }
                    while k > 0 {
                        k -= 1;
                        v += (c.bypass() as i32) << k;
                    }
                    // coeff_abs_level_minus1; the magnitude 2^15 is legal as
                    // a negative level.
                    if v > MAX_LEVEL {
                        return Err(Error::Invalid("coefficient level out of range"));
                    }
                }
            }
            let abs = v + 1;
            if abs == 1 {
                eq1 += 1;
            } else {
                gt1 += 1;
            }
            levels[i] = if c.bypass() == 1 { -abs } else { abs };
        }
        Ok(true)
    }

    fn residual_cabac(&mut self, c: &mut Cabac, info: &mut MbInfo) -> Result<()> {
        const SIG_OFF: [usize; 5] = [0, 15, 29, 44, 47];
        const ABS_OFF: [usize; 5] = [0, 10, 20, 30, 39];
        let mut levels = [0i32; 64];
        if info.intra16 {
            let a = self.cbf_cond(info, self.mb_a().map(Nb::At), |m| {
                if m.intra16 {
                    Some(m.cbf_dc & 1 != 0)
                } else {
                    None
                }
            });
            let b = self.cbf_cond(info, self.mb_b().map(Nb::At), |m| {
                if m.intra16 {
                    Some(m.cbf_dc & 1 != 0)
                } else {
                    None
                }
            });
            levels[..16].fill(0);
            if Self::cabac_block(c, 0, Some(a + 2 * b), 16, &mut levels, 105, 166, 227)? {
                info.cbf_dc |= 1;
                for k in 0..16 {
                    self.mb.dc[ZIGZAG_4X4[k]] = levels[k];
                }
            }
        }
        for b8 in 0..4 {
            if info.cbp >> b8 & 1 == 0 {
                continue;
            }
            if info.transform8 {
                levels.fill(0);
                Self::cabac_block(c, 5, None, 64, &mut levels, 402, 417, 426)?;
                for k in 0..64 {
                    self.mb.luma8[b8][ZIGZAG_8X8[k]] = levels[k];
                }
                for k in 0..4 {
                    info.nz[ZORDER_TO_RASTER[b8 * 4 + k]] = 1;
                }
                continue;
            }
            for k in 0..4 {
                let z = b8 * 4 + k;
                let b = ZORDER_TO_RASTER[z];
                let (x, y) = (4 * (b % 4) as i32, 4 * (b / 4) as i32);
                let cond = |dx: i32, dy: i32| -> usize {
                    match self.loc(x + dx, y + dy) {
                        None => info.intra as usize,
                        Some((nb, xw, yw)) => {
                            let nb4 = (yw / 4) * 4 + xw / 4;
                            self.cbf_cond(info, Some(nb), |m| {
                                if m.cbp >> quad_of(nb4) & 1 == 0 {
                                    Some(false)
                                } else if m.transform8 {
                                    Some(true)
                                } else {
                                    Some(m.nz[nb4] != 0)
                                }
                            })
                        }
                    }
                };
                let inc = cond(-1, 0) + 2 * cond(0, -1);
                levels[..16].fill(0);
                let (cat, max) = if info.intra16 { (1, 15) } else { (2, 16) };
                if Self::cabac_block(
                    c,
                    cat,
                    Some(inc),
                    max,
                    &mut levels,
                    105 + SIG_OFF[cat],
                    166 + SIG_OFF[cat],
                    227 + ABS_OFF[cat],
                )? {
                    info.nz[b] = 1;
                    let shift = if info.intra16 { 1 } else { 0 };
                    for i in 0..max {
                        self.mb.luma[z][ZIGZAG_4X4[i + shift]] = levels[i];
                    }
                }
            }
        }
        if self.chroma {
            let cbpc = info.cbp >> 4;
            if cbpc != 0 {
                for comp in 0..2 {
                    let bit = 2 << comp;
                    let cond = |a: Option<usize>| {
                        self.cbf_cond(info, a.map(Nb::At), |m| {
                            if m.cbp >> 4 != 0 {
                                Some(m.cbf_dc & bit != 0)
                            } else {
                                None
                            }
                        })
                    };
                    let inc = cond(self.mb_a()) + 2 * cond(self.mb_b());
                    levels[..4].fill(0);
                    if Self::cabac_block(
                        c,
                        3,
                        Some(inc),
                        4,
                        &mut levels,
                        105 + SIG_OFF[3],
                        166 + SIG_OFF[3],
                        227 + ABS_OFF[3],
                    )? {
                        info.cbf_dc |= bit;
                        self.mb.cdc[comp].copy_from_slice(&levels[..4]);
                    }
                }
            }
            if cbpc == 2 {
                for comp in 0..2 {
                    for b in 0..4 {
                        let (bx, by) = (b % 2, b / 2);
                        let ca = if bx > 0 {
                            self.cbf_cond(info, Some(Nb::Cur), |m| Some(m.nz_c[comp][b - 1] != 0))
                        } else {
                            self.cbf_cond(info, self.mb_a().map(Nb::At), |m| {
                                if m.cbp >> 4 == 2 {
                                    Some(m.nz_c[comp][by * 2 + 1] != 0)
                                } else {
                                    None
                                }
                            })
                        };
                        let cb = if by > 0 {
                            self.cbf_cond(info, Some(Nb::Cur), |m| Some(m.nz_c[comp][b - 2] != 0))
                        } else {
                            self.cbf_cond(info, self.mb_b().map(Nb::At), |m| {
                                if m.cbp >> 4 == 2 {
                                    Some(m.nz_c[comp][2 + bx] != 0)
                                } else {
                                    None
                                }
                            })
                        };
                        levels[..15].fill(0);
                        if Self::cabac_block(
                            c,
                            4,
                            Some(ca + 2 * cb),
                            15,
                            &mut levels,
                            105 + SIG_OFF[4],
                            166 + SIG_OFF[4],
                            227 + ABS_OFF[4],
                        )? {
                            info.nz_c[comp][b] = 1;
                            for i in 0..15 {
                                self.mb.cac[comp][b][ZIGZAG_4X4[i + 1]] = levels[i];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Intra mode derivation (8.3.1.1, 8.3.2.1)
    // ------------------------------------------------------------------

    fn intra_avail_mb(&self, a: Option<usize>) -> bool {
        match a {
            Some(a) => {
                let m = &self.cur.mb_infos[a];
                m.intra || !self.pps.constrained_intra_pred_flag
            }
            None => false,
        }
    }

    fn derive_intra_modes(&mut self, info: &mut MbInfo) {
        let kind = self.mb.kind;
        let (n, size) = match kind {
            Kind::I4x4 => (16, 4),
            Kind::I8x8 => (4, 8),
            _ => return,
        };
        for k in 0..n {
            let (x, y) = if size == 4 {
                let b = ZORDER_TO_RASTER[k];
                (4 * (b % 4) as i32, 4 * (b / 4) as i32)
            } else {
                (8 * (k % 2) as i32, 8 * (k / 2) as i32)
            };
            let la = self.loc(x - 1, y);
            let lb = self.loc(x, y - 1);
            let constrained = self.pps.constrained_intra_pred_flag;
            let unavailable = |l: &Option<(Nb, usize, usize)>| -> bool {
                match l {
                    None => true,
                    Some((Nb::Cur, _, _)) => false,
                    Some((Nb::At(a), _, _)) => !self.cur.mb_infos[*a].intra && constrained,
                }
            };
            let dc_pred = unavailable(&la) || unavailable(&lb);
            let mode_of = |l: &Option<(Nb, usize, usize)>| -> u8 {
                let (nb, xw, yw) = l.expect("checked");
                let m = self.info(info, nb);
                if !m.intra_nxn {
                    2
                } else {
                    m.intra_modes[(yw / 4) * 4 + xw / 4]
                }
            };
            let pred = if dc_pred {
                2
            } else {
                mode_of(&la).min(mode_of(&lb))
            };
            let mode = if self.mb.prev_mode[k] {
                pred
            } else if self.mb.rem_mode[k] < pred {
                self.mb.rem_mode[k]
            } else {
                self.mb.rem_mode[k] + 1
            };
            if size == 4 {
                info.intra_modes[ZORDER_TO_RASTER[k]] = mode;
            } else {
                for c in 0..4 {
                    info.intra_modes[ZORDER_TO_RASTER[k * 4 + c]] = mode;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Motion vector derivation (8.4.1)
    // ------------------------------------------------------------------

    /// Motion of the neighbouring partition covering luma location
    /// (x, y) relative to the current macroblock.
    fn nb_motion(&self, info: &MbInfo, done: u16, list: usize, x: i32, y: i32) -> NbMotion {
        match self.loc(x, y) {
            None => NB_NONE,
            Some((nb, xw, yw)) => {
                let b4 = (yw / 4) * 4 + xw / 4;
                if nb == Nb::Cur && done >> b4 & 1 == 0 {
                    return NB_NONE;
                }
                let m = self.info(info, nb);
                if m.intra {
                    return NbMotion {
                        avail: true,
                        ref_idx: -1,
                        mv: [0, 0],
                    };
                }
                let r = m.ref_idx[list][quad_of(b4)];
                if r < 0 {
                    NbMotion {
                        avail: true,
                        ref_idx: -1,
                        mv: [0, 0],
                    }
                } else {
                    NbMotion {
                        avail: true,
                        ref_idx: r as i32,
                        mv: m.mv[list][b4],
                    }
                }
            }
        }
    }

    /// Neighbours A, B, C (C replaced by D when unavailable) of a
    /// partition at (x, y) with prediction width w.
    fn nb_abc(
        &self,
        info: &MbInfo,
        done: u16,
        list: usize,
        x: i32,
        y: i32,
        w: i32,
    ) -> [NbMotion; 3] {
        let a = self.nb_motion(info, done, list, x - 1, y);
        let b = self.nb_motion(info, done, list, x, y - 1);
        let mut c = self.nb_motion(info, done, list, x + w, y - 1);
        if !c.avail {
            c = self.nb_motion(info, done, list, x - 1, y - 1);
        }
        [a, b, c]
    }

    #[allow(clippy::too_many_arguments)]
    fn mvp(
        &self,
        info: &MbInfo,
        done: u16,
        list: usize,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        ref_idx: i32,
        shape: Option<(Shape, usize)>,
    ) -> [i32; 2] {
        let [a, mut b, mut c] = self.nb_abc(info, done, list, x, y, w);
        let _ = h;
        match shape {
            Some((Shape::S16x8, 0)) if b.ref_idx == ref_idx => return b.mv,
            Some((Shape::S16x8, 1)) if a.ref_idx == ref_idx => return a.mv,
            Some((Shape::S8x16, 0)) if a.ref_idx == ref_idx => return a.mv,
            Some((Shape::S8x16, 1)) if c.ref_idx == ref_idx => return c.mv,
            _ => {}
        }
        if !b.avail && !c.avail && a.avail {
            b = a;
            c = a;
        }
        let matches = [
            a.ref_idx == ref_idx,
            b.ref_idx == ref_idx,
            c.ref_idx == ref_idx,
        ];
        let count = matches.iter().filter(|&&m| m).count();
        if count == 1 {
            return if matches[0] {
                a.mv
            } else if matches[1] {
                b.mv
            } else {
                c.mv
            };
        }
        [
            median(a.mv[0], b.mv[0], c.mv[0]),
            median(a.mv[1], b.mv[1], c.mv[1]),
        ]
    }

    fn set_motion(
        &self,
        info: &mut MbInfo,
        done: &mut u16,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        refs: [i8; 2],
        mvs: [[i32; 2]; 2],
    ) {
        for yy in (y..y + h).step_by(4) {
            for xx in (x..x + w).step_by(4) {
                let b4 = (yy / 4) * 4 + xx / 4;
                for list in 0..2 {
                    info.mv[list][b4] = if refs[list] >= 0 { mvs[list] } else { [0, 0] };
                }
                *done |= 1 << b4;
            }
        }
        for list in 0..2 {
            // ref_idx is per 8x8: every partition covers whole 8x8 blocks
            // except sub-8x8 partitions, which share their 8x8's ref.
            let q0 = quad_of((y / 4) * 4 + x / 4);
            let q1 = quad_of(((y + h - 1) / 4) * 4 + (x + w - 1) / 4);
            for q in 0..4 {
                let (qx, qy) = (q % 2, q / 2);
                if qx >= q0 % 2 && qx <= q1 % 2 && qy >= q0 / 2 && qy <= q1 / 2 {
                    info.ref_idx[list][q] = refs[list];
                    info.ref_pic[list][q] = if refs[list] >= 0 {
                        self.refs[list]
                            .get(refs[list] as usize)
                            .map(|r| r.pic.id)
                            .unwrap_or(-1)
                    } else {
                        -1
                    };
                }
            }
        }
    }

    fn derive_motion(&mut self, info: &mut MbInfo) -> Result<()> {
        let mut done: u16 = 0;
        match self.mb.kind {
            Kind::PSkip => {
                if self.refs[0].is_empty() {
                    return Err(Error::Invalid("P_Skip without reference pictures"));
                }
                let mut mv = [0, 0];
                let a = self.nb_motion(info, done, 0, -1, 0);
                let b = self.nb_motion(info, done, 0, 0, -1);
                let zero = self.mb_a().is_none()
                    || self.mb_b().is_none()
                    || (a.ref_idx == 0 && a.mv == [0, 0])
                    || (b.ref_idx == 0 && b.mv == [0, 0]);
                if !zero {
                    mv = self.mvp(info, done, 0, 0, 0, 16, 16, 0, Some((Shape::S16x16, 0)));
                }
                self.set_motion(info, &mut done, 0, 0, 16, 16, [0, -1], [mv, [0, 0]]);
            }
            Kind::BSkip
            | Kind::Inter {
                pred: [Pred::Direct, _],
                ..
            } => {
                self.direct(info, &mut done, &[0, 1, 2, 3])?;
            }
            Kind::Inter { shape, .. } => {
                let (n, preds) = self.parts();
                for p in 0..n {
                    let (x, y, w, h) = self.part_rect(p);
                    let mut refs = [-1i8; 2];
                    let mut mvs = [[0i32; 2]; 2];
                    for list in 0..2 {
                        if preds[p].uses(list) {
                            let r = self.mb.ref_idx[list][p];
                            self.check_ref(list, r)?;
                            let mvp = self.mvp(
                                info,
                                done,
                                list,
                                x as i32,
                                y as i32,
                                w as i32,
                                h as i32,
                                r as i32,
                                Some((shape, p)),
                            );
                            let d = self.mb.mvd[list][p * 4];
                            refs[list] = r;
                            mvs[list] = add_mvd(mvp, d)?;
                        }
                    }
                    self.set_motion(info, &mut done, x, y, w, h, refs, mvs);
                }
            }
            Kind::Sub8x8 { .. } => {
                for p in 0..4 {
                    let sub = self.mb.subs[p];
                    if sub.pred == Pred::Direct {
                        self.direct(info, &mut done, &[p])?;
                        continue;
                    }
                    for k in 0..sub.count() {
                        let (x, y, w, h) = self.sub_rect(p, k);
                        let mut refs = [-1i8; 2];
                        let mut mvs = [[0i32; 2]; 2];
                        for list in 0..2 {
                            if sub.pred.uses(list) {
                                let r = self.mb.ref_idx[list][p];
                                self.check_ref(list, r)?;
                                let mvp = self.mvp(
                                    info, done, list, x as i32, y as i32, w as i32, h as i32,
                                    r as i32, None,
                                );
                                let d = self.mb.mvd[list][p * 4 + k];
                                refs[list] = r;
                                mvs[list] = add_mvd(mvp, d)?;
                            }
                        }
                        self.set_motion(info, &mut done, x, y, w, h, refs, mvs);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn check_ref(&self, list: usize, r: i8) -> Result<()> {
        if r < 0 || r as usize >= self.refs[list].len() {
            return Err(Error::Invalid("reference index has no picture"));
        }
        Ok(())
    }

    /// Collocated motion (8.4.1.2.1) for raster 4x4 block `b4`:
    /// (refIdxCol, mvCol, picture referenced by the collocated block).
    fn collocated(&self, b4: usize) -> Result<(i32, [i32; 2], i32)> {
        let col = self.refs[1]
            .first()
            .ok_or(Error::Invalid("direct prediction without RefPicList1[0]"))?;
        let m = col.pic.info(self.addr)?;
        let b = if self.sps.direct_8x8_inference_flag {
            let q = quad_of(b4);
            (q / 2) * 12 + (q % 2) * 3
        } else {
            b4
        };
        if m.intra || !m.decoded() {
            return Ok((-1, [0, 0], -1));
        }
        let q = quad_of(b);
        if m.ref_idx[0][q] >= 0 {
            Ok((m.ref_idx[0][q] as i32, m.mv[0][b], m.ref_pic[0][q]))
        } else {
            Ok((m.ref_idx[1][q] as i32, m.mv[1][b], m.ref_pic[1][q]))
        }
    }

    /// Direct prediction (8.4.1.2) for the given 8x8 quadrants.
    fn direct(&mut self, info: &mut MbInfo, done: &mut u16, quads: &[usize]) -> Result<()> {
        if self.refs[1].is_empty() || self.refs[0].is_empty() {
            return Err(Error::Invalid(
                "direct prediction without reference pictures",
            ));
        }
        if self.sh.direct_spatial_mv_pred_flag {
            // Reference indices and predictors from the macroblock-level
            // neighbours (identical for every block of the macroblock).
            let mut refs = [0i32; 2];
            for (list, slot) in refs.iter_mut().enumerate() {
                let [a, b, c] = self.nb_abc(info, 0, list, 0, 0, 16);
                *slot = min_positive(a.ref_idx, min_positive(b.ref_idx, c.ref_idx));
            }
            let zero_pred = refs[0] < 0 && refs[1] < 0;
            if zero_pred {
                refs = [0, 0];
            }
            let mut mvp = [[0i32; 2]; 2];
            if !zero_pred {
                for list in 0..2 {
                    if refs[list] >= 0 {
                        mvp[list] = self.mvp(info, 0, list, 0, 0, 16, 16, refs[list], None);
                    }
                }
            }
            let l1_short = !self.refs[1][0].long_term;
            for &q in quads {
                for k in 0..4 {
                    let b4 = ZORDER_TO_RASTER[q * 4 + k];
                    let (ref_col, mv_col, _) = self.collocated(b4)?;
                    let col_zero = l1_short
                        && ref_col == 0
                        && (-1..=1).contains(&mv_col[0])
                        && (-1..=1).contains(&mv_col[1]);
                    let mut r = [-1i8; 2];
                    let mut mv = [[0i32; 2]; 2];
                    for list in 0..2 {
                        if refs[list] >= 0 {
                            r[list] = refs[list] as i8;
                            if !(zero_pred || (refs[list] == 0 && col_zero)) {
                                mv[list] = mvp[list];
                            }
                        }
                    }
                    let (x, y) = (4 * (b4 % 4), 4 * (b4 / 4));
                    self.set_motion(info, done, x, y, 4, 4, r, mv);
                }
            }
        } else {
            for &q in quads {
                for k in 0..4 {
                    let b4 = ZORDER_TO_RASTER[q * 4 + k];
                    let (ref_col, mv_col, pic_col) = self.collocated(b4)?;
                    let ref0 = if ref_col < 0 {
                        0
                    } else {
                        self.refs[0]
                            .iter()
                            .position(|r| r.pic.id == pic_col)
                            .unwrap_or(0)
                    };
                    let (mv0, mv1) = {
                        let p0 = &self.refs[0][ref0];
                        let p1 = &self.refs[1][0];
                        let td = p1.poc.saturating_sub(p0.poc).clamp(-128, 127);
                        if p0.long_term || td == 0 {
                            (mv_col, [0, 0])
                        } else {
                            let tb = self.cur.poc.saturating_sub(p0.poc).clamp(-128, 127);
                            let tx = (16384 + (td / 2).abs()) / td;
                            let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                            let m0 = [(dsf * mv_col[0] + 128) >> 8, (dsf * mv_col[1] + 128) >> 8];
                            let m1 = [m0[0] - mv_col[0], m0[1] - mv_col[1]];
                            (check_mv(m0)?, check_mv(m1)?)
                        }
                    };
                    let (x, y) = (4 * (b4 % 4), 4 * (b4 / 4));
                    self.set_motion(info, done, x, y, 4, 4, [ref0 as i8, 0], [mv0, mv1]);
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Reconstruction
    // ------------------------------------------------------------------

    fn recon_pcm(&mut self) {
        let (x0, y0) = (self.mb_x * 16, self.mb_y * 16);
        let pic = &mut self.cur.picture;
        for y in 0..16 {
            let w = pic.y.width;
            pic.y.data[(y0 + y) * w + x0..][..16]
                .copy_from_slice(&self.mb.pcm[y * 16..y * 16 + 16]);
        }
        if self.chroma {
            for c in 0..2 {
                let plane = if c == 0 { &mut pic.u } else { &mut pic.v };
                let w = plane.width;
                for y in 0..8 {
                    let src = 256 + c * 64 + y * 8;
                    plane.data[(self.mb_y * 8 + y) * w + self.mb_x * 8..][..8]
                        .copy_from_slice(&self.mb.pcm[src..src + 8]);
                }
            }
        }
    }

    fn sample_avail(&self, a: Option<usize>) -> bool {
        self.intra_avail_mb(a)
    }

    fn recon_intra(&mut self, info: &MbInfo) -> Result<()> {
        let (x0, y0) = (self.mb_x * 16, self.mb_y * 16);
        let a_ok = self.sample_avail(self.mb_a());
        let b_ok = self.sample_avail(self.mb_b());
        let c_ok = self.sample_avail(self.mb_c());
        let d_ok = self.sample_avail(self.mb_d());
        let stride = self.cur.picture.y.width;
        match self.mb.kind {
            Kind::I4x4 => {
                for z in 0..16 {
                    let b = ZORDER_TO_RASTER[z];
                    let (ox, oy) = (4 * (b % 4), 4 * (b / 4));
                    let has_left = ox > 0 || a_ok;
                    let has_top = oy > 0 || b_ok;
                    let has_tl = match (ox > 0, oy > 0) {
                        (true, true) => true,
                        (false, true) => a_ok,
                        (true, false) => b_ok,
                        _ => d_ok,
                    };
                    let has_tr = if oy == 0 {
                        if ox + 4 < 16 {
                            b_ok
                        } else {
                            c_ok
                        }
                    } else if ox + 4 >= 16 {
                        false
                    } else {
                        RASTER_TO_ZORDER[((oy - 4) / 4) * 4 + (ox + 4) / 4] < z
                    };
                    let mut e = Edge4::new();
                    let plane = &self.cur.picture.y.data;
                    let (px, py) = (x0 + ox, y0 + oy);
                    e.has_left = has_left;
                    e.has_top = has_top;
                    e.has_top_left = has_tl;
                    if has_top {
                        for i in 0..4 {
                            e.top[i] = plane[(py - 1) * stride + px + i] as i32;
                        }
                        for i in 4..8 {
                            e.top[i] = if has_tr {
                                plane[(py - 1) * stride + px + i] as i32
                            } else {
                                e.top[3]
                            };
                        }
                    }
                    if has_left {
                        for j in 0..4 {
                            e.left[j] = plane[(py + j) * stride + px - 1] as i32;
                        }
                    }
                    if has_tl {
                        e.top_left = plane[(py - 1) * stride + px - 1] as i32;
                    }
                    let dst = &mut self.cur.picture.y.data[py * stride + px..];
                    intra::pred4x4(dst, stride, info.intra_modes[b], &e);
                    if info.nz[b] != 0 {
                        let mut c = self.mb.luma[z];
                        transform::scale_4x4(
                            &mut c,
                            &self.ls.ls4[0][(info.qp % 6) as usize],
                            info.qp as i32,
                            false,
                        );
                        transform::idct4_add(
                            &c,
                            &mut self.cur.picture.y.data[py * stride + px..],
                            stride,
                        );
                    }
                }
            }
            Kind::I8x8 => {
                for q in 0..4 {
                    let (ox, oy) = (8 * (q % 2), 8 * (q / 2));
                    let has_left = ox > 0 || a_ok;
                    let has_top = oy > 0 || b_ok;
                    let has_tl = match (ox > 0, oy > 0) {
                        (true, true) => true,
                        (false, true) => a_ok,
                        (true, false) => b_ok,
                        _ => d_ok,
                    };
                    let has_tr = match q {
                        0 => b_ok,
                        1 => c_ok,
                        2 => true,
                        _ => false,
                    };
                    let mut e = Edge8::new();
                    let plane = &self.cur.picture.y.data;
                    let (px, py) = (x0 + ox, y0 + oy);
                    e.has_left = has_left;
                    e.has_top = has_top;
                    e.has_top_left = has_tl;
                    if has_top {
                        for i in 0..8 {
                            e.top[i] = plane[(py - 1) * stride + px + i] as i32;
                        }
                        for i in 8..16 {
                            e.top[i] = if has_tr {
                                plane[(py - 1) * stride + px + i] as i32
                            } else {
                                e.top[7]
                            };
                        }
                    }
                    if has_left {
                        for j in 0..8 {
                            e.left[j] = plane[(py + j) * stride + px - 1] as i32;
                        }
                    }
                    if has_tl {
                        e.top_left = plane[(py - 1) * stride + px - 1] as i32;
                    }
                    let dst = &mut self.cur.picture.y.data[py * stride + px..];
                    intra::pred8x8(dst, stride, info.intra_modes[ZORDER_TO_RASTER[q * 4]], &e);
                    if info.cbp >> q & 1 != 0 {
                        let mut c = self.mb.luma8[q];
                        transform::scale_8x8(
                            &mut c,
                            &self.ls.ls8[0][(info.qp % 6) as usize],
                            info.qp as i32,
                        );
                        transform::idct8_add(
                            &c,
                            &mut self.cur.picture.y.data[py * stride + px..],
                            stride,
                        );
                    }
                }
            }
            Kind::I16 { mode } => {
                let plane = &self.cur.picture.y.data;
                let mut top = [0i32; 16];
                let mut left = [0i32; 16];
                if b_ok {
                    for i in 0..16 {
                        top[i] = plane[(y0 - 1) * stride + x0 + i] as i32;
                    }
                }
                if a_ok {
                    for j in 0..16 {
                        left[j] = plane[(y0 + j) * stride + x0 - 1] as i32;
                    }
                }
                let tl = if d_ok {
                    Some(plane[(y0 - 1) * stride + x0 - 1] as i32)
                } else {
                    None
                };
                let dst = &mut self.cur.picture.y.data[y0 * stride + x0..];
                intra::pred16x16(
                    dst,
                    stride,
                    mode,
                    if b_ok { Some(&top) } else { None },
                    if a_ok { Some(&left) } else { None },
                    tl,
                );
                self.residual_luma(info, true);
            }
            _ => {}
        }
        self.recon_chroma_intra(info);
        self.residual_chroma(info);
        Ok(())
    }

    fn recon_chroma_intra(&mut self, info: &MbInfo) {
        if !self.chroma {
            return;
        }
        let a_ok = self.sample_avail(self.mb_a());
        let b_ok = self.sample_avail(self.mb_b());
        let d_ok = self.sample_avail(self.mb_d());
        let (x0, y0) = (self.mb_x * 8, self.mb_y * 8);
        for c in 0..2 {
            let plane = if c == 0 {
                &mut self.cur.picture.u
            } else {
                &mut self.cur.picture.v
            };
            let stride = plane.width;
            let mut top = [0i32; 8];
            let mut left = [0i32; 8];
            if b_ok {
                for i in 0..8 {
                    top[i] = plane.data[(y0 - 1) * stride + x0 + i] as i32;
                }
            }
            if a_ok {
                for j in 0..8 {
                    left[j] = plane.data[(y0 + j) * stride + x0 - 1] as i32;
                }
            }
            let tl = if d_ok {
                Some(plane.data[(y0 - 1) * stride + x0 - 1] as i32)
            } else {
                None
            };
            intra::pred_chroma(
                &mut plane.data[y0 * stride + x0..],
                stride,
                info.chroma_pred_mode,
                if b_ok { Some(&top) } else { None },
                if a_ok { Some(&left) } else { None },
                tl,
            );
        }
    }

    /// Luma residual for Intra_16x16 (with DC) and inter macroblocks.
    fn residual_luma(&mut self, info: &MbInfo, intra16: bool) {
        let (x0, y0) = (self.mb_x * 16, self.mb_y * 16);
        let stride = self.cur.picture.y.width;
        let qp = info.qp as i32;
        let m = (qp % 6) as usize;
        if intra16 {
            let mut dc = self.mb.dc;
            let has_dc = dc.iter().any(|&v| v != 0);
            if has_dc {
                transform::luma_dc_16x16(&mut dc, self.ls.ls4[0][m][0], qp);
            }
            for z in 0..16 {
                let b = ZORDER_TO_RASTER[z];
                if !has_dc && info.nz[b] == 0 {
                    continue;
                }
                let mut c = self.mb.luma[z];
                c[0] = dc[b];
                transform::scale_4x4(&mut c, &self.ls.ls4[0][m], qp, true);
                let (px, py) = (x0 + 4 * (b % 4), y0 + 4 * (b / 4));
                transform::idct4_add(&c, &mut self.cur.picture.y.data[py * stride + px..], stride);
            }
            return;
        }
        if info.cbp & 15 == 0 {
            return;
        }
        if info.transform8 {
            for q in 0..4 {
                if info.cbp >> q & 1 == 0 {
                    continue;
                }
                let mut c = self.mb.luma8[q];
                transform::scale_8x8(&mut c, &self.ls.ls8[1][m], qp);
                let (px, py) = (x0 + 8 * (q % 2), y0 + 8 * (q / 2));
                transform::idct8_add(&c, &mut self.cur.picture.y.data[py * stride + px..], stride);
            }
        } else {
            for z in 0..16 {
                let b = ZORDER_TO_RASTER[z];
                if info.nz[b] == 0 {
                    continue;
                }
                let mut c = self.mb.luma[z];
                transform::scale_4x4(&mut c, &self.ls.ls4[3][m], qp, false);
                let (px, py) = (x0 + 4 * (b % 4), y0 + 4 * (b / 4));
                transform::idct4_add(&c, &mut self.cur.picture.y.data[py * stride + px..], stride);
            }
        }
    }

    fn residual_chroma(&mut self, info: &MbInfo) {
        if !self.chroma || info.cbp >> 4 == 0 {
            return;
        }
        let (x0, y0) = (self.mb_x * 8, self.mb_y * 8);
        for comp in 0..2 {
            let qpc = info.qpc[comp] as i32;
            let m = (qpc % 6) as usize;
            let list = if info.intra { 1 + comp } else { 4 + comp };
            let mut dc = self.mb.cdc[comp];
            transform::chroma_dc_420(&mut dc, self.ls.ls4[list][m][0], qpc);
            let plane = if comp == 0 {
                &mut self.cur.picture.u
            } else {
                &mut self.cur.picture.v
            };
            let stride = plane.width;
            for b in 0..4 {
                let mut c = self.mb.cac[comp][b];
                c[0] = dc[b];
                if c.iter().all(|&v| v == 0) {
                    continue;
                }
                transform::scale_4x4(&mut c, &self.ls.ls4[list][m], qpc, true);
                let (px, py) = (x0 + 4 * (b % 2), y0 + 4 * (b / 2));
                transform::idct4_add(&c, &mut plane.data[py * stride + px..], stride);
            }
        }
    }

    /// Implicit bi-prediction weights (8.4.2.3.1) for a refIdx pair.
    fn implicit_weights(&self, r0: usize, r1: usize) -> (i32, i32) {
        let p0 = &self.refs[0][r0];
        let p1 = &self.refs[1][r1];
        let td = p1.poc.saturating_sub(p0.poc).clamp(-128, 127);
        if td == 0 || p0.long_term || p1.long_term {
            return (32, 32);
        }
        let tb = self.cur.poc.saturating_sub(p0.poc).clamp(-128, 127);
        let tx = (16384 + (td / 2).abs()) / td;
        let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
        if (dsf >> 2) < -64 || (dsf >> 2) > 128 {
            (32, 32)
        } else {
            (64 - (dsf >> 2), dsf >> 2)
        }
    }

    fn recon_inter(&mut self, info: &MbInfo) -> Result<()> {
        // Uniform-motion rectangles: partitions, sub-partitions, or
        // 4x4 / 8x8 cells for direct prediction.
        let mut rects: [(usize, usize, usize, usize); 16] = [(0, 0, 0, 0); 16];
        let mut n = 0;
        let direct_cell = if self.sps.direct_8x8_inference_flag {
            8
        } else {
            4
        };
        let push_direct =
            |q: usize, rects: &mut [(usize, usize, usize, usize); 16], n: &mut usize| {
                let (qx, qy) = (8 * (q % 2), 8 * (q / 2));
                for yy in (qy..qy + 8).step_by(direct_cell) {
                    for xx in (qx..qx + 8).step_by(direct_cell) {
                        rects[*n] = (xx, yy, direct_cell, direct_cell);
                        *n += 1;
                    }
                }
            };
        match self.mb.kind {
            Kind::PSkip => {
                rects[0] = (0, 0, 16, 16);
                n = 1;
            }
            Kind::BSkip
            | Kind::Inter {
                pred: [Pred::Direct, _],
                ..
            } => {
                for q in 0..4 {
                    push_direct(q, &mut rects, &mut n);
                }
            }
            Kind::Inter { .. } => {
                let (np, _) = self.parts();
                for p in 0..np {
                    rects[n] = self.part_rect(p);
                    n += 1;
                }
            }
            Kind::Sub8x8 { .. } => {
                for p in 0..4 {
                    if self.mb.subs[p].pred == Pred::Direct {
                        push_direct(p, &mut rects, &mut n);
                    } else {
                        for k in 0..self.mb.subs[p].count() {
                            rects[n] = self.sub_rect(p, k);
                            n += 1;
                        }
                    }
                }
            }
            _ => return Ok(()),
        }
        for &(x, y, w, h) in &rects[..n] {
            self.predict_rect(info, x, y, w, h)?;
        }
        Ok(())
    }

    fn predict_rect(
        &mut self,
        info: &MbInfo,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) -> Result<()> {
        let b4 = (y / 4) * 4 + x / 4;
        let q = quad_of(b4);
        let refs = [info.ref_idx[0][q], info.ref_idx[1][q]];
        let mvs = [info.mv[0][b4], info.mv[1][b4]];
        let (gx, gy) = ((self.mb_x * 16 + x) as i32, (self.mb_y * 16 + y) as i32);
        let (cw, ch) = (w / 2, h / 2);
        let used = [refs[0] >= 0, refs[1] >= 0];
        for list in 0..2 {
            if used[list] && self.refs[list].get(refs[list] as usize).is_none() {
                return Err(Error::Invalid("reference index has no picture"));
            }
        }
        // Weighted sample prediction mode (8.4.2.3): weights are looked up
        // before the picture is borrowed for writing.
        let unit = [Weight {
            w: 1,
            o: 0,
            log_wd: 0,
        }; 3];
        enum Mode {
            Copy(usize),
            Uni(usize, [Weight; 3]),
            Average,
            Bi([Weight; 3], [Weight; 3]),
        }
        let mode = match used {
            [true, true] => {
                if self.explicit {
                    let w0 = self.weights[0]
                        .get(refs[0] as usize)
                        .copied()
                        .unwrap_or(unit);
                    let w1 = self.weights[1]
                        .get(refs[1] as usize)
                        .copied()
                        .unwrap_or(unit);
                    Mode::Bi(w0, w1)
                } else if self.implicit {
                    let (a, b) = self.implicit_weights(refs[0] as usize, refs[1] as usize);
                    let wa = Weight {
                        w: a,
                        o: 0,
                        log_wd: 5,
                    };
                    let wb = Weight {
                        w: b,
                        o: 0,
                        log_wd: 5,
                    };
                    Mode::Bi([wa; 3], [wb; 3])
                } else {
                    Mode::Average
                }
            }
            [true, false] | [false, true] => {
                let list = if used[0] { 0 } else { 1 };
                match self.explicit {
                    true => match self.weights[list].get(refs[list] as usize).copied() {
                        Some(wt) => Mode::Uni(list, wt),
                        None => Mode::Copy(list),
                    },
                    false => Mode::Copy(list),
                }
            }
            _ => return Err(Error::Invalid("inter partition without prediction list")),
        };
        let chroma = self.chroma;
        let pic = &mut self.cur.picture;
        let ys = pic.y.width;
        let cs = pic.u.width;
        let (cx, cy) = (gx as usize / 2, gy as usize / 2);
        let lo = gy as usize * ys + gx as usize;
        let co = cy * cs + cx;
        // A reference may still be decoding on another thread: wait until
        // every row the interpolation can touch is final. The 6-tap window
        // reaches 3 rows below the block and the bilinear one 1 row; rows
        // outside the picture clamp to its edge (8-229, 8-240).
        let rp = |list: usize| -> Result<&crate::shared::SharedPicture> {
            let r = &self.refs[list][refs[list] as usize].pic;
            let luma_lines = gy + (mvs[list][1] >> 2) + h as i32 + 3;
            let chroma_lines = if chroma {
                cy as i32 + (mvs[list][1] >> 3) + ch as i32 + 1
            } else {
                0
            };
            // Coordinates clamp into the picture, so at least the first line
            // of each plane is always read.
            r.wait(
                luma_lines.max(1) as usize,
                if chroma {
                    chroma_lines.max(1) as usize
                } else {
                    0
                },
            )?;
            Ok(r)
        };
        if let Mode::Copy(list) = mode {
            // Plain prediction: interpolate straight into the picture.
            let r = rp(list)?;
            inter::mc_luma(
                r.plane(0),
                gx,
                gy,
                w,
                h,
                mvs[list],
                &mut pic.y.data[lo..],
                ys,
            );
            if chroma {
                let (cxi, cyi) = (cx as i32, cy as i32);
                inter::mc_chroma(
                    r.plane(1),
                    cxi,
                    cyi,
                    cw,
                    ch,
                    mvs[list],
                    &mut pic.u.data[co..],
                    cs,
                );
                inter::mc_chroma(
                    r.plane(2),
                    cxi,
                    cyi,
                    cw,
                    ch,
                    mvs[list],
                    &mut pic.v.data[co..],
                    cs,
                );
            }
            return Ok(());
        }
        let mut luma = [[0u8; 256]; 2];
        let mut cpred = [[[0u8; 64]; 2]; 2];
        for list in 0..2 {
            if !used[list] {
                continue;
            }
            let r = rp(list)?;
            inter::mc_luma(r.plane(0), gx, gy, w, h, mvs[list], &mut luma[list], w);
            if chroma {
                let (cxi, cyi) = (cx as i32, cy as i32);
                inter::mc_chroma(
                    r.plane(1),
                    cxi,
                    cyi,
                    cw,
                    ch,
                    mvs[list],
                    &mut cpred[list][0],
                    cw,
                );
                inter::mc_chroma(
                    r.plane(2),
                    cxi,
                    cyi,
                    cw,
                    ch,
                    mvs[list],
                    &mut cpred[list][1],
                    cw,
                );
            }
        }
        // Combine the predictions straight into the picture.
        let op = |c: usize| match mode {
            Mode::Average => inter::Combine::Average,
            Mode::Bi(w0, w1) => inter::Combine::Bi(w0[c], w1[c]),
            Mode::Uni(_, wt) => inter::Combine::Uni(wt[c]),
            Mode::Copy(_) => unreachable!(),
        };
        // Single-list weighting reads the used list as block `a`.
        let (l0, l1) = match mode {
            Mode::Uni(1, _) => (1, 0),
            _ => (0, 1),
        };
        inter::combine_block(&mut pic.y.data[lo..], ys, &luma[l0], &luma[l1], w, h, op(0));
        if chroma {
            for c in 0..2 {
                let plane = if c == 0 {
                    &mut pic.u.data
                } else {
                    &mut pic.v.data
                };
                inter::combine_block(
                    &mut plane[co..],
                    cs,
                    &cpred[l0][c],
                    &cpred[l1][c],
                    cw,
                    ch,
                    op(1 + c),
                );
            }
        }
        Ok(())
    }
}

/// SliceQPY = 26 + pic_init_qp_minus26 + slice_qp_delta, 0 to 51 for
/// 8-bit luma (7.4.3).
pub(crate) fn slice_qp(pps: &Pps, slice_qp_delta: i32) -> Result<i32> {
    match (26 + pps.pic_init_qp_minus26).checked_add(slice_qp_delta) {
        Some(qp @ 0..=51) => Ok(qp),
        _ => Err(Error::Invalid("SliceQPY out of range")),
    }
}

/// Motion vector components lie within -8192 to 8191.75 luma samples at
/// every level (A.3.1 l; the vertical limit is no wider), 16 bits in
/// quarter-sample units.
fn check_mv(mv: [i32; 2]) -> Result<[i32; 2]> {
    if mv.iter().all(|&c| i16::try_from(c).is_ok()) {
        Ok(mv)
    } else {
        Err(Error::Invalid("motion vector out of range"))
    }
}

/// Predictor plus difference (8.4.1). The predictor is in range, so a sum
/// that wraps cannot land back in range.
fn add_mvd(mvp: [i32; 2], d: [i32; 2]) -> Result<[i32; 2]> {
    check_mv([mvp[0].wrapping_add(d[0]), mvp[1].wrapping_add(d[1])])
}

fn fill_mvd(
    info: &mut MbInfo,
    list: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
) {
    let ax = mx.unsigned_abs().min(255) as u8;
    let ay = my.unsigned_abs().min(255) as u8;
    for yy in (y..y + h).step_by(4) {
        for xx in (x..x + w).step_by(4) {
            info.mvd[list][(yy / 4) * 4 + xx / 4] = [ax, ay];
        }
    }
}

fn median(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(a.min(b).max(c))
}

fn min_positive(x: i32, y: i32) -> i32 {
    if x >= 0 && y >= 0 {
        x.min(y)
    } else {
        x.max(y)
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
