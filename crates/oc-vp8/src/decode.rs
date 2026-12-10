//! Frame-level orchestration: partition splitting, macroblock header
//! and token decoding, intra/inter reconstruction, loop filtering and
//! reference-frame management (RFC 6386 sections 9-11).

use crate::booldec::{read_token, BoolDecoder};
use crate::error::{Error, Result};
use crate::header::{
    apply_entropy_refresh, parse_compressed_header, parse_uncompressed, FrameHeader,
    FrameType, HeaderState,
};
use crate::loopfilter;
use crate::predict::*;
use crate::probs::{FrameProbs, BT_UVAC, BT_Y2DC, BT_YAC};
use crate::tables::*;

/// A decoded frame: tightly packed cropped planes (8-bit samples).
#[derive(Clone, Debug)]
pub struct Decoded {
    pub planes: [Vec<u16>; 3],
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
}

#[derive(Clone, Debug)]
struct StoredFrame {
    planes: [Vec<i32>; 3],
    stride: [usize; 3],
    pw: [usize; 3],
    ph: [usize; 3],
    width: usize,
    height: usize,
    mb_cols: usize,
    mb_rows: usize,
}

impl StoredFrame {
    fn blank(width: usize, height: usize) -> Self {
        let mb_cols = (width + 15) / 16;
        let mb_rows = (height + 15) / 16;
        let pw = [mb_cols * 16, mb_cols * 8, mb_cols * 8];
        let ph = [mb_rows * 16, mb_rows * 8, mb_rows * 8];
        StoredFrame {
            planes: [
                vec![0; pw[0] * ph[0]],
                vec![0; pw[1] * ph[1]],
                vec![0; pw[2] * ph[2]],
            ],
            stride: pw,
            pw,
            ph,
            width,
            height,
            mb_cols,
            mb_rows,
        }
    }
}

/// Per-macroblock bookkeeping needed by neighbours and the loop filter.
#[derive(Clone, Debug)]
struct MbInfo {
    y_mode: u32, // 0 DC,1 V,2 H,3 TM,4 B_PRED (intra longhand)
    uv_mode: u32,
    seg: usize,
    ref_kind: u8, // 0 last, 1 golden, 2 altref, 3 intra
    mv: (i32, i32),
    sub_mv: [(i32, i32); 4],
    split: bool,
    b_modes: [u32; 16],
    intra: bool,
}

impl Default for MbInfo {
    fn default() -> Self {
        MbInfo {
            y_mode: 0,
            uv_mode: 0,
            seg: 0,
            ref_kind: 3,
            mv: (0, 0),
            sub_mv: [(0, 0); 4],
            split: false,
            b_modes: [0; 16],
            intra: true,
        }
    }
}

pub struct DecoderState {
    hs: HeaderState,
    width: usize,
    height: usize,
    last: Option<StoredFrame>,
    golden: Option<StoredFrame>,
    altref: Option<StoredFrame>,
}

impl DecoderState {
    pub fn new() -> Self {
        DecoderState {
            hs: HeaderState::new(),
            width: 0,
            height: 0,
            last: None,
            golden: None,
            altref: None,
        }
    }

    fn ref_frame(&self, kind: u8) -> Option<&StoredFrame> {
        match kind {
            0 => self.last.as_ref().or(self.golden.as_ref()),
            1 => self.golden.as_ref().or(self.last.as_ref()),
            _ => self.altref.as_ref().or(self.last.as_ref()),
        }
    }

    /// Decode one packet (one IVF frame / MP4 sample). Returns the
    /// frames to display (empty for hidden frames).
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<Decoded>> {
        let (ftype, show, wtag, htag, part1_off, part1_size) = parse_uncompressed(data)?;
        let key = ftype == FrameType::Key;
        let (width, height) = if key {
            self.width = wtag;
            self.height = htag;
            (wtag, htag)
        } else {
            if self.width == 0 {
                return Err(Error::Invalid("inter frame before keyframe"));
            }
            (self.width, self.height)
        };
        if data.len() < part1_off + part1_size {
            return Err(Error::UnexpectedEof);
        }
        let mut frame = StoredFrame::blank(width, height);
        let mb_cols = frame.mb_cols;
        let mb_rows = frame.mb_rows;

        apply_entropy_refresh(&mut self.hs, ftype, show, None);
        let mut dec0 = BoolDecoder::new(&data[part1_off..part1_off + part1_size]);
        let header = parse_compressed_header(
            &mut dec0,
            ftype,
            show,
            width,
            height,
            part1_size,
            part1_off,
            &mut self.hs,
            width,
            height,
        )?;

        // Partition byte ranges after the first.
        let num_parts = header.num_partitions.max(1);
        let rest = &data[part1_off + part1_size..];
        let mut part_ranges: Vec<&[u8]> = Vec::with_capacity(num_parts);
        if num_parts > 1 {
            let chunk = rest.len() / (num_parts - 1);
            for i in 0..num_parts - 1 {
                let start = i * chunk;
                let end = if i == num_parts - 2 {
                    rest.len()
                } else {
                    start + chunk
                };
                part_ranges.push(&rest[start..end]);
            }
        }

        // Per-partition decoding state.
        struct PartState {
            coef_cycle: [[[[u8; 11]; 3]; 8]; 4],
            probs: FrameProbs,
        }
        let mut parts: Vec<PartState> = Vec::with_capacity(num_parts);
        for p in 0..num_parts {
            let probs = if p == 0 {
                self.hs.probs.clone()
            } else {
                self.hs.probs.clone()
            };
            parts.push(PartState {
                coef_cycle: FrameProbs::new().coef_probs,
                probs,
            });
        }
        let mut decs: Vec<Option<BoolDecoder>> = Vec::with_capacity(num_parts);
        decs.push(Some(dec0));
        for r in &part_ranges {
            decs.push(Some(BoolDecoder::new(r)));
        }

        let mut infos = vec![MbInfo::default(); mb_cols * mb_rows];
        let mut nz_y = vec![[false; 16]; mb_cols * mb_rows];
        let mut nz_y2 = vec![false; mb_cols * mb_rows];
        let mut nz_u = vec![[false; 4]; mb_cols * mb_rows];
        let mut nz_v = vec![[false; 4]; mb_cols * mb_rows];

        let mut ctx = DecodeCtx {
            header: &header,
            frame: &mut frame,
            infos: &mut infos,
            nz_y: &mut nz_y,
            nz_y2: &mut nz_y2,
            nz_u: &mut nz_u,
            nz_v: &mut nz_v,
            mb_cols,
        };

        for mb_y in 0..mb_rows {
            for mb_x in 0..mb_cols {
                let idx = mb_y * mb_cols + mb_x;
                let p = idx % num_parts;
                let dec = decs[p].as_mut().expect("partition decoder");
                let part = &mut parts[p];
                let probs = &mut part.probs;
                let coef = &mut part.coef_cycle;
                // Reference frames are borrowed from self; decode one
                // MB with a helper that needs &self for references.
                self.decode_mb(
                    &mut ctx,
                    dec,
                    probs,
                    coef,
                    mb_x,
                    mb_y,
                    idx,
                )?;
            }
        }
        drop(ctx);

        // Loop filter.
        self.apply_loop_filter(&mut frame, &header, &infos);

        // Save probability snapshot from partition 0.
        let saved_probs = parts[0].probs.clone();
        self.hs.probs = saved_probs.clone();

        // Reference-frame bookkeeping.
        let mut becomes_last = false;
        if key {
            becomes_last = true;
            self.hs.last_probs = saved_probs.clone();
        } else if show {
            becomes_last = true;
            self.hs.last_probs = saved_probs.clone();
        }
        if header.refresh_golden {
            self.golden = Some(frame.clone());
            self.hs.golden_probs = saved_probs.clone();
        }
        if header.refresh_altref {
            self.altref = Some(frame.clone());
            self.hs.altref_probs = saved_probs.clone();
        }
        if becomes_last {
            self.last = Some(frame.clone());
        }
        if key && self.golden.is_none() {
            self.golden = Some(frame.clone());
            self.hs.golden_probs = saved_probs.clone();
        }
        if key && self.altref.is_none() {
            self.altref = Some(frame.clone());
            self.hs.altref_probs = saved_probs.clone();
        }

        if show {
            Ok(vec![pack(&frame)])
        } else {
            Ok(Vec::new())
        }
    }

    fn apply_loop_filter(
        &self,
        frame: &mut StoredFrame,
        header: &FrameHeader,
        infos: &[MbInfo],
    ) {
        let mb_cols = frame.mb_cols;
        let sharp = header.sharpness;
        // Effective level for the MB at (mx,my) with mode delta index.
        let mb_level = |mx: usize, my: usize, infos: &[MbInfo]| -> i32 {
            let info = &infos[my * mb_cols + mx];
            let seg = if header.segment_active {
                info.seg
            } else {
                0
            };
            let feat = &self.hs.seg_features[seg];
            let mut base = if header.segment_active {
                if feat.filter_active {
                    if feat.mode_delta {
                        header.filter_level + feat.filter_delta
                    } else {
                        feat.filter_delta
                    }
                } else {
                    header.filter_level
                }
            } else {
                header.filter_level
            };
            if header.segment_active && feat.filter_active && !feat.mode_delta {
                base = feat.filter_delta;
            }
            let mut level = base;
            if info.ref_kind < 3 {
                level += self.hs.lf_delta_ref[info.ref_kind as usize];
            }
            let mode_idx = match info.y_mode {
                DC_PRED => 0,
                V_PRED => 1,
                H_PRED => 2,
                _ => 3,
            };
            level += self.hs.lf_delta_mode[mode_idx];
            level.clamp(0, 63)
        };

        // Vertical luma edges (every 4 px).
        let infos_ref = infos;
        loopfilter::filter_vertical(
            &mut frame.planes[0],
            frame.stride[0],
            frame.pw[0],
            frame.ph[0],
            4,
            sharp,
            |x, y| {
                let mx = (x / 16).min(mb_cols - 1);
                let my = (y / 16).min(frame.mb_rows - 1);
                // Edge inside an MB uses that MB; edge on a boundary
                // uses the MB to the left (x/16 - 1 when x%16==0).
                let emx = if x % 16 == 0 { mx.saturating_sub(1) } else { mx };
                mb_level(emx, my, infos_ref)
            },
        );
        // Horizontal luma edges.
        loopfilter::filter_horizontal(
            &mut frame.planes[0],
            frame.stride[0],
            frame.pw[0],
            frame.ph[0],
            4,
            sharp,
            |x, y| {
                let my = (y / 16).min(frame.mb_rows - 1);
                let mx = (x / 16).min(mb_cols - 1);
                let emy = if y % 16 == 0 { my.saturating_sub(1) } else { my };
                mb_level(mx, emy, infos_ref)
            },
        );
        // Chroma edges (every 4 chroma px == block edges), MB level only.
        for plane in 1..3 {
            loopfilter::filter_vertical(
                &mut frame.planes[plane],
                frame.stride[plane],
                frame.pw[plane],
                frame.ph[plane],
                4,
                sharp,
                |x, y| {
                    let mx = (x / 8).min(mb_cols - 1);
                    let my = (y / 8).min(frame.mb_rows - 1);
                    let emx = if x % 8 == 0 { mx.saturating_sub(1) } else { mx };
                    mb_level(emx, my, infos_ref)
                },
            );
            loopfilter::filter_horizontal(
                &mut frame.planes[plane],
                frame.stride[plane],
                frame.pw[plane],
                frame.ph[plane],
                4,
                sharp,
                |x, y| {
                    let my = (y / 8).min(frame.mb_rows - 1);
                    let mx = (x / 8).min(mb_cols - 1);
                    let emy = if y % 8 == 0 { my.saturating_sub(1) } else { my };
                    mb_level(mx, emy, infos_ref)
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_mb(
        &self,
        ctx: &mut DecodeCtx,
        dec: &mut BoolDecoder,
        probs: &mut FrameProbs,
        coef: &mut [[[[u8; 11]; 3]; 8]; 4],
        mb_x: usize,
        mb_y: usize,
        idx: usize,
    ) -> Result<()> {
        let key = ctx.header.frame_type == FrameType::Key;
        let mut info = MbInfo::default();

        if key {
            info.intra = true;
            info.ref_kind = 3;
            let above_mode = if mb_y > 0 {
                ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x].y_mode
            } else {
                DC_PRED
            };
            let left_mode = if mb_x > 0 {
                ctx.infos[mb_y * ctx.mb_cols + mb_x - 1].y_mode
            } else {
                DC_PRED
            };
            let kf_ctx = ((above_mode > 0) as usize) * 2 + ((left_mode > 0) as usize);
            let y_mode = read_token(
                dec,
                &KF_Y_MODE_TREE,
                &mut probs.kf_y_mode_prob[kf_ctx][..],
            );
            info.y_mode = y_mode;
            let auv = if mb_y > 0 {
                ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x].uv_mode
            } else {
                0
            };
            let luv = if mb_x > 0 {
                ctx.infos[mb_y * ctx.mb_cols + mb_x - 1].uv_mode
            } else {
                0
            };
            let uv_ctx = ((auv > 0) as usize) + ((luv > 0) as usize);
            let uv_mode = read_token(
                dec,
                &KF_UV_MODE_TREE,
                &mut probs.kf_uv_mode_prob[uv_ctx][..],
            );
            info.uv_mode = uv_mode;
            if y_mode == B_PRED {
                info.b_modes = self.decode_b_modes(ctx, dec, probs, mb_x, mb_y, idx);
            }
            self.reconstruct_intra(ctx, dec, probs, coef, mb_x, mb_y, idx, &info)?;
        } else {
            // Inter.
            let skip = dec.read_bool(probs.prob_skip_false) == 1;
            if skip {
                // Inherit previous MB's reference/motion (first MB: last, zero).
                let prev = if idx > 0 {
                    ctx.infos[idx - 1].clone()
                } else {
                    MbInfo::default()
                };
                info.intra = false;
                info.ref_kind = if prev.ref_kind < 3 { prev.ref_kind } else { 0 };
                info.mv = prev.mv;
                info.sub_mv = prev.sub_mv;
                info.split = prev.split;
                info.seg = prev.seg;
                info.y_mode = prev.y_mode;
                info.uv_mode = prev.uv_mode;
                self.reconstruct_inter(ctx, dec, probs, coef, mb_x, mb_y, idx, &info, true)?;
            } else {
                if ctx.header.segment_active {
                    let aseg = if mb_y > 0 {
                        ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x].seg
                    } else {
                        0
                    };
                    let lseg = if mb_x > 0 {
                        ctx.infos[mb_y * ctx.mb_cols + mb_x - 1].seg
                    } else {
                        0
                    };
                    let sctx = ((aseg > 0) as usize) + ((lseg > 0) as usize);
                    // Balanced 2-level tree over the four segment ids,
                    // probabilities indexed by context.
                    let b1 = dec.read_bool(probs.segment_id_prob[sctx]);
                    let root = probs.segment_id_prob[sctx];
                    probs.segment_id_prob[sctx] = crate::booldec::update_prob(root, b1);
                    let b2 = dec.read_bool(probs.segment_id_prob[sctx]);
                    let root2 = probs.segment_id_prob[sctx];
                    probs.segment_id_prob[sctx] = crate::booldec::update_prob(root2, b2);
                    info.seg = ((b1 as usize) << 1) | (b2 as usize);
                }
                let mode_tok = read_token(dec, &MB_MODE_TREE, &mut probs.mb_mode_prob[..]);
                match mode_tok {
                    0 => {
                        // SPLIT_MV
                        info.split = true;
                        info.intra = false;
                        info.ref_kind = self.read_ref(dec, probs);
                        for s in 0..4 {
                            info.sub_mv[s] =
                                self.read_mv(ctx, dec, probs, mb_x, mb_y, idx, Some(s));
                        }
                        info.mv = info.sub_mv[0];
                        info.y_mode = 0;
                        self.reconstruct_inter(
                            ctx, dec, probs, coef, mb_x, mb_y, idx, &info, false,
                        )?;
                    }
                    1 => {
                        // NEW_MV
                        info.intra = false;
                        info.ref_kind = self.read_ref(dec, probs);
                        info.mv = (
                            self.read_new_component(dec, probs, 0),
                            self.read_new_component(dec, probs, 1),
                        );
                        self.reconstruct_inter(
                            ctx, dec, probs, coef, mb_x, mb_y, idx, &info, false,
                        )?;
                    }
                    2 => {
                        // ZERO_MV
                        info.intra = false;
                        info.ref_kind = self.read_ref(dec, probs);
                        info.mv = (0, 0);
                        self.reconstruct_inter(
                            ctx, dec, probs, coef, mb_x, mb_y, idx, &info, false,
                        )?;
                    }
                    3 => {
                        // MV (per-component neighbour selection)
                        info.intra = false;
                        info.ref_kind = self.read_ref(dec, probs);
                        info.mv = self.read_mv(ctx, dec, probs, mb_x, mb_y, idx, None);
                        self.reconstruct_inter(
                            ctx, dec, probs, coef, mb_x, mb_y, idx, &info, false,
                        )?;
                    }
                    4..=8 => {
                        // Intra 16x16 / B_PRED inside an inter frame.
                        info.intra = true;
                        info.ref_kind = 3;
                        info.y_mode = mode_tok - 4;
                        let auv = if mb_y > 0 {
                            ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x].uv_mode
                        } else {
                            0
                        };
                        let luv = if mb_x > 0 {
                            ctx.infos[mb_y * ctx.mb_cols + mb_x - 1].uv_mode
                        } else {
                            0
                        };
                        let uv_ctx = ((auv > 0) as usize) + ((luv > 0) as usize);
                        info.uv_mode = read_token(
                            dec,
                            &UV_MODE_TREE,
                            &mut probs.uv_mode_prob[uv_ctx][..],
                        );
                        if info.y_mode == B_PRED {
                            info.b_modes =
                                self.decode_b_modes(ctx, dec, probs, mb_x, mb_y, idx);
                        }
                        self.reconstruct_intra(
                            ctx, dec, probs, coef, mb_x, mb_y, idx, &info,
                        )?;
                    }
                    _ => return Err(Error::Invalid("inter mb mode token")),
                }
            }
        }

        ctx.infos[idx] = info;
        Ok(())
    }

    fn read_ref(&self, dec: &mut BoolDecoder, probs: &mut FrameProbs) -> u8 {
        read_token(dec, &REF_FRAME_TREE, &mut probs.ref_frame_prob[..]) as u8
    }

    /// Read a new absolute MV component: magnitude category tree, extra
    /// literal bits, sign bit.
    fn read_new_component(&self, dec: &mut BoolDecoder, probs: &mut FrameProbs, comp: usize) -> i32 {
        let ctx = comp.min(2);
        let tok = read_token(dec, &MVMAG_TREE, &mut probs.mvmag_prob[ctx][..]);
        let mag = read_mvmag_extra(dec, tok);
        let sign = dec.read_bool(probs.mvsign_prob[comp]);
        probs.mvsign_prob[comp] = crate::booldec::update_prob(probs.mvsign_prob[comp], sign);
        if sign == 1 {
            -mag
        } else {
            mag
        }
    }

    /// Read an MV (per-component neighbour/near/far/new selection).
    /// `sub` is Some(subblock index) for SPLIT_MV (neighbours are the
    /// already-decoded subblocks of this MB at the left/above).
    fn read_mv(
        &self,
        ctx: &DecodeCtx,
        dec: &mut BoolDecoder,
        probs: &mut FrameProbs,
        mb_x: usize,
        mb_y: usize,
        _idx: usize,
        sub: Option<usize>,
    ) -> (i32, i32) {
        let nearest = self.nearest_mv(ctx, mb_x, mb_y, sub);
        let mut out = [0i32; 2];
        for comp in 0..2 {
            let mode = read_token(dec, &MV_MODE_TREE, &mut probs.mv_prob[comp][..]);
            out[comp] = match mode {
                0 => 0,
                1 => nearest[comp],
                2 => {
                    // NEAR: nearest component +/- 1.
                    let s = read_token(dec, &MV_SHORT_TREE, &mut probs.mv_short_prob[0][..]);
                    nearest[comp] + if s & 1 == 1 { 1 } else { -1 }
                }
                3 => {
                    // FAR: nearest component +/- 2.
                    let s = read_token(dec, &MV_SHORT_TREE, &mut probs.mv_short_prob[1][..]);
                    nearest[comp] + if s & 1 == 1 { 2 } else { -2 }
                }
                _ => {
                    // NEW component value.
                    let ctx2 = comp.min(2);
                    let tok = read_token(dec, &MVMAG_TREE, &mut probs.mvmag_prob[ctx2][..]);
                    let mag = read_mvmag_extra(dec, tok);
                    let sign = dec.read_bool(probs.mvsign_prob[comp]);
                    probs.mvsign_prob[comp] =
                        crate::booldec::update_prob(probs.mvsign_prob[comp], sign);
                    if sign == 1 {
                        -mag
                    } else {
                        mag
                    }
                }
            };
        }
        (out[0], out[1])
    }

    /// Median MV prediction from left / above / above-right neighbours.
    fn nearest_mv(
        &self,
        ctx: &DecodeCtx,
        mb_x: usize,
        mb_y: usize,
        sub: Option<usize>,
    ) -> [i32; 2] {
        // For a full MB: neighbours are the MBs at left, above and
        // above-right (mv field; for split MBs their first subblock).
        // For a subblock: subneighbours within the MB where available.
        let (mut l, mut a, mut ar): (Option<(i32, i32)>, Option<(i32, i32)>, Option<(i32, i32)>) =
            (None, None, None);
        match sub {
            None => {
                if mb_x > 0 {
                    l = Some(ctx.infos[mb_y * ctx.mb_cols + mb_x - 1].mv);
                }
                if mb_y > 0 {
                    a = Some(ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x].mv);
                }
                if mb_x + 1 < ctx.mb_cols && mb_y > 0 {
                    ar = Some(ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x + 1].mv);
                }
            }
            Some(s) => {
                let sx = s % 2;
                let sy = s / 2;
                let cur = &ctx.infos[mb_y * ctx.mb_cols + mb_x];
                if sx > 0 {
                    l = Some(cur.sub_mv[s - 1]);
                } else if mb_x > 0 {
                    let lm = &ctx.infos[mb_y * ctx.mb_cols + mb_x - 1];
                    l = Some(lm.sub_mv[sy * 2 + 1]);
                }
                if sy > 0 {
                    a = Some(cur.sub_mv[s - 2]);
                } else if mb_y > 0 {
                    let am = &ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x];
                    a = Some(am.sub_mv[2 + sx]);
                }
                if mb_y > 0 && mb_x + 1 < ctx.mb_cols {
                    let rm = &ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x + 1];
                    ar = Some(rm.sub_mv[2]);
                }
            }
        }
        let med = |get: &dyn Fn((i32, i32)) -> i32| -> i32 {
            let vals: Vec<i32> = [l, a, ar].iter().filter_map(|o| o.map(get)).collect();
            match vals.len() {
                0 => 0,
                1 => vals[0],
                2 => (vals[0] + vals[1]) / 2,
                _ => {
                    let mut v = vals;
                    v.sort_unstable();
                    v[1]
                }
            }
        };
        [med(&|m| m.0), med(&|m| m.1)]
    }

    fn decode_b_modes(
        &self,
        ctx: &DecodeCtx,
        dec: &mut BoolDecoder,
        probs: &mut FrameProbs,
        _mb_x: usize,
        _mb_y: usize,
        _idx: usize,
    ) -> [u32; 16] {
        let mut modes = [0u32; 16];
        for sy in 0..4 {
            for sx in 0..4 {
                let above = if sy > 0 {
                    modes[(sy - 1) * 4 + sx]
                } else if _mb_y > 0 {
                    let am = &ctx.infos[(_mb_y - 1) * ctx.mb_cols + _mb_x];
                    if am.y_mode == B_PRED {
                        am.b_modes[3 * 4 + sx]
                    } else {
                        0
                    }
                } else {
                    0
                };
                let left = if sx > 0 {
                    modes[sy * 4 + sx - 1]
                } else if _mb_x > 0 {
                    let lm = &ctx.infos[_mb_y * ctx.mb_cols + _mb_x - 1];
                    if lm.y_mode == B_PRED {
                        lm.b_modes[sy * 4 + 3]
                    } else {
                        0
                    }
                } else {
                    0
                };
                let actx = (above > 0) as usize;
                let lctx = (left > 0) as usize;
                modes[sy * 4 + sx] = read_token(
                    dec,
                    &B_MODE_TREE,
                    &mut probs.y_mode_prob[actx * 2 + lctx][..],
                );
            }
        }
        modes
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_intra(
        &self,
        ctx: &mut DecodeCtx,
        dec: &mut BoolDecoder,
        probs: &mut FrameProbs,
        coef: &mut [[[[u8; 11]; 3]; 8]; 4],
        mb_x: usize,
        mb_y: usize,
        idx: usize,
        info: &MbInfo,
    ) -> Result<()> {
        let bx = mb_x * 16;
        let by = mb_y * 16;
        let q = ctx.header.qindex;
        let _ = probs;
        if info.y_mode == B_PRED {
            for sy in 0..4 {
                for sx in 0..4 {
                    let (above, left, corner, aa, la) = block_neighbours(
                        &ctx.frame.planes[0],
                        ctx.frame.stride[0],
                        ctx.frame.pw[0],
                        ctx.frame.ph[0],
                        bx + sx * 4,
                        by + sy * 4,
                    );
                    let pred = b_mode_predictor(
                        info.b_modes[sy * 4 + sx],
                        &above,
                        &left,
                        corner,
                        aa,
                        la,
                    );
                    let (nz_above, nz_left) = self.block_nz_y(ctx, mb_x, mb_y, idx, sx, sy);
                    let coeff = decode_block(
                        dec,
                        coef,
                        BT_YAC,
                        nz_above,
                        nz_left,
                        false,
                        |pos| {
                            if pos == 0 {
                                dc_q(q[0] as usize)
                            } else {
                                AC_Q_LOOKUP[q[1] as usize]
                            }
                        },
                    );
                    ctx.nz_y[idx][sy * 4 + sx] = coeff_nz(&coeff);
                    let res = crate::transform::idct4x4(&coeff);
                    for y in 0..4 {
                        for x in 0..4 {
                            let v = pred[y][x] + res[y][x];
                            ctx.frame.planes[0][(by + sy * 4 + y) * ctx.frame.stride[0]
                                + bx + sx * 4 + x] = v.clamp(0, 255);
                        }
                    }
                }
            }
        } else {
            // 16x16 mode: Y2 DC WHT block, then 16 AC blocks.
            let (nz_above, nz_left) = (
                mb_y > 0 && ctx.nz_y2[(mb_y - 1) * ctx.mb_cols + mb_x],
                mb_x > 0 && ctx.nz_y2[mb_y * ctx.mb_cols + mb_x - 1],
            );
            let dc_coeff = decode_block(dec, coef, BT_Y2DC, nz_above, nz_left, false, |_| {
                y2_dc_q(q[2] as usize)
            });
            ctx.nz_y2[idx] = coeff_nz(&dc_coeff);
            let dc_vals = crate::transform::iwht4x4(&dc_coeff);
            let (above, left, corner, aa, la) = neighbours_16(
                &ctx.frame.planes[0],
                ctx.frame.stride[0],
                ctx.frame.pw[0],
                ctx.frame.ph[0],
                bx,
                by,
                16,
            );
            let pred = predict_16x16(info.y_mode, 16, &above, &left, corner, aa, la);
            for sy in 0..4 {
                for sx in 0..4 {
                    let (nz_above, nz_left) = self.block_nz_y(ctx, mb_x, mb_y, idx, sx, sy);
                    let mut coeff = decode_block(
                        dec,
                        coef,
                        BT_YAC,
                        nz_above,
                        nz_left,
                        true,
                        |_| AC_Q_LOOKUP[q[1] as usize],
                    );
                    // DC coefficient from the WHT block. The Y2-AC quantiser
                    // applies to the WHT block's AC coefficients; the
                    // DC term here is already dequantised by the WHT path.
                    let _ = y2_ac_q(q[3] as usize);
                    coeff[0][0] = dc_vals[sy][sx];
                    ctx.nz_y[idx][sy * 4 + sx] = coeff_nz(&coeff);
                    let res = crate::transform::idct4x4(&coeff);
                    for y in 0..4 {
                        for x in 0..4 {
                            let v = pred[(sy * 4 + y) * 16 + sx * 4 + x] + res[y][x];
                            ctx.frame.planes[0][(by + sy * 4 + y) * ctx.frame.stride[0]
                                + bx + sx * 4 + x] = v.clamp(0, 255);
                        }
                    }
                }
            }
        }
        // Chroma.
        for plane in 0..2 {
            let pi = plane + 1;
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;
            let (above, left, corner, aa, la) = neighbours_16(
                &ctx.frame.planes[pi],
                ctx.frame.stride[pi],
                ctx.frame.pw[pi],
                ctx.frame.ph[pi],
                cx0,
                cy0,
                8,
            );
            let pred = predict_16x16(info.uv_mode, 8, &above, &left, corner, aa, la);
            let qdc = if plane == 0 {
                uv_dc_q(q[4] as usize)
            } else {
                uv_dc_q(q[6] as usize)
            };
            let qac = if plane == 0 {
                uv_ac_q(q[5] as usize)
            } else {
                uv_ac_q(q[7] as usize)
            };
            for sy in 0..2 {
                for sx in 0..2 {
                    let (nz_above, nz_left) = if plane == 0 {
                        block_nz(ctx, mb_x, mb_y, idx, sx, sy, &ctx.nz_u.clone())
                    } else {
                        block_nz(ctx, mb_x, mb_y, idx, sx, sy, &ctx.nz_v.clone())
                    };
                    let coeff = decode_block(dec, coef, BT_UVAC, nz_above, nz_left, false, |pos| {
                        if pos == 0 {
                            qdc
                        } else {
                            qac
                        }
                    });
                    let nz = coeff_nz(&coeff);
                    if plane == 0 {
                        ctx.nz_u[idx][sy * 2 + sx] = nz;
                    } else {
                        ctx.nz_v[idx][sy * 2 + sx] = nz;
                    }
                    let res = crate::transform::idct4x4(&coeff);
                    for y in 0..4 {
                        for x in 0..4 {
                            let v = pred[(sy * 4 + y) * 8 + sx * 4 + x] + res[y][x];
                            ctx.frame.planes[pi][(cy0 + sy * 4 + y) * ctx.frame.stride[pi]
                                + cx0 + sx * 4 + x] = v.clamp(0, 255);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_inter(
        &self,
        ctx: &mut DecodeCtx,
        dec: &mut BoolDecoder,
        _probs: &mut FrameProbs,
        coef: &mut [[[[u8; 11]; 3]; 8]; 4],
        mb_x: usize,
        mb_y: usize,
        idx: usize,
        info: &MbInfo,
        skipped: bool,
    ) -> Result<()> {
        let bx = mb_x * 16;
        let by = mb_y * 16;
        let ref_frame = self
            .ref_frame(info.ref_kind)
            .ok_or(Error::Invalid("inter reference frame missing"))?
            .clone();
        let q = ctx.header.qindex;

        // Luma prediction.
        let mut pred = vec![0i32; 16 * 16];
        if info.split {
            for s in 0..4 {
                let (mvx, mvy) = info.sub_mv[s];
                let (sx, sy) = (s % 2, s / 2);
                let mut blk = vec![0i32; 8 * 8];
                interpolate_luma(
                    &ref_frame.planes[0],
                    ref_frame.stride[0],
                    ref_frame.pw[0],
                    ref_frame.ph[0],
                    (bx + sx * 8) as i32,
                    (by + sy * 8) as i32,
                    mvx,
                    mvy,
                    8,
                    8,
                    &mut blk,
                );
                for y in 0..8 {
                    for x in 0..8 {
                        pred[(sy * 8 + y) * 16 + sx * 8 + x] = blk[y * 8 + x];
                    }
                }
            }
        } else {
            interpolate_luma(
                &ref_frame.planes[0],
                ref_frame.stride[0],
                ref_frame.pw[0],
                ref_frame.ph[0],
                bx as i32,
                by as i32,
                info.mv.0,
                info.mv.1,
                16,
                16,
                &mut pred,
            );
        }
        // Luma residuals (unless skipped).
        for sy in 0..4 {
            for sx in 0..4 {
                if !skipped {
                    let (nz_above, nz_left) = self.block_nz_y(ctx, mb_x, mb_y, idx, sx, sy);
                    let coeff = decode_block(dec, coef, BT_YAC, nz_above, nz_left, false, |pos| {
                        if pos == 0 {
                            dc_q(q[0] as usize)
                        } else {
                            AC_Q_LOOKUP[q[1] as usize]
                        }
                    });
                    ctx.nz_y[idx][sy * 4 + sx] = coeff_nz(&coeff);
                    let res = crate::transform::idct4x4(&coeff);
                    for y in 0..4 {
                        for x in 0..4 {
                            let v = pred[(sy * 4 + y) * 16 + sx * 4 + x] + res[y][x];
                            ctx.frame.planes[0][(by + sy * 4 + y) * ctx.frame.stride[0]
                                + bx + sx * 4 + x] = v.clamp(0, 255);
                        }
                    }
                } else {
                    for y in 0..4 {
                        for x in 0..4 {
                            ctx.frame.planes[0][(by + sy * 4 + y) * ctx.frame.stride[0]
                                + bx + sx * 4 + x] =
                                pred[(sy * 4 + y) * 16 + sx * 4 + x];
                        }
                    }
                }
            }
        }
        // Chroma prediction + residuals.
        for plane in 0..2 {
            let pi = plane + 1;
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;
            let mut cpred = vec![0i32; 8 * 8];
            let (cmvx, cmvy) = if info.split {
                info.sub_mv[0]
            } else {
                info.mv
            };
            interpolate_chroma(
                &ref_frame.planes[pi],
                ref_frame.stride[pi],
                ref_frame.pw[pi],
                ref_frame.ph[pi],
                cx0 as i32,
                cy0 as i32,
                cmvx,
                cmvy,
                8,
                8,
                &mut cpred,
            );
            let qdc = if plane == 0 {
                uv_dc_q(q[4] as usize)
            } else {
                uv_dc_q(q[6] as usize)
            };
            let qac = if plane == 0 {
                uv_ac_q(q[5] as usize)
            } else {
                uv_ac_q(q[7] as usize)
            };
            for sy in 0..2 {
                for sx in 0..2 {
                    if !skipped {
                        let (nz_above, nz_left) = if plane == 0 {
                            block_nz(ctx, mb_x, mb_y, idx, sx, sy, &ctx.nz_u.clone())
                        } else {
                            block_nz(ctx, mb_x, mb_y, idx, sx, sy, &ctx.nz_v.clone())
                        };
                        let coeff =
                            decode_block(dec, coef, BT_UVAC, nz_above, nz_left, false, |pos| {
                                if pos == 0 {
                                    qdc
                                } else {
                                    qac
                                }
                            });
                        let nz = coeff_nz(&coeff);
                        if plane == 0 {
                            ctx.nz_u[idx][sy * 2 + sx] = nz;
                        } else {
                            ctx.nz_v[idx][sy * 2 + sx] = nz;
                        }
                        let res = crate::transform::idct4x4(&coeff);
                        for y in 0..4 {
                            for x in 0..4 {
                                let v = cpred[(sy * 4 + y) * 8 + sx * 4 + x] + res[y][x];
                                ctx.frame.planes[pi][(cy0 + sy * 4 + y) * ctx.frame.stride[pi]
                                    + cx0 + sx * 4 + x] = v.clamp(0, 255);
                            }
                        }
                    } else {
                        for y in 0..4 {
                            for x in 0..4 {
                                ctx.frame.planes[pi][(cy0 + sy * 4 + y) * ctx.frame.stride[pi]
                                    + cx0 + sx * 4 + x] = cpred[(sy * 4 + y) * 8 + sx * 4 + x];
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn block_nz_y(
        &self,
        ctx: &DecodeCtx,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
        sx: usize,
        sy: usize,
    ) -> (bool, bool) {
        let above = if sy > 0 {
            ctx.nz_y[idx][(sy - 1) * 4 + sx]
        } else if mb_y > 0 {
            ctx.nz_y[(mb_y - 1) * ctx.mb_cols + mb_x][3 * 4 + sx]
        } else {
            false
        };
        let left = if sx > 0 {
            ctx.nz_y[idx][sy * 4 + sx - 1]
        } else if mb_x > 0 {
            ctx.nz_y[mb_y * ctx.mb_cols + mb_x - 1][sy * 4 + 3]
        } else {
            false
        };
        (above, left)
    }
}

struct DecodeCtx<'a> {
    header: &'a FrameHeader,
    frame: &'a mut StoredFrame,
    infos: &'a mut [MbInfo],
    nz_y: &'a mut Vec<[bool; 16]>,
    nz_y2: &'a mut Vec<bool>,
    nz_u: &'a mut Vec<[bool; 4]>,
    nz_v: &'a mut Vec<[bool; 4]>,
    mb_cols: usize,
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

/// B-mode (4x4 intra subblock) token tree. Leaves are the B-mode tokens
/// used by `predict::b_mode_predictor` (0..9).
pub const B_MODE_TREE: [i32; 19] = [
    0, -1, 2, -2, 4, -3, 6, -4, 8, -5, 10, -6, 12, -7, 14, -8, 16, -9, -10,
];

fn block_nz(
    ctx: &DecodeCtx,
    mb_x: usize,
    mb_y: usize,
    idx: usize,
    sx: usize,
    sy: usize,
    nz: &[[bool; 4]],
) -> (bool, bool) {
    let above = if sy > 0 {
        nz[idx][(sy - 1) * 2 + sx]
    } else if mb_y > 0 {
        nz[(mb_y - 1) * ctx.mb_cols + mb_x][1 * 2 + sx]
    } else {
        false
    };
    let left = if sx > 0 {
        nz[idx][sy * 2 + sx - 1]
    } else if mb_x > 0 {
        nz[mb_y * ctx.mb_cols + mb_x - 1][sy * 2 + 1]
    } else {
        false
    };
    (above, left)
}

fn coeff_nz(coeff: &[[i32; 4]; 4]) -> bool {
    coeff.iter().any(|row| row.iter().any(|&v| v != 0))
}

/// Decode one 4x4 block's tokens and dequantise. `quant_for(pos)`
/// returns the quantiser step for zig-zag position `pos`.
/// `skip_dc` starts decoding at position 1 (16x16 luma AC blocks).
fn decode_block<F: Fn(usize) -> i32>(
    dec: &mut BoolDecoder,
    coef_probs: &mut [[[[u8; 11]; 3]; 8]; 4],
    block_type: usize,
    nz_above: bool,
    nz_left: bool,
    skip_dc: bool,
    quant_for: F,
) -> [[i32; 4]; 4] {
    let mut coeff = [[0i32; 4]; 4];
    let ctxn = ((nz_above as usize) + (nz_left as usize)).min(2);
    let mut pos = if skip_dc { 1 } else { 0 };
    while pos < 16 {
        let band = COEF_BANDS[pos];
        let token = read_token(
            dec,
            &COEF_TOKEN_TREE,
            &mut coef_probs[block_type][band][ctxn][..],
        );
        if token == 0 {
            break;
        }
        let sign = dec.read_literal(1);
        let mag = match token {
            1 => 1 + dec.read_literal(1) as i32,
            2 => 3 + dec.read_literal(3) as i32,
            3 => 11 + dec.read_literal(6) as i32,
            4 => 75 + dec.read_literal(8) as i32,
            _ => 331 + dec.read_literal(8) as i32,
        };
        // Coefficient sign bit: set means a positive coefficient.
        let value = if sign == 1 { mag } else { -mag };
        let zi = ZIGZAG[pos];
        coeff[zi / 4][zi % 4] = value * quant_for(pos);
        pos += 1;
    }
    coeff
}

/// Magnitude category extra bits for MV magnitude tokens.
fn read_mvmag_extra(dec: &mut BoolDecoder, token: u32) -> i32 {
    match token {
        0 => 0,
        1 => 1,
        2 => 2 + dec.read_literal(1) as i32,
        3 => 4 + dec.read_literal(2) as i32,
        4 => 8 + dec.read_literal(3) as i32,
        5 => 16 + dec.read_literal(4) as i32,
        6 => 32 + dec.read_literal(5) as i32,
        7 => 64 + dec.read_literal(6) as i32,
        8 => 128 + dec.read_literal(7) as i32,
        9 => 256 + dec.read_literal(8) as i32,
        _ => 512 + dec.read_literal(9) as i32,
    }
}

/// Above row (8 px), left column (8 px) and corner for a 4x4 block.
fn block_neighbours(
    plane: &[i32],
    stride: usize,
    pw: usize,
    ph: usize,
    bx: usize,
    by: usize,
) -> ([i32; 8], [i32; 8], i32, bool, bool) {
    let aa = by > 0;
    let la = bx > 0;
    let mut above = [127i32; 8];
    let mut left = [127i32; 8];
    let get = |x: usize, y: usize| plane[y.min(ph - 1) * stride + x.min(pw - 1)];
    if aa {
        for i in 0..8 {
            above[i] = get(bx + i, by - 1);
        }
    }
    if la {
        for i in 0..8 {
            left[i] = get(bx - 1, by + i);
        }
    }
    let corner = if aa && la {
        plane[(by - 1) * stride + bx - 1]
    } else {
        127
    };
    (above, left, corner, aa, la)
}

/// Above row, left column and corner for an n×n block.
fn neighbours_16(
    plane: &[i32],
    stride: usize,
    pw: usize,
    ph: usize,
    bx: usize,
    by: usize,
    n: usize,
) -> (Vec<i32>, Vec<i32>, i32, bool, bool) {
    let aa = by > 0;
    let la = bx > 0;
    let mut above = vec![127i32; n];
    let mut left = vec![127i32; n];
    let get = |x: usize, y: usize| plane[y.min(ph - 1) * stride + x.min(pw - 1)];
    if aa {
        for i in 0..n {
            above[i] = get(bx + i, by - 1);
        }
    }
    if la {
        for i in 0..n {
            left[i] = get(bx - 1, by + i);
        }
    }
    let corner = if aa && la {
        plane[(by - 1) * stride + bx - 1]
    } else {
        127
    };
    (above, left, corner, aa, la)
}

fn pack(stored: &StoredFrame) -> Decoded {
    let mut planes: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let dims = [
        (stored.width, stored.height),
        ((stored.width + 1) / 2, (stored.height + 1) / 2),
        ((stored.width + 1) / 2, (stored.height + 1) / 2),
    ];
    for p in 0..3 {
        let (pw, ph) = dims[p];
        let mut v = vec![0u16; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                v[y * pw + x] =
                    stored.planes[p][y * stored.stride[p] + x].clamp(0, 255) as u16;
            }
        }
        planes[p] = v;
    }
    Decoded {
        planes,
        width: stored.width as u32,
        height: stored.height as u32,
        bit_depth: 8,
        subsampling_x: true,
        subsampling_y: true,
    }
}
