//! Frame-level orchestration (RFC 6386 sections 14, 15, 19):
//! partition splitting, macroblock header decoding (section 19.3 /
//! modemv semantics), coefficient token decoding (section 13.3),
//! reconstruction (section 14), loop filtering (section 15) and
//! reference-frame management (sections 9.7-9.9).

use std::sync::Arc;

use crate::booldec::{treed_read, treed_read_from, BoolDecoder};
use crate::error::{Error, Result};
use crate::header::{
    parse_compressed_header, parse_uncompressed, restore_entropy_if_needed, DequantFactors,
    FrameHeader, FrameType, HeaderState, REF_ALTREF, REF_GOLDEN, REF_LAST,
};
use crate::loopfilter;
use crate::predict::*;
use crate::tables::*;
use crate::probs::{BT_UV, BT_Y2, BT_Y_AC, BT_Y_NOY2};
use crate::spec_tables::KF_BMODE_PROB;
use crate::transform::{idct4x4, iwht4x4};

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
                vec![128; pw[0] * ph[0]],
                vec![128; pw[1] * ph[1]],
                vec![128; pw[2] * ph[2]],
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

/// Macroblock coding mode category (for neighbours and loop filter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModeKind {
    Intra(u32), // 0 DC, 1 V, 2 H, 3 TM, 4 B_PRED
    InterZero,
    InterNearest,
    InterNear,
    InterNew,
    InterSplit,
}

#[derive(Clone, Debug)]
struct MbInfo {
    mode: ModeKind,
    uv_mode: u32,
    b_modes: [u32; 16],
    /// Reference frame: 0=current(intra), 1=last, 2=golden, 3=altref.
    ref_frame: usize,
    /// Base MV in 1/8-pel units (doubled quarter-pel values);
    /// for SPLITMV this is split_mvs[15] (modemv semantics).
    mv: (i32, i32),
    split_mvs: [(i32, i32); 16],
    seg_id: usize,
    /// Any coefficient token (incl. DCT_0) was read in this MB
    /// (loop-filter subblock-edge condition, section 15.1).
    has_coeffs: bool,
}

impl Default for MbInfo {
    fn default() -> Self {
        MbInfo {
            mode: ModeKind::Intra(DC_PRED),
            uv_mode: 0,
            b_modes: [0; 16],
            ref_frame: 0,
            mv: (0, 0),
            split_mvs: [(0, 0); 16],
            seg_id: 0,
            has_coeffs: false,
        }
    }
}

impl MbInfo {
    fn is_b_pred(&self) -> bool {
        self.mode == ModeKind::Intra(B_PRED)
    }
    fn is_split(&self) -> bool {
        self.mode == ModeKind::InterSplit
    }
}

pub struct DecoderState {
    hs: HeaderState,
    width: usize,
    height: usize,
    refs: [Option<Arc<StoredFrame>>; 4],
    /// Persistent per-MB segment ids across frames (section 10).
    seg_map: Vec<u8>,
}

impl DecoderState {
    pub fn new() -> Self {
        DecoderState {
            hs: HeaderState::new(),
            width: 0,
            height: 0,
            refs: [None, None, None, None],
            seg_map: Vec::new(),
        }
    }

    fn ref_frame(&self, kind: usize) -> Option<&Arc<StoredFrame>> {
        match kind {
            REF_LAST => self.refs[REF_LAST].as_ref(),
            REF_GOLDEN => self.refs[REF_GOLDEN].as_ref(),
            REF_ALTREF => self.refs[REF_ALTREF].as_ref(),
            _ => None,
        }
    }

    /// Decode one packet (one IVF frame / MP4 sample). Returns the
    /// frames to display (empty for hidden frames).
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<Decoded>> {
        let (ftype, version, show, wtag, htag, part1_off, part0_size) =
            parse_uncompressed(data)?;
        let key = ftype == FrameType::Key;
        if data.len() < part1_off + part0_size {
            return Err(Error::UnexpectedEof);
        }
        let (width, height) = if key {
            self.width = wtag;
            self.height = htag;
            // The old references may have another size, and nothing may use
            // them if this frame turns out to be damaged.
            self.refs = Default::default();
            (wtag, htag)
        } else {
            if self.width == 0 {
                return Err(Error::Invalid("inter frame before keyframe"));
            }
            if self.refs[REF_LAST..=REF_ALTREF].iter().any(Option::is_none) {
                return Err(Error::Invalid("missing reference frame"));
            }
            (self.width, self.height)
        };
        let mut frame = StoredFrame::blank(width, height);
        let mb_cols = frame.mb_cols;
        let mb_rows = frame.mb_rows;
        if self.seg_map.len() != mb_cols * mb_rows {
            self.seg_map = vec![0u8; mb_cols * mb_rows];
        }
        let mut dec0 = BoolDecoder::new(&data[part1_off..part1_off + part0_size]);
        let rest = &data[part1_off + part0_size..];
        let header = parse_compressed_header(
            &mut dec0,
            ftype,
            version,
            show,
            width,
            height,
            part0_size,
            part1_off,
            rest,
            &mut self.hs,
        )?;

        // Token partition bool decoders. Partition data follows the
        // 24-bit size fields stored after the first partition.
        let num_parts = header.partition_sizes.len();
        let tok_data_start = part1_off + part0_size + 3 * (num_parts - 1);
        if data.len() < tok_data_start {
            return Err(Error::UnexpectedEof);
        }
        let mut tok_decs: Vec<BoolDecoder> = Vec::with_capacity(num_parts);
        {
            let mut off = tok_data_start;
            for &sz in &header.partition_sizes {
                if off + sz > data.len() {
                    return Err(Error::UnexpectedEof);
                }
                tok_decs.push(BoolDecoder::new(&data[off..off + sz]));
                off += sz;
            }
        }

        let mut infos = vec![MbInfo::default(); mb_cols * mb_rows];
        // Per-block nonzero-coefficient presence for token contexts.
        let mut nz_y = vec![[false; 16]; mb_cols * mb_rows];
        let mut nz_y2 = vec![false; mb_cols * mb_rows];
        let mut has_y2 = vec![false; mb_cols * mb_rows];
        let mut nz_u = vec![[false; 4]; mb_cols * mb_rows];
        let mut nz_v = vec![[false; 4]; mb_cols * mb_rows];

        for mb_y in 0..mb_rows {
            for mb_x in 0..mb_cols {
                let idx = mb_y * mb_cols + mb_x;
                let part = mb_y % num_parts;
                self.decode_mb(
                    &mut DecodeCtx {
                        header: &header,
                        frame: &mut frame,
                        infos: &mut infos,
                        nz_y: &mut nz_y,
                        nz_y2: &mut nz_y2,
                        has_y2: &mut has_y2,
                        nz_u: &mut nz_u,
                        nz_v: &mut nz_v,
                        mb_cols,
                        mb_rows,
                    },
                    &mut dec0,
                    &mut tok_decs[part],
                    mb_x,
                    mb_y,
                    idx,
                )?;
            }
        }

        // Loop filter (after full reconstruction, section 15.1).
        self.apply_loop_filter(&mut frame, &header, &infos);

        restore_entropy_if_needed(&mut self.hs);

        let frame = Arc::new(frame);

        // Reference-frame updates (dixie.c order: copies, then refreshes).
        let reference = self.hs.reference.clone();
        if reference.copy_arf == 1 {
            self.refs[REF_ALTREF] = self.refs[REF_LAST].clone();
        } else if reference.copy_arf == 2 {
            self.refs[REF_ALTREF] = self.refs[REF_GOLDEN].clone();
        }
        if reference.copy_gf == 1 {
            self.refs[REF_GOLDEN] = self.refs[REF_LAST].clone();
        } else if reference.copy_gf == 2 {
            self.refs[REF_GOLDEN] = self.refs[REF_ALTREF].clone();
        }
        if reference.refresh_gf {
            self.refs[REF_GOLDEN] = Some(frame.clone());
        }
        if reference.refresh_arf {
            self.refs[REF_ALTREF] = Some(frame.clone());
        }
        if reference.refresh_last {
            self.refs[REF_LAST] = Some(frame.clone());
        }

        if show {
            Ok(vec![pack(&frame)])
        } else {
            Ok(Vec::new())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_mb(
        &mut self,
        ctx: &mut DecodeCtx,
        mode_dec: &mut BoolDecoder,
        tok_dec: &mut BoolDecoder,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
    ) -> Result<()> {
        let hs = &self.hs;
        let key = ctx.header.frame_type == FrameType::Key;
        let mut info = MbInfo::default();

        // Segment id (section 10 / modemv semantics).
        if hs.segment.enabled && hs.segment.update_map {
            let sid = treed_read(mode_dec, &SEGMENT_TREE, &hs.segment.tree_probs) as usize;
            info.seg_id = sid;
            self.seg_map[idx] = sid as u8;
        } else if hs.segment.enabled {
            info.seg_id = if key {
                self.seg_map[idx] = 0;
                0
            } else {
                self.seg_map[idx] as usize
            };
        }

        // Coefficient skip flag (section 11.1).
        let skip = if hs.entropy.coeff_skip_enabled {
            mode_dec.read_bool(hs.entropy.coeff_skip_prob) == 1
        } else {
            false
        };

        // Prediction mode (section 19.3 / modemv).
        if key {
            info.ref_frame = 0;
            self.decode_kf_mode(ctx, mode_dec, &mut info, mb_x, mb_y, idx);
        } else if mode_dec.read_bool(hs.entropy.prob_inter) == 1 {
            self.decode_inter_mode(ctx, mode_dec, &mut info, mb_x, mb_y, idx)?;
        } else {
            info.ref_frame = 0;
            self.decode_intra_mode(ctx, mode_dec, &mut info);
        }
        // Residual tokens + reconstruction.
        let factors = hs.quant.factors(&hs.segment, info.seg_id);
        info.has_coeffs = self.reconstruct(
            ctx, tok_dec, mb_x, mb_y, idx, &info, skip, factors,
        )?;
        ctx.infos[idx] = info;
        Ok(())
    }

    fn decode_kf_mode(
        &self,
        ctx: &DecodeCtx,
        dec: &mut BoolDecoder,
        info: &mut MbInfo,
        mb_x: usize,
        mb_y: usize,
        _idx: usize,
    ) {
        let y_mode = treed_read(dec, &KF_YMODE_TREE, &KF_YMODE_PROB);
        info.mode = ModeKind::Intra(y_mode);
        if y_mode == B_PRED {
            for i in 0..16usize {
                // Above/left subblock modes (section 11.3): within-MB
                // neighbours from info.b_modes (already decoded);
                // cross-MB neighbours derived from the neighbouring
                // MB's mode (its B modes if B_PRED, else derived).
                let a = if i < 4 {
                    if mb_y == 0 {
                        B_DC as usize
                    } else {
                        let above = &ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x];
                        if above.is_b_pred() {
                            above.b_modes[i + 12] as usize
                        } else {
                            derived_b_mode(above) as usize
                        }
                    }
                } else {
                    info.b_modes[i - 4] as usize
                };
                let l = if i & 3 == 0 {
                    if mb_x == 0 {
                        B_DC as usize
                    } else {
                        let left = &ctx.infos[mb_y * ctx.mb_cols + mb_x - 1];
                        if left.is_b_pred() {
                            left.b_modes[i + 3] as usize
                        } else {
                            derived_b_mode(left) as usize
                        }
                    }
                } else {
                    info.b_modes[i - 1] as usize
                };
                info.b_modes[i] = treed_read(dec, &BMODE_TREE, &KF_BMODE_PROB[a][l]);
            }
        }
        info.uv_mode = treed_read(dec, &UV_MODE_TREE, &KF_UV_PROB);
        info.mv = (0, 0);
    }

    fn decode_intra_mode(&self, _ctx: &DecodeCtx, dec: &mut BoolDecoder, info: &mut MbInfo) {
        let hs = &self.hs;
        let y_mode = treed_read(dec, &YMODE_TREE, &hs.entropy.y_mode_probs);
        info.mode = ModeKind::Intra(y_mode);
        if y_mode == B_PRED {
            for i in 0..16 {
                info.b_modes[i] = treed_read(dec, &BMODE_TREE, &DEFAULT_BMODE_PROB);
            }
        }
        info.uv_mode = treed_read(dec, &UV_MODE_TREE, &hs.entropy.uv_mode_probs);
        info.mv = (0, 0);
        info.ref_frame = 0;
    }

    fn decode_inter_mode(
        &self,
        ctx: &DecodeCtx,
        dec: &mut BoolDecoder,
        info: &mut MbInfo,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
    ) -> Result<()> {
        let hs = &self.hs;
        // Reference selection (modemv decode_mvs).
        let ref_frame = if dec.read_bool(hs.entropy.prob_last) == 1 {
            2 + dec.read_bool(hs.entropy.prob_gf) as usize
        } else {
            REF_LAST
        };
        info.ref_frame = ref_frame;
        let (nearest, near, best, cnt) = find_near_mvs(ctx, mb_x, mb_y, ref_frame, &hs.reference.sign_bias);
        let probs = [
            MV_CONTEXTS[cnt[0] as usize][0],
            MV_CONTEXTS[cnt[1] as usize][1],
            MV_CONTEXTS[cnt[2] as usize][2],
            MV_CONTEXTS[cnt[3] as usize][3],
        ];
        let mv_mode = treed_read(dec, &MV_REF_TREE, &probs);
        let bounds = self.mv_bounds(mb_x, mb_y);
        match mv_mode {
            MV_ZERO => {
                info.mode = ModeKind::InterZero;
                info.mv = (0, 0);
            }
            MV_NEAREST => {
                info.mode = ModeKind::InterNearest;
                info.mv = clamp_mv(nearest, bounds);
            }
            MV_NEAR => {
                info.mode = ModeKind::InterNear;
                info.mv = clamp_mv(near, bounds);
            }
            MV_NEW => {
                info.mode = ModeKind::InterNew;
                let best_c = clamp_mv(best, bounds);
                let (dx, dy) = read_mv(dec, hs);
                info.mv = (best_c.0 + dx, best_c.1 + dy);
            }
            MV_SPLIT => {
                info.mode = ModeKind::InterSplit;
                let best_c = clamp_mv(best, bounds);
                decode_split_mv(ctx, dec, hs, info, mb_x, mb_y, idx, best_c);
                info.mv = info.split_mvs[15];
            }
            _ => return Err(Error::Invalid("mv mode token")),
        }
        info.uv_mode = 0; // unused for inter MBs
        Ok(())
    }

    fn mv_bounds(&self, mb_x: usize, mb_y: usize) -> ((i32, i32), (i32, i32)) {
        // (min, max) per component in 1/8-pel units (modemv bounds).
        let mb_cols = self.width.div_ceil(16);
        let mb_rows = self.height.div_ceil(16);
        let to_left = -(((mb_x + 1) as i32) << 7);
        let to_right = ((mb_cols - mb_x) as i32) << 7;
        let to_top = -(((mb_y + 1) as i32) << 7);
        let to_bottom = ((mb_rows - mb_y) as i32) << 7;
        ((to_left, to_top), (to_right, to_bottom))
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct(
        &self,
        ctx: &mut DecodeCtx,
        tok_dec: &mut BoolDecoder,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
        info: &MbInfo,
        skip: bool,
        factors: DequantFactors,
    ) -> Result<bool> {
        let has_y2 = !matches!(info.mode, ModeKind::Intra(B_PRED) | ModeKind::InterSplit);
        ctx.has_y2[idx] = has_y2;
        let probs = &self.hs.entropy.coeff_probs;

        // --- decode residual tokens -----------------------------------
        // blocks order: [Y2?] 16 Y, 4 U, 4 V (dequantised, raster).
        let mut blocks: Vec<[[i32; 4]; 4]> = Vec::with_capacity(if has_y2 { 25 } else { 24 });
        let mut has_coeffs = false;
        if !skip {
            if has_y2 {
                let c0 = first_ctx(ctx, mb_x, mb_y, idx, BT_Y2, 0);
                let (blk, any) = decode_block(
                    tok_dec, probs, BT_Y2, 0, &[factors.y2_dc, factors.y2_ac], c0,
                );
                has_coeffs |= any;
                ctx.nz_y2[idx] = block_nz(&blk);
                blocks.push(blk);
            }
            let y_bt = if has_y2 { BT_Y_AC } else { BT_Y_NOY2 };
            let y_first = if has_y2 { 1 } else { 0 };
            for b in 0..16usize {
                let c0 = first_ctx(ctx, mb_x, mb_y, idx, y_bt, b);
                let (blk, any) = decode_block(
                    tok_dec, probs, y_bt, y_first, &[factors.y1_dc, factors.y1_ac], c0,
                );
                has_coeffs |= any;
                ctx.nz_y[idx][b] = block_nz(&blk);
                blocks.push(blk);
            }
            for plane in 0..2usize {
                for b in 0..4usize {
                    let sub = if plane == 0 { b } else { b + 4 };
                    let c0 = first_ctx(ctx, mb_x, mb_y, idx, BT_UV, sub);
                    let (blk, any) = decode_block(
                        tok_dec, probs, BT_UV, 0, &[factors.uv_dc, factors.uv_ac], c0,
                    );
                    has_coeffs |= any;
                    if plane == 0 {
                        ctx.nz_u[idx][b] = block_nz(&blk);
                    } else {
                        ctx.nz_v[idx][b] = block_nz(&blk);
                    }
                    blocks.push(blk);
                }
            }
        }
        self.reconstruct_pixels(ctx, mb_x, mb_y, idx, info, &blocks, has_y2)?;
        Ok(has_coeffs)
    }

    #[allow(clippy::too_many_arguments)]
    fn reconstruct_pixels(
        &self,
        ctx: &mut DecodeCtx,
        mb_x: usize,
        mb_y: usize,
        idx: usize,
        info: &MbInfo,
        blocks: &[[[i32; 4]; 4]],
        has_y2: bool,
    ) -> Result<()> {
        let bx = mb_x * 16;
        let by = mb_y * 16;
        let zero_block = [[0i32; 4]; 4];
        let blk = |i: usize| -> &[[i32; 4]; 4] {
            blocks.get(i).unwrap_or(&zero_block)
        };
        match info.mode {
            ModeKind::Intra(B_PRED) => {
                // 16 Y subblocks (blocks 0..16), chroma after.
                for sy in 0..4 {
                    for sx in 0..4 {
                        let b = sy * 4 + sx;
                        let pred = predict_b_block(
                            info.b_modes[b],
                            &ctx.frame.planes[0],
                            ctx.frame.stride[0],
                            ctx.frame.pw[0],
                            ctx.frame.ph[0],
                            bx + sx * 4,
                            by + sy * 4,
                            mb_x,
                            mb_y,
                            ctx.mb_cols,
                        );
                        add_residual(
                            ctx.frame, 0, bx + sx * 4, by + sy * 4, &pred, blk(b),
                        );
                    }
                }
                self.reconstruct_chroma_intra(ctx, mb_x, mb_y, idx, info, blocks, 16);
            }
            ModeKind::Intra(m) => {
                let pred = predict_block(
                    m,
                    &ctx.frame.planes[0],
                    ctx.frame.stride[0],
                    ctx.frame.pw[0],
                    ctx.frame.ph[0],
                    bx,
                    by,
                    16,
                );
                // Y2 DC values into subblock DC coefficients.
                let dc_vals = iwht4x4(blk(0));
                let mut yblocks: Vec<[[i32; 4]; 4]> = (1..17).map(|i| *blk(i)).collect();
                for sy in 0..4 {
                    for sx in 0..4 {
                        yblocks[sy * 4 + sx][0][0] = dc_vals[sy][sx];
                    }
                }
                for sy in 0..4 {
                    for sx in 0..4 {
                        let b = sy * 4 + sx;
                        let mut subpred = [[0i32; 4]; 4];
                        for y in 0..4 {
                            for x in 0..4 {
                                subpred[y][x] = pred[(sy * 4 + y) * 16 + sx * 4 + x];
                            }
                        }
                        add_residual(
                            ctx.frame,
                            0,
                            bx + sx * 4,
                            by + sy * 4,
                            &subpred,
                            &yblocks[b],
                        );
                    }
                }
                self.reconstruct_chroma_intra(ctx, mb_x, mb_y, idx, info, blocks, 17);
            }
            _ => {
                // Inter prediction.
                let reff = self
                    .ref_frame(info.ref_frame)
                    .ok_or(Error::Invalid("missing reference frame"))?
                    .clone();
                let bicubic = ctx.header.version == 0;
                let full_pixel = ctx.header.version == 3;
                let y_base = if has_y2 { 1 } else { 0 };
                // Y2 WHT DCs into Y subblock DC coefficients (fixup_dc_coeffs).
                let mut ycoeffs: Vec<[[i32; 4]; 4]> =
                    (0..16).map(|b| *blk(y_base + b)).collect();
                if has_y2 {
                    let dc_vals = iwht4x4(blk(0));
                    for sy in 0..4 {
                        for sx in 0..4 {
                            ycoeffs[sy * 4 + sx][0][0] = dc_vals[sy][sx];
                        }
                    }
                }
                // Chroma MVs.
                let chroma_mvs: [(i32, i32); 4] = if info.mode == ModeKind::InterSplit {
                    [
                        chroma_split_mv(&info.split_mvs, 0, full_pixel),
                        chroma_split_mv(&info.split_mvs, 2, full_pixel),
                        chroma_split_mv(&info.split_mvs, 8, full_pixel),
                        chroma_split_mv(&info.split_mvs, 10, full_pixel),
                    ]
                } else {
                    let f = |x: i32| -> i32 {
                        let mut v = (x + 1 + ((x >> 31) * 2)) / 2;
                        if full_pixel {
                            v &= !7;
                        }
                        v
                    };
                    let uvmv = (f(info.mv.0), f(info.mv.1));
                    [uvmv; 4]
                };
                // Luma subblocks.
                for sy in 0..4 {
                    for sx in 0..4 {
                        let b = sy * 4 + sx;
                        let mv = if info.mode == ModeKind::InterSplit {
                            info.split_mvs[b]
                        } else {
                            info.mv
                        };
                        let ox = bx as i32 + (sx * 4) as i32 + (mv.0 >> 3);
                        let oy = by as i32 + (sy * 4) as i32 + (mv.1 >> 3);
                        let mut pred = vec![0i32; 16];
                        interpolate_block(
                            &reff.planes[0],
                            reff.stride[0],
                            reff.pw[0],
                            reff.ph[0],
                            ox,
                            oy,
                            mv.0,
                            mv.1,
                            4,
                            4,
                            bicubic,
                            &mut pred,
                        );
                        let mut subpred = [[0i32; 4]; 4];
                        for y in 0..4 {
                            subpred[y].copy_from_slice(&pred[y * 4..(y + 1) * 4]);
                        }
                        add_residual(ctx.frame, 0, bx + sx * 4, by + sy * 4, &subpred, &ycoeffs[b]);
                    }
                }
                // Chroma subblocks.
                for plane in 0..2u8 {
                    let pi = (plane + 1) as usize;
                    for sy in 0..2 {
                        for sx in 0..2 {
                            let cb = sy * 2 + sx;
                            let mv = chroma_mvs[cb];
                            let ox = (bx / 2) as i32 + (sx * 4) as i32 + (mv.0 >> 3);
                            let oy = (by / 2) as i32 + (sy * 4) as i32 + (mv.1 >> 3);
                            let mut pred = vec![0i32; 16];
                            interpolate_block(
                                &reff.planes[pi],
                                reff.stride[pi],
                                reff.pw[pi],
                                reff.ph[pi],
                                ox,
                                oy,
                                mv.0,
                                mv.1,
                                4,
                                4,
                                bicubic,
                                &mut pred,
                            );
                            let mut subpred = [[0i32; 4]; 4];
                            for y in 0..4 {
                                subpred[y].copy_from_slice(&pred[y * 4..(y + 1) * 4]);
                            }
                            let blk_idx = y_base + 16 + (plane as usize) * 4 + cb;
                            add_residual(
                                ctx.frame,
                                pi,
                                bx / 2 + sx * 4,
                                by / 2 + sy * 4,
                                &subpred,
                                blk(blk_idx),
                            );
                        }
                    }
                }
                let _ = has_y2;
            }
        }
        let _ = idx;
        Ok(())
    }

    fn reconstruct_chroma_intra(
        &self,
        ctx: &mut DecodeCtx,
        mb_x: usize,
        mb_y: usize,
        _idx: usize,
        info: &MbInfo,
        blocks: &[[[i32; 4]; 4]],
        base: usize,
    ) {
        for plane in 0..2u8 {
            let pi = (plane + 1) as usize;
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;
            let pred = predict_block(
                info.uv_mode,
                &ctx.frame.planes[pi],
                ctx.frame.stride[pi],
                ctx.frame.pw[pi],
                ctx.frame.ph[pi],
                cx0,
                cy0,
                8,
            );
            for sy in 0..2 {
                for sx in 0..2 {
                    let b = base + (plane as usize) * 4 + sy * 2 + sx;
                    let coeff = if b < blocks.len() {
                        &blocks[b]
                    } else {
                        &[[0i32; 4]; 4]
                    };
                    let mut subpred = [[0i32; 4]; 4];
                    for y in 0..4 {
                        for x in 0..4 {
                            subpred[y][x] = pred[(sy * 4 + y) * 8 + sx * 4 + x];
                        }
                    }
                    add_residual(
                        ctx.frame,
                        pi,
                        cx0 + sx * 4,
                        cy0 + sy * 4,
                        &subpred,
                        coeff,
                    );
                }
            }
        }
    }

    fn apply_loop_filter(
        &self,
        frame: &mut StoredFrame,
        header: &FrameHeader,
        infos: &[MbInfo],
    ) {
        let hs = &self.hs;
        if hs.loopfilter.level == 0 {
            return;
        }
        let simple = hs.loopfilter.use_simple;
        let keyframe = header.frame_type == FrameType::Key;
        for mb_y in 0..frame.mb_rows {
            for mb_x in 0..frame.mb_cols {
                let idx = mb_y * frame.mb_cols + mb_x;
                let info = &infos[idx];
                let level = mb_filter_level(hs, info);
                if level == 0 {
                    continue;
                }
                let interior = loopfilter::interior_limit(level, hs.loopfilter.sharpness);
                let hev_thr = loopfilter::hev_threshold(level, keyframe);
                let bx = mb_x * 16;
                let by = mb_y * 16;
                let subblocks = info.has_coeffs || info.is_split() || info.is_b_pred();
                // 1. Left MB edge (vertical).
                if mb_x > 0 {
                    if simple {
                        filter_simple_v_edges(frame, 0, bx, by, 16, loopfilter::mb_edge_limit(level, interior));
                    } else {
                        filter_normal_v_edges(frame, 0, bx, by, 16, loopfilter::mb_edge_limit(level, interior), interior, hev_thr, true);
                        filter_normal_v_edges(frame, 1, bx / 2, by / 2, 8, loopfilter::mb_edge_limit(level, interior), interior, hev_thr, true);
                        filter_normal_v_edges(frame, 2, bx / 2, by / 2, 8, loopfilter::mb_edge_limit(level, interior), interior, hev_thr, true);
                    }
                }
                // 2. Vertical subblock edges.
                if subblocks {
                    if simple {
                        for ex in [4usize, 8, 12] {
                            filter_simple_v_edges(frame, 0, bx + ex, by, 16, loopfilter::subblock_edge_limit(level, interior));
                        }
                    } else {
                        for ex in [4usize, 8, 12] {
                            filter_normal_v_edges(frame, 0, bx + ex, by, 16, loopfilter::subblock_edge_limit(level, interior), interior, hev_thr, false);
                        }
                        filter_normal_v_edges(frame, 1, bx / 2 + 4, by / 2, 8, loopfilter::subblock_edge_limit(level, interior), interior, hev_thr, false);
                        filter_normal_v_edges(frame, 2, bx / 2 + 4, by / 2, 8, loopfilter::subblock_edge_limit(level, interior), interior, hev_thr, false);
                    }
                }
                // 3. Top MB edge (horizontal).
                if mb_y > 0 {
                    if simple {
                        filter_simple_h_edges(frame, 0, by, bx, 16, loopfilter::mb_edge_limit(level, interior));
                    } else {
                        filter_normal_h_edges(frame, 0, by, bx, 16, loopfilter::mb_edge_limit(level, interior), interior, hev_thr, true);
                        filter_normal_h_edges(frame, 1, by / 2, bx / 2, 8, loopfilter::mb_edge_limit(level, interior), interior, hev_thr, true);
                        filter_normal_h_edges(frame, 2, by / 2, bx / 2, 8, loopfilter::mb_edge_limit(level, interior), interior, hev_thr, true);
                    }
                }
                // 4. Horizontal subblock edges.
                if subblocks {
                    if simple {
                        for ey in [4usize, 8, 12] {
                            filter_simple_h_edges(frame, 0, by + ey, bx, 16, loopfilter::subblock_edge_limit(level, interior));
                        }
                    } else {
                        for ey in [4usize, 8, 12] {
                            filter_normal_h_edges(frame, 0, by + ey, bx, 16, loopfilter::subblock_edge_limit(level, interior), interior, hev_thr, false);
                        }
                        filter_normal_h_edges(frame, 1, by / 2 + 4, bx / 2, 8, loopfilter::subblock_edge_limit(level, interior), interior, hev_thr, false);
                        filter_normal_h_edges(frame, 2, by / 2 + 4, bx / 2, 8, loopfilter::subblock_edge_limit(level, interior), interior, hev_thr, false);
                    }
                }
            }
        }
    }
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

struct DecodeCtx<'a> {
    header: &'a FrameHeader,
    frame: &'a mut StoredFrame,
    infos: &'a mut [MbInfo],
    nz_y: &'a mut Vec<[bool; 16]>,
    nz_y2: &'a mut Vec<bool>,
    has_y2: &'a mut Vec<bool>,
    nz_u: &'a mut Vec<[bool; 4]>,
    nz_v: &'a mut Vec<[bool; 4]>,
    mb_cols: usize,
    mb_rows: usize,
}

fn block_nz(coeff: &[[i32; 4]; 4]) -> bool {
    coeff.iter().any(|row| row.iter().any(|&v| v != 0))
}

fn add_residual(
    frame: &mut StoredFrame,
    plane: usize,
    x0: usize,
    y0: usize,
    pred: &[[i32; 4]; 4],
    coeff: &[[i32; 4]; 4],
) {
    let res = idct4x4(coeff);
    let stride = frame.stride[plane];
    for y in 0..4 {
        for x in 0..4 {
            let v = (pred[y][x] + res[y][x]).clamp(0, 255);
            frame.planes[plane][(y0 + y) * stride + x0 + x] = v;
        }
    }
}

/// Derived subblock mode of a neighbouring MB for B_PRED context
/// (section 11.3 item 4): 16x16 modes map to constant subblock modes.
fn derived_b_mode(info: &MbInfo) -> u32 {
    match info.mode {
        ModeKind::Intra(DC_PRED) => B_DC,
        ModeKind::Intra(V_PRED) => B_VE,
        ModeKind::Intra(H_PRED) => B_HE,
        ModeKind::Intra(TM_PRED) => B_TM,
        _ => B_DC,
    }
}


fn clamp_mv(mv: (i32, i32), bounds: ((i32, i32), (i32, i32))) -> (i32, i32) {
    let ((min_x, min_y), (max_x, max_y)) = bounds;
    (mv.0.clamp(min_x, max_x), mv.1.clamp(min_y, max_y))
}

fn read_mv_component(dec: &mut BoolDecoder, mvc: &[u8; 19]) -> i32 {
    // mvc indices: 0=is_short, 1=sign, 2..9=short tree (7 probs, indices
    // 2..9), 9..19 = long bits (BITS=9, 10 entries).
    let mut a: i32 = 0;
    if dec.read_bool(mvc[0]) == 1 {
        // long form
        for i in 0..3 {
            a += (dec.read_bool(mvc[9 + i]) as i32) << i;
        }
        for i in (4..10).rev() {
            a += (dec.read_bool(mvc[9 + i]) as i32) << i;
        }
        if (a & 0xFFF0) == 0 || dec.read_bool(mvc[9 + 3]) == 1 {
            a += 8;
        }
    } else {
        a = treed_read(dec, &SMALL_MV_TREE, &mvc[2..9]) as i32;
    }
    if a != 0 && dec.read_bool(mvc[1]) == 1 {
        a = -a;
    }
    a << 1
}

fn read_mv(dec: &mut BoolDecoder, hs: &HeaderState) -> (i32, i32) {
    let row = read_mv_component(dec, &hs.entropy.mv_probs[0]);
    let col = read_mv_component(dec, &hs.entropy.mv_probs[1]);
    (col, row)
}

/// Weighted-census nearest/near/best MVs (section 16.3 / modemv
/// `find_near_mvs`). Returns (nearest, near, best, cnt[4]).
fn find_near_mvs(
    ctx: &DecodeCtx,
    mb_x: usize,
    mb_y: usize,
    this_ref: usize,
    sign_bias: &[i32; 4],
) -> ((i32, i32), (i32, i32), (i32, i32), [i32; 4]) {
    let get = |x: i32, y: i32| -> Option<&MbInfo> {
        if x < 0 || y < 0 || x as usize >= ctx.mb_cols || y as usize >= ctx.mb_rows {
            None
        } else {
            Some(&ctx.infos[y as usize * ctx.mb_cols + x as usize])
        }
    };
    let above = get(mb_x as i32, mb_y as i32 - 1);
    let left = get(mb_x as i32 - 1, mb_y as i32);
    let aboveleft = get(mb_x as i32 - 1, mb_y as i32 - 1);

    let bias = |info: &MbInfo| -> (i32, i32) {
        let mv = info.mv;
        if sign_bias[info.ref_frame] != sign_bias[this_ref] {
            (-mv.0, -mv.1)
        } else {
            mv
        }
    };

    let mut near_mvs: [(i32, i32); 4] = [(0, 0); 4];
    let mut cnt = [0i32; 4];
    let mut mv_idx: usize = 0;
    let mut cnt_idx: usize = 0;

    // Process above (weight 2).
    if let Some(ab) = above {
        if ab.ref_frame != 0 {
            if ab.mv != (0, 0) {
                mv_idx += 1;
                near_mvs[mv_idx] = bias(ab);
                cnt_idx += 1;
            }
            cnt[cnt_idx] += 2;
        }
    }
    // Process left (weight 2).
    if let Some(le) = left {
        if le.ref_frame != 0 {
            if le.mv != (0, 0) {
                let tmv = bias(le);
                if tmv != near_mvs[mv_idx] {
                    mv_idx += 1;
                    near_mvs[mv_idx] = tmv;
                    cnt_idx += 1;
                }
                cnt[cnt_idx] += 2;
            } else {
                cnt[0] += 2;
            }
        }
    }
    // Process above-left (weight 1).
    if let Some(al) = aboveleft {
        if al.ref_frame != 0 {
            if al.mv != (0, 0) {
                let tmv = bias(al);
                if tmv != near_mvs[mv_idx] {
                    mv_idx += 1;
                    near_mvs[mv_idx] = tmv;
                    cnt_idx += 1;
                }
                cnt[cnt_idx] += 1;
            } else {
                cnt[0] += 1;
            }
        }
    }

    if cnt[3] != 0 && near_mvs[3] == near_mvs[1] {
        cnt[1] += 1;
    }
    let split_count = |o: Option<&MbInfo>| -> i32 {
        if matches!(o.map(|i| i.mode), Some(ModeKind::InterSplit)) {
            1
        } else {
            0
        }
    };
    cnt[3] = (split_count(above) + split_count(left)) * 2 + split_count(aboveleft);

    if cnt[2] > cnt[1] {
        cnt.swap(1, 2);
        near_mvs.swap(1, 2);
    }
    if cnt[1] >= cnt[0] {
        near_mvs[0] = near_mvs[1];
    }
    (near_mvs[1], near_mvs[2], near_mvs[0], cnt)
}

fn above_block_mv(ctx: &DecodeCtx, info: &MbInfo, mb_x: usize, mb_y: usize, b: usize) -> (i32, i32) {
    if b < 4 {
        if mb_y == 0 {
            return (0, 0);
        }
        let above = &ctx.infos[(mb_y - 1) * ctx.mb_cols + mb_x];
        if above.is_split() {
            return above.split_mvs[b + 12];
        }
        return above.mv;
    }
    info.split_mvs[b - 4]
}

fn left_block_mv(ctx: &DecodeCtx, info: &MbInfo, mb_x: usize, mb_y: usize, b: usize) -> (i32, i32) {
    if b & 3 == 0 {
        if mb_x == 0 {
            return (0, 0);
        }
        let left = &ctx.infos[mb_y * ctx.mb_cols + mb_x - 1];
        if left.is_split() {
            return left.split_mvs[b + 3];
        }
        return left.mv;
    }
    info.split_mvs[b - 1]
}

fn submv_context(l: (i32, i32), a: (i32, i32)) -> usize {
    let lez = l == (0, 0);
    let aez = a == (0, 0);
    let lea = l == a;
    if lea && lez {
        4
    } else if lea {
        3
    } else if aez {
        2
    } else if lez {
        1
    } else {
        0
    }
}

fn decode_split_mv(
    ctx: &DecodeCtx,
    dec: &mut BoolDecoder,
    hs: &HeaderState,
    info: &mut MbInfo,
    mb_x: usize,
    mb_y: usize,
    _idx: usize,
    best_mv: (i32, i32),
) {
    let partition_id = treed_read(dec, &SPLIT_MV_TREE, &SPLIT_MV_PROBS) as usize;
    let partition = &MV_PARTITIONS[partition_id];
    // Groups in order of first appearance in the partition layout.
    let mut seen = [false; 16];
    for &pid in partition.iter() {
        if seen[pid as usize] {
            continue;
        }
        seen[pid as usize] = true;
        // First subblock of this group.
        let k = (0..16).find(|&i| partition[i] == pid).unwrap();
        let left_mv = left_block_mv(ctx, info, mb_x, mb_y, k);
        let above_mv = above_block_mv(ctx, info, mb_x, mb_y, k);
        let sctx = submv_context(left_mv, above_mv);
        let sub = treed_read(dec, &SUBMV_REF_TREE, &SUBMV_REF_PROBS[sctx]);
        let mv = match sub {
            SUBMV_LEFT => left_mv,
            SUBMV_ABOVE => above_mv,
            SUBMV_ZERO => (0, 0),
            _ => {
                let (dx, dy) = read_mv(dec, hs);
                (best_mv.0 + dx, best_mv.1 + dy)
            }
        };
        for i in 0..16 {
            if partition[i] == pid {
                info.split_mvs[i] = mv;
            }
        }
    }
}

fn chroma_split_mv(mvs: &[(i32, i32); 16], b: usize, full_pixel: bool) -> (i32, i32) {
    let avg = |comp: usize| -> i32 {
        let idx = |i: usize| if comp == 0 { mvs[i].0 } else { mvs[i].1 };
        let temp = idx(b) + idx(b + 1) + idx(b + 4) + idx(b + 5);
        let temp = if temp < 0 { temp - 4 } else { temp + 4 };
        temp / 8
    };
    let mut mv = (avg(0), avg(1));
    if full_pixel {
        mv.0 &= !7;
        mv.1 &= !7;
    }
    mv
}

/// First-coefficient context (0..2) from same-plane neighbours
/// (section 13.3): `sub` is the subblock index within its plane group
/// (Y: 0..16, chroma: 0..4); for Y2 pass sub=0 with the scan rule.
fn first_ctx(ctx: &DecodeCtx, mb_x: usize, mb_y: usize, idx: usize, plane: usize, sub: usize) -> usize {
    let cols = ctx.mb_cols;
    let (above, left) = match plane {
        BT_Y2 => {
            let mut above = false;
            let mut y = mb_y;
            while y > 0 {
                y -= 1;
                let i2 = y * cols + mb_x;
                if ctx.has_y2[i2] {
                    above = ctx.nz_y2[i2];
                    break;
                }
            }
            let mut left = false;
            let mut x = mb_x;
            while x > 0 {
                x -= 1;
                let i2 = mb_y * cols + x;
                if ctx.has_y2[i2] {
                    left = ctx.nz_y2[i2];
                    break;
                }
            }
            (above, left)
        }
        BT_UV => {
            // sub in 0..4 over a 2x2 grid; nz arrays chosen by caller
            // through `sub` offset — handled by caller-supplied arrays
            // (see decode_block_uv wrapper usage in reconstruct via
            // plane-specific nz selection done there). Here sub>=4
            // encodes V plane with sub-4.
            let (arr, s) = if sub < 4 {
                (&ctx.nz_u[idx], sub)
            } else {
                (&ctx.nz_v[idx], sub - 4)
            };
            let _ = arr;
            let above = if s >= 2 {
                nz_uv(ctx, idx, sub - 2, true)
            } else if mb_y > 0 {
                nz_uv(ctx, idx - cols, sub + 2, true)
            } else {
                false
            };
            let left = if s % 2 == 1 {
                nz_uv(ctx, idx, sub - 1, true)
            } else if mb_x > 0 {
                nz_uv(ctx, idx - 1, sub + 1, true)
            } else {
                false
            };
            (above, left)
        }
        _ => {
            // Y plane, sub in 0..16 over 4x4 grid.
            let above = if sub >= 4 {
                ctx.nz_y[idx][sub - 4]
            } else if mb_y > 0 {
                ctx.nz_y[idx - cols][12 + sub]
            } else {
                false
            };
            let left = if sub % 4 != 0 {
                ctx.nz_y[idx][sub - 1]
            } else if mb_x > 0 {
                ctx.nz_y[idx - 1][sub + 3]
            } else {
                false
            };
            (above, left)
        }
    };
    (above as usize) + (left as usize)
}

fn nz_uv(ctx: &DecodeCtx, idx: usize, sub: usize, _unused: bool) -> bool {
    if sub < 4 {
        ctx.nz_u[idx][sub]
    } else {
        ctx.nz_v[idx][sub - 4]
    }
}

/// Coefficient token decoding for one 4x4 block (RFC 6386 section
/// 13.3). Returns (dequantised raster coefficients, any_token_read)
/// where any_token_read means at least one non-EOB token was read
/// (incl. DCT_0), matching the tokens.c eob semantics.
#[allow(clippy::too_many_arguments)]
fn decode_block(
    dec: &mut BoolDecoder,
    coeff_probs: &[[[[u8; 11]; 3]; 8]; 4],
    block_type: usize,
    first_coeff: usize,
    dq: &[i32; 2],
    first_ctx: usize,
) -> ([[i32; 4]; 4], bool) {
    let mut coeff = [[0i32; 4]; 4];
    let mut ctx3: usize = first_ctx;
    let mut prev_zero = false;
    let mut any_token = false;
    let mut pos = first_coeff;
    while pos < 16 {
        let band = COEF_BANDS[pos];
        let probs = &coeff_probs[block_type][band][ctx3];
        let token = if prev_zero {
            treed_read_from(dec, &COEFF_TREE, probs, 2)
        } else {
            treed_read(dec, &COEFF_TREE, probs)
        };
        if token == TOK_EOB {
            break;
        }
        any_token = true;
        let abs_val: i32 = if token == TOK_DCT_0 {
            0
        } else if token < 5 {
            token as i32
        } else {
            let cat = (token - 5) as usize;
            let extra = match cat {
                0 => dct_extra(dec, &PCAT1),
                1 => dct_extra(dec, &PCAT2),
                2 => dct_extra(dec, &PCAT3),
                3 => dct_extra(dec, &PCAT4),
                4 => dct_extra(dec, &PCAT5),
                _ => dct_extra(dec, &PCAT6),
            };
            CATEGORY_BASE[cat] + extra
        };
        let signed = if abs_val != 0 {
            if dec.read_bool(128) == 1 {
                -abs_val
            } else {
                abs_val
            }
        } else {
            0
        };
        let zi = ZIGZAG[pos];
        coeff[zi / 4][zi % 4] = signed * dq[if pos == 0 { 0 } else { 1 }];
        prev_zero = token == TOK_DCT_0;
        ctx3 = if abs_val == 0 {
            0
        } else if abs_val == 1 {
            1
        } else {
            2
        };
        pos += 1;
    }
    (coeff, any_token)
}

fn dct_extra(dec: &mut BoolDecoder, probs: &[u8]) -> i32 {
    let mut v: i32 = 0;
    for &p in probs {
        v += v + dec.read_bool(p) as i32;
    }
    v
}

fn mb_filter_level(hs: &HeaderState, info: &MbInfo) -> i32 {
    let lf = &hs.loopfilter;
    let mut level = lf.level;
    if hs.segment.enabled {
        let sl = hs.segment.lf_level[info.seg_id];
        level = if hs.segment.abs { sl } else { level + sl };
    }
    level = level.clamp(0, 63);
    if lf.delta_enabled {
        level += lf.ref_delta[info.ref_frame];
        match info.mode {
            ModeKind::Intra(B_PRED) => {
                if info.ref_frame == 0 {
                    level += lf.mode_delta[0];
                }
            }
            ModeKind::InterZero => level += lf.mode_delta[1],
            ModeKind::InterSplit => level += lf.mode_delta[3],
            ModeKind::InterNearest
            | ModeKind::InterNear
            | ModeKind::InterNew => level += lf.mode_delta[2],
            _ => {}
        }
    }
    level.clamp(0, 63)
}

fn get_vseg(frame: &StoredFrame, plane: usize, edge_x: usize, y: usize) -> [i32; 8] {
    let stride = frame.stride[plane];
    let base = y * stride + edge_x;
    let mut seg = [0i32; 8];
    for i in 0..8 {
        seg[i] = frame.planes[plane][base + i - 4];
    }
    seg
}

fn put_vseg(frame: &mut StoredFrame, plane: usize, edge_x: usize, y: usize, seg: &[i32; 8]) {
    let stride = frame.stride[plane];
    let base = y * stride + edge_x;
    for i in 1..7 {
        frame.planes[plane][base + i - 4] = seg[i];
    }
}

fn get_hseg(frame: &StoredFrame, plane: usize, edge_y: usize, x: usize) -> [i32; 8] {
    let stride = frame.stride[plane];
    let mut seg = [0i32; 8];
    for i in 0..8 {
        seg[i] = frame.planes[plane][(edge_y + i - 4) * stride + x];
    }
    seg
}

fn put_hseg(frame: &mut StoredFrame, plane: usize, edge_y: usize, x: usize, seg: &[i32; 8]) {
    let stride = frame.stride[plane];
    for i in 1..7 {
        frame.planes[plane][(edge_y + i - 4) * stride + x] = seg[i];
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_normal_v_edges(
    frame: &mut StoredFrame,
    plane: usize,
    edge_x: usize,
    by: usize,
    len: usize,
    edge_limit: i32,
    interior: i32,
    hev_thr: i32,
    mb_edge: bool,
) {
    for y in by..by + len {
        let mut seg = get_vseg(frame, plane, edge_x, y);
        if mb_edge {
            loopfilter::mb_segment(hev_thr, interior, edge_limit, &mut seg);
        } else {
            loopfilter::subblock_segment(hev_thr, interior, edge_limit, &mut seg);
        }
        put_vseg(frame, plane, edge_x, y, &seg);
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_normal_h_edges(
    frame: &mut StoredFrame,
    plane: usize,
    edge_y: usize,
    bx: usize,
    len: usize,
    edge_limit: i32,
    interior: i32,
    hev_thr: i32,
    mb_edge: bool,
) {
    for x in bx..bx + len {
        let mut seg = get_hseg(frame, plane, edge_y, x);
        if mb_edge {
            loopfilter::mb_segment(hev_thr, interior, edge_limit, &mut seg);
        } else {
            loopfilter::subblock_segment(hev_thr, interior, edge_limit, &mut seg);
        }
        put_hseg(frame, plane, edge_y, x, &seg);
    }
}

fn filter_simple_v_edges(frame: &mut StoredFrame, plane: usize, edge_x: usize, by: usize, len: usize, limit: i32) {
    for y in by..by + len {
        let mut seg = get_vseg(frame, plane, edge_x, y);
        loopfilter::simple_segment(limit, &mut seg);
        put_vseg(frame, plane, edge_x, y, &seg);
    }
}

fn filter_simple_h_edges(frame: &mut StoredFrame, plane: usize, edge_y: usize, bx: usize, len: usize, limit: i32) {
    for x in bx..bx + len {
        let mut seg = get_hseg(frame, plane, edge_y, x);
        loopfilter::simple_segment(limit, &mut seg);
        put_hseg(frame, plane, edge_y, x, &seg);
    }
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
                v[y * pw + x] = stored.planes[p][y * stored.stride[p] + x].clamp(0, 255) as u16;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn kf64() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/kf64.vp8"
        ))
        .unwrap()
    }

    /// Minimal shown interframe: frame tag with part0_size 1 and one
    /// padding byte (enough to pass the partition length check).
    fn interframe() -> Vec<u8> {
        let raw: u32 = 1 | (1 << 4) | (1 << 5);
        vec![raw as u8, (raw >> 8) as u8, (raw >> 16) as u8, 0]
    }

    #[test]
    fn failed_keyframe_does_not_commit_dimensions() {
        let data = kf64();
        let mut state = DecoderState::new();
        // Truncated before the first partition length check: the old code
        // committed 64x64 here, leaving refs empty.
        assert_eq!(
            state.decode_packet(&data[..10]).unwrap_err(),
            Error::UnexpectedEof
        );
        assert_eq!(
            state.decode_packet(&interframe()).unwrap_err(),
            Error::Invalid("inter frame before keyframe")
        );
    }

    #[test]
    fn interframe_after_damaged_keyframe_reports_missing_reference() {
        let mut damaged = kf64();
        // Non-zero reserved colour_space/clamping bits in the first
        // partition fail the compressed header after the dimension check.
        damaged[10] |= 0xC0;
        let mut state = DecoderState::new();
        assert_eq!(
            state.decode_packet(&damaged).unwrap_err(),
            Error::Unsupported("reserved colour_space/clamping bits")
        );
        assert_eq!(
            state.decode_packet(&interframe()).unwrap_err(),
            Error::Invalid("missing reference frame")
        );
    }

    #[test]
    fn decodes_the_committed_keyframe() {
        let mut state = DecoderState::new();
        let frames = state.decode_packet(&kf64()).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!((frames[0].width, frames[0].height), (64, 64));
    }
}
