//! One frame while it is decoded and for as long as it is referred to: what
//! its headers say, and the arrays the tiles fill.

use std::sync::Arc;

use crate::constants::*;
use crate::frame::{get_relative_dist, FrameHeader, FrameType, GM_TRANSLATION};
use crate::grid::{run, Grid};
use crate::sequence::SequenceHeader;
use crate::side::{SavedMv, Side};
use crate::syntax::{Mv, Params};
use crate::tables::DIV_MULT;
use crate::warp;

/// Motion of an earlier frame that passes through an 8x8 block of this one
/// (section 7.9): the vector and the distance it covers, 0 if there is none.
#[derive(Clone, Copy, Default, PartialEq)]
#[repr(align(8))]
pub struct Projected {
    pub mv: Mv,
    pub distance: u8,
}

/// Parsed state that tiles of this frame and later frames use.
#[derive(Default)]
pub struct Motion {
    /// Vectors for later frames, per 8x8 block. Empty for intra frames.
    pub saved: Grid<SavedMv>,
    pub cols: usize,
    pub rows: usize,
    pub order_hint: u32,
    /// Order hints of the references that `saved` names.
    pub hints: [u32; TOTAL_REFS_PER_FRAME],
}

/// What parsing needs of one reference frame.
pub struct Reference {
    pub order_hint: u32,
    pub width: u32,
    pub height: u32,
}

impl Params {
    /// `refs` are the frames named by `ref_frame_idx`, for an inter frame.
    pub fn new(seq: &SequenceHeader, hdr: &FrameHeader, refs: &[Reference]) -> Params {
        let color = &seq.color;
        let bits = seq.order_hint_bits as u32;
        let mut params = Params {
            subx: color.subsampling_x as usize,
            suby: color.subsampling_y as usize,
            planes: color.num_planes,
            bit_depth: color.bit_depth as u32,
            hints: [hdr.order_hint; 8],
            sign_bias: [false; 8],
            saves_mv: [false; 8],
            distance: [0; 8],
            scaled: [false; 8],
            global_warp: [false; 8],
            lossless: [false; 8],
            segment_qidx: [0; 8],
            filter_levels: hdr.loop_filter_level != [0; 4],
            cdef: seq.enable_cdef && !hdr.coded_lossless && !hdr.allow_intrabc,
            sb4: if seq.use_128x128_superblock { 32 } else { 16 },
            seq: seq.clone(),
            hdr: hdr.clone(),
        };
        for (r, reference) in (1..).zip(refs) {
            params.hints[r] = reference.order_hint;
            let ahead = get_relative_dist(reference.order_hint, hdr.order_hint, bits);
            params.sign_bias[r] = ahead > 0;
            params.saves_mv[r] = ahead < 0;
            params.distance[r] = get_relative_dist(hdr.order_hint, reference.order_hint, bits);
            let scale = |reference: u32, size: u32| {
                ((reference << REF_SCALE_SHIFT) + size / 2) / size.max(1)
            };
            let same = 1 << REF_SCALE_SHIFT;
            params.scaled[r] = scale(reference.width, hdr.frame_width) != same
                || scale(reference.height, hdr.frame_height) != same;
            params.global_warp[r] = hdr.gm_type[r] > GM_TRANSLATION
                && !params.scaled[r]
                && warp::shear(&hdr.gm_params[r]).is_some();
        }
        for segment in 0..MAX_SEGMENTS {
            let delta = params.segment_feature(segment, SEG_LVL_ALT_Q).unwrap_or(0);
            let qidx = (hdr.base_q_idx as i32 + delta).clamp(0, 255);
            params.segment_qidx[segment] = qidx;
            params.lossless[segment] = qidx == 0
                && hdr.delta_q_y_dc == 0
                && hdr.delta_q_u_dc == 0
                && hdr.delta_q_u_ac == 0
                && hdr.delta_q_v_dc == 0
                && hdr.delta_q_v_ac == 0;
        }
        params
    }
}

/// Everything the tile parsers of a frame share.
pub struct FrameData<'a> {
    pub params: &'a Params,
    pub side: Side,
    pub motion: Arc<Motion>,
    /// Projected motion, empty unless `use_ref_frame_mvs`.
    pub field: Grid<Projected>,
    /// The segment of each 4x4 block, `None` for all zero.
    pub segments: Option<Arc<Grid<u8>>>,
    pub prev_segments: Option<Arc<Grid<u8>>>,
}

/// `get_mv_projection()` (section 7.9.3) for a positive denominator.
#[inline]
pub fn project_mv(mv: Mv, numerator: i32, denominator: i32) -> Mv {
    let factor = numerator.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE)
        * DIV_MULT[denominator.clamp(0, MAX_FRAME_DISTANCE) as usize];
    // At most 2^15 * 31 * 2^14, so 64 bits are needed only just.
    let scale = |v: i16| {
        let product = v as i64 * factor as i64;
        let rounded = (product.abs() + (1 << 13)) >> 14;
        (if product < 0 { -rounded } else { rounded }).clamp(-16383, 16383) as i16
    };
    Mv {
        y: scale(mv.y),
        x: scale(mv.x),
    }
}

/// Motion field estimation (section 7.9.2). `refs` are indexed like
/// `ref_frame_idx`.
pub fn estimate_motion_field(params: &Params, refs: &[Arc<Motion>], field: &mut Grid<Projected>) {
    let hdr = &params.hdr;
    let bits = params.seq.order_hint_bits as u32;
    let (cols, rows) = (hdr.mi_cols >> 1, hdr.mi_rows >> 1);
    field.reset(cols, rows);
    let ahead = |r: u8| get_relative_dist(params.hints[r as usize], hdr.order_hint, bits);
    let project = |source: u8, sign: i32| -> bool {
        let motion = &refs[source as usize - 1];
        if (motion.cols, motion.rows) != (cols, rows) {
            return false;
        }
        let to_current = ahead(source);
        let covers: [i32; 8] =
            std::array::from_fn(|r| get_relative_dist(motion.order_hint, motion.hints[r], bits));
        if to_current.abs() > MAX_FRAME_DISTANCE {
            return true;
        }
        for row in 0..rows {
            // SAFETY: the frames referred to are parsed, so nothing writes
            // their motion any more.
            let source = unsafe { motion.saved.row(row, 0..cols) };
            let mut last = SavedMv::default();
            let mut moved: Option<(i32, i32, Projected)> = None;
            let mut next = 0;
            while next < cols {
                // The cells of a block move by the same distance.
                let (col, saved) = (next, source[next]);
                next = (col + saved.len.max(1) as usize).min(cols);
                if saved.reference == 0 {
                    continue;
                }
                if (saved.mv, saved.reference) != (last.mv, last.reference) {
                    last = saved;
                    let distance = covers[saved.reference as usize];
                    moved = (distance > 0 && distance <= MAX_FRAME_DISTANCE).then(|| {
                        let mv = project_mv(saved.mv, to_current * sign, distance);
                        let shift = |v: i16| {
                            if v >= 0 {
                                v as i32 >> 6
                            } else {
                                -(-(v as i32) >> 6)
                            }
                        };
                        let cell = Projected {
                            mv: saved.mv,
                            distance: distance as u8,
                        };
                        (sign * shift(mv.y), sign * shift(mv.x), cell)
                    });
                }
                let Some((down, right, cell)) = moved else {
                    continue;
                };
                let to_row = row as i32 + down;
                if to_row >> 3 != row as i32 >> 3 || to_row >= rows as i32 {
                    continue;
                }
                // Vectors may leave their 64x64 block by 64 samples to the
                // left and right only.
                let mut from = col;
                while from < next {
                    let base = from & !7;
                    let end = next.min(base + 8);
                    let (base, cols) = (base as i32, cols as i32);
                    let first = (from as i32 + right).max(base - MAX_OFFSET_WIDTH).max(0);
                    let last = (end as i32 + right)
                        .min(base + 8 + MAX_OFFSET_WIDTH)
                        .min(cols);
                    if first < last {
                        let to = first as usize..last as usize;
                        // SAFETY: `field` is borrowed for writing.
                        run(unsafe { field.row_mut(to_row as usize, to) }, cell);
                    }
                    from = end;
                }
            }
        }
        true
    };
    if refs[0].hints[ALTREF_FRAME as usize] != params.hints[GOLDEN_FRAME as usize] {
        project(LAST_FRAME, -1);
    }
    let mut left = MFMV_STACK_SIZE - 2;
    for source in [BWDREF_FRAME, ALTREF2_FRAME] {
        if ahead(source) > 0 && project(source, 1) {
            left -= 1;
        }
    }
    if ahead(ALTREF_FRAME) > 0 && left >= 0 && project(ALTREF_FRAME, 1) {
        left -= 1;
    }
    if left >= 0 {
        project(LAST2_FRAME, -1);
    }
}

impl<'a> FrameData<'a> {
    /// Prepares the arrays for a frame. The buffers of `side` are used again.
    pub fn new(params: &'a Params, mut side: Side, prev_segments: Option<Arc<Grid<u8>>>) -> Self {
        let hdr = &params.hdr;
        // load_previous_segment_ids(): a map of another size is not used.
        let prev_segments =
            prev_segments.filter(|map| (map.cols(), map.rows()) == (hdr.mi_cols, hdr.mi_rows));
        side.reset(params);
        let inter = !matches!(hdr.frame_type, FrameType::Key | FrameType::IntraOnly);
        let (cols, rows) = (hdr.mi_cols >> 1, hdr.mi_rows >> 1);
        // Intra frames have no size here, which rules out projecting them.
        let motion = Motion {
            saved: if inter {
                Grid::new(cols, rows)
            } else {
                Grid::default()
            },
            cols: if inter { cols } else { 0 },
            rows: if inter { rows } else { 0 },
            order_hint: hdr.order_hint,
            hints: if inter { params.hints } else { [0; 8] },
        };
        let segments = match (hdr.segmentation_enabled, hdr.seg_update_map) {
            (false, _) => None,
            // Without a new map, the previous one is carried on unchanged.
            (true, false) => prev_segments.clone(),
            (true, true) => Some(Arc::new(Grid::new(hdr.mi_cols, hdr.mi_rows))),
        };
        FrameData {
            side,
            motion: Arc::new(motion),
            field: Grid::default(),
            segments,
            prev_segments,
            params,
        }
    }
}
