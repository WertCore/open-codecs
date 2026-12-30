//! What parsing a tile hands to reconstruction: no pixels, no CDFs, and
//! nothing that needs a neighbouring block to interpret.

use crate::frame::FrameHeader;
use crate::sequence::SequenceHeader;

/// A motion vector in eighths of a sample.
#[derive(Clone, Copy, Default, Debug)]
#[repr(C, align(4))]
pub struct Mv {
    pub y: i16,
    pub x: i16,
}

impl PartialEq for Mv {
    #[inline(always)]
    fn eq(&self, o: &Mv) -> bool {
        // At once, and not one after the other.
        let both = |mv: &Mv| mv.y as u16 as u32 | (mv.x as u16 as u32) << 16;
        both(self) == both(o)
    }
}

impl Eq for Mv {}

impl Mv {
    pub fn new(y: i32, x: i32) -> Mv {
        let clamp = |v: i32| v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        Mv {
            y: clamp(y),
            x: clamp(x),
        }
    }

    pub fn is_zero(self) -> bool {
        self == Mv::default()
    }
}

/// Another block's motion, for overlapped prediction and for the chroma of
/// blocks narrower than eight samples.
#[derive(Clone, Copy, Default)]
pub struct Neighbour {
    pub mv: Mv,
    pub reference: u8,
    pub filters: [u8; 2],
    /// Offset and length along the edge, in units of four luma samples.
    pub at: u8,
    pub len: u8,
}

pub const EDGE_UP: u8 = 1;
pub const EDGE_LEFT: u8 = 2;
/// Samples above and to the right, or below and to the left, are decoded.
pub const EDGE_UP_RIGHT: u8 = 4;
pub const EDGE_DOWN_LEFT: u8 = 8;

/// `motion_mode`.
pub const MOTION_OBMC: u8 = 1;
pub const MOTION_WARP: u8 = 2;

/// One block, with the state its prediction needs.
#[derive(Clone, Copy, Default)]
pub struct Block {
    pub col: u16,
    pub row: u16,
    pub size: u8,
    pub has_chroma: bool,
    pub inter: bool,
    pub intrabc: bool,
    pub lossless: bool,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub angle: [i8; 2],
    /// Filter intra mode plus one.
    pub filter_intra: u8,
    pub cfl_alpha: [i8; 2],
    /// Whether a neighbour uses a smooth mode, for luma and for chroma.
    pub smooth: [bool; 2],
    pub palette: [u8; 2],
    pub refs: [u8; 2],
    pub mv: [Mv; 2],
    pub filters: [u8; 2],
    pub motion: u8,
    pub compound: u8,
    pub wedge_index: u8,
    pub wedge_sign: bool,
    pub mask_type: u8,
    /// Interintra mode plus one.
    pub interintra: u8,
    pub wedge_interintra: bool,
    /// Edges for the intra part of an interintra block, by plane.
    pub interintra_edge: [u8; 3],
    /// Overlapping neighbours above and to the left, or the number of blocks
    /// that share this one's chroma in the first entry.
    pub neighbours: [u8; 2],
    pub transforms: u16,
}

/// One transform block: of an intra block always, of an inter block only if
/// it has coefficients.
#[derive(Clone, Copy, Default)]
pub struct Transform {
    /// Position in the plane, in units of four samples.
    pub x: u16,
    pub y: u16,
    pub plane: u8,
    pub size: u8,
    pub kind: u8,
    pub edge: u8,
    /// Coefficients that follow in the stream of them.
    pub coefs: u16,
    /// Rows and columns up to the last coefficient the scan can have reached.
    pub rows: u8,
    pub cols: u8,
    /// The sum of their magnitudes, or the largest number.
    pub sum: u16,
}

/// Everything parsed from one superblock row of a tile. The lists are in
/// decoding order and consumed front to back.
#[derive(Default)]
pub struct Records {
    pub blocks: Vec<Block>,
    pub transforms: Vec<Transform>,
    /// Dequantised coefficients: place in [`crate::itx::Coefs`] in the low ten
    /// bits, value in the upper 22.
    pub coefs: Vec<u32>,
    pub neighbours: Vec<Neighbour>,
    pub warps: Vec<[i32; 6]>,
    pub palettes: Vec<[u16; 8]>,
    pub color_maps: Vec<u8>,
    /// Lowest luma row needed of each reference frame, exclusive.
    pub need: [i32; 8],
}

impl Records {
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.transforms.clear();
        self.coefs.clear();
        self.neighbours.clear();
        self.warps.clear();
        self.palettes.clear();
        self.color_maps.clear();
        self.need = [0; 8];
    }
}

/// Everything about a frame that is known once its header is parsed.
pub struct Params {
    pub seq: SequenceHeader,
    pub hdr: FrameHeader,
    /// Subsampling of the chroma planes.
    pub subx: usize,
    pub suby: usize,
    pub planes: usize,
    pub bit_depth: u32,
    /// Order hints of the reference frames, by reference name.
    pub hints: [u32; 8],
    /// Whether a reference comes after this frame in output order.
    pub sign_bias: [bool; 8],
    /// Whether a reference comes before it, so that its motion is kept.
    pub saves_mv: [bool; 8],
    /// Distance from the reference to this frame, positive for past ones.
    pub distance: [i32; 8],
    /// Whether the reference has another size than this frame.
    pub scaled: [bool; 8],
    /// Whether blocks with global motion are warped by it.
    pub global_warp: [bool; 8],
    pub lossless: [bool; 8],
    /// `get_qidx(1, segment)`.
    pub segment_qidx: [i32; 8],
    pub filter_levels: bool,
    pub cdef: bool,
    pub sb4: usize,
}

impl Params {
    pub fn sb_rows(&self) -> usize {
        self.hdr.mi_rows.div_ceil(self.sb4)
    }

    /// Subsampling of one plane.
    pub fn sub(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (self.subx, self.suby)
        }
    }

    pub fn segment_feature(&self, segment: usize, feature: usize) -> Option<i32> {
        (self.hdr.segmentation_enabled && self.hdr.seg_feature_enabled[segment][feature])
            .then(|| self.hdr.seg_feature_data[segment][feature])
    }
}
