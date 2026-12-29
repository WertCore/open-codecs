//! Decoding one picture: what its slices share, and the loop filter that
//! follows them down the picture.

use std::sync::Arc;

use crate::decoder::SliceHeader;
use crate::error::{Error, Result};
use crate::mbinfo::{EdgeCtx, MbInfo};
use crate::param::{Pps, Sps};
use crate::shared::FrameWriter;
use crate::slice::{MbState, RefPic, SliceDecoder, SliceInfo};
use crate::transform::LevelScale;

/// One slice ready to be decoded.
pub struct SliceJob {
    pub sh: SliceHeader,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub slice_num: u32,
    pub refs: [Vec<RefPic>; 2],
    pub rbsp: Vec<u8>,
    pub info: SliceInfo,
}

/// Buffers a thread keeps from one picture to the next.
#[derive(Default)]
pub struct Scratch {
    mb_infos: Vec<MbInfo>,
    top: Vec<EdgeCtx>,
    mb: Option<Box<MbState>>,
    /// The level scale of the last slice and the parameter sets it is from.
    scale: Option<(Arc<Sps>, Arc<Pps>, Box<LevelScale>)>,
}

/// A picture being decoded.
pub struct PictureDecoder {
    pub frame: FrameWriter,
    pub poc: i32,
    pub chroma_format_idc: u32,
    pub width_mbs: usize,
    pub height_mbs: usize,
    pub mb_infos: Vec<MbInfo>,
    /// The last macroblock of each column, for the one below.
    pub top: Vec<EdgeCtx>,
    /// Deblocking parameters per slice number.
    pub slices: Vec<SliceInfo>,
    /// Leading macroblock rows completely reconstructed / deblocked.
    rows_complete: usize,
    rows_deblocked: usize,
    /// The first error met in this picture. It is reported in place of
    /// the picture when its turn for output comes.
    error: Option<Error>,
    mb: Option<Box<MbState>>,
    scale: Option<(Arc<Sps>, Arc<Pps>, Box<LevelScale>)>,
}

impl PictureDecoder {
    pub fn new(frame: FrameWriter, poc: i32, scratch: &mut Scratch) -> PictureDecoder {
        let desc = frame.desc();
        let (width_mbs, height_mbs) = (desc.width / 16, desc.height / 16);
        let mut mb_infos = std::mem::take(&mut scratch.mb_infos);
        mb_infos.clear();
        mb_infos.resize(width_mbs * height_mbs, MbInfo::NONE);
        let mut top = std::mem::take(&mut scratch.top);
        top.resize(width_mbs, EdgeCtx::NONE);
        PictureDecoder {
            poc,
            chroma_format_idc: desc.chroma_format_idc,
            width_mbs,
            height_mbs,
            mb_infos,
            top,
            slices: Vec::new(),
            rows_complete: 0,
            rows_deblocked: 0,
            error: None,
            mb: scratch.mb.take(),
            scale: scratch.scale.take(),
            frame,
        }
    }

    fn row_complete(&self, r: usize) -> bool {
        let w = self.width_mbs;
        self.mb_infos[r * w..(r + 1) * w]
            .iter()
            .all(|m| m.decoded())
    }

    /// Called when the last macroblock of a row is reconstructed. Once a row
    /// and the row below it are complete, the row is deblocked (8.7), since
    /// intra prediction reads unfiltered samples, and what is final then is
    /// published to the pictures that predict from this one.
    pub fn row_done(&mut self) {
        while self.rows_complete < self.height_mbs && self.row_complete(self.rows_complete) {
            self.rows_complete += 1;
        }
        self.deblock(self.rows_complete.saturating_sub(1));
    }

    fn deblock(&mut self, rows: usize) {
        while self.rows_deblocked < rows {
            crate::deblock::deblock_row(self, self.rows_deblocked);
            self.rows_deblocked += 1;
            self.frame.publish(self.rows_deblocked);
        }
    }

    /// Decode one slice, or record why it cannot be. After the first
    /// error the picture is lost, so its remaining slices are skipped.
    pub fn run_slice(&mut self, job: Result<SliceJob>) {
        if self.error.is_none() {
            self.error = job.and_then(|job| self.decode_slice(&job)).err();
        }
    }

    fn decode_slice(&mut self, job: &SliceJob) -> Result<()> {
        self.slices.push(job.info);
        // Slices nearly always use the same parameter sets as the last.
        let scale = match self.scale.take() {
            Some(s) if Arc::ptr_eq(&s.0, &job.sps) && Arc::ptr_eq(&s.1, &job.pps) => s,
            _ => {
                let (lists4, lists8) = job.pps.scaling_matrices(&job.sps);
                let ls = Box::new(LevelScale::new(&lists4, &lists8));
                (job.sps.clone(), job.pps.clone(), ls)
            }
        };
        let mb = self.mb.take().unwrap_or_else(MbState::new);
        let mut slice = SliceDecoder::new(
            self,
            &job.sh,
            &job.sps,
            &job.pps,
            &scale.2,
            job.slice_num,
            &job.refs,
            mb,
        )?;
        let result = slice.decode(&job.rbsp, job.sh.data_bit_pos);
        self.mb = Some(slice.into_state());
        self.scale = Some(scale);
        result
    }

    /// No more slices: check that every macroblock arrived, deblock what is
    /// left and hand the frame over, or report the picture's error.
    pub fn end(mut self, scratch: &mut Scratch) {
        if self.error.is_none() && !(0..self.height_mbs).all(|r| self.row_complete(r)) {
            self.error = Some(Error::Invalid("picture is missing macroblocks"));
        }
        if self.error.is_none() {
            self.deblock(self.height_mbs);
            // After an error coefficients may be left in the buffers.
            scratch.mb = self.mb;
        }
        scratch.mb_infos = self.mb_infos;
        scratch.top = self.top;
        scratch.scale = self.scale;
        self.frame.end(self.error);
    }
}
