//! Packets in, pictures out (RFC 6386 sections 9 and 19): splitting a frame
//! into its partitions, the state that lasts from one frame to the next, and
//! the reference frames (section 9.7).
//!
//! Frames depend on earlier ones only through their headers, their samples and
//! the segment map. So with several threads the headers are read here, one
//! packet after the other, and each thread decodes a whole frame, which waits
//! for no more than the lines of others that it predicts from. All a packet
//! can have wrong shows in its headers: a partition that is too short reads as
//! zeros at its end.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use oc_threads::Workers;

use crate::booldec::BoolDecoder;
use crate::error::{Error, Result};
use crate::frame::{FrameJob, ModeStream, Scratch, SegmentWriter, Segments};
use crate::header::{
    parse_compressed_header, parse_uncompressed, restore_entropy_if_needed, FrameType,
    HeaderState, REF_ALTREF, REF_GOLDEN, REF_LAST,
};
use crate::shared::{Pool, SegmentMap, SharedFrame, Size};

/// A decoded picture, 8 bits and 4:2:0. It shares its samples with the
/// decoder, which uses their memory again when the picture and its clones are
/// gone.
#[derive(Clone)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    frame: Arc<SharedFrame>,
}

impl Picture {
    /// Samples from one row of a plane to the next: 0 is luma, 1 Cb and 2 Cr.
    pub fn stride(&self, plane: usize) -> usize {
        self.frame.size().stride(plane)
    }

    /// Width and height of a plane, without what is coded past the edges.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (width, height) = (self.width as usize, self.height as usize);
        match plane {
            0 => (width, height),
            _ => (width.div_ceil(2), height.div_ceil(2)),
        }
    }

    /// The coded samples of a plane, of which those of the picture are in the
    /// upper left.
    pub fn samples(&self, plane: usize) -> &[u8] {
        self.frame.plane(plane)
    }
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Picture({}x{})", self.width, self.height)
    }
}

/// What became of a packet, in the order of the packets.
enum Pending {
    Frame { picture: Picture, show: bool },
    Failed(Error),
}

pub struct DecoderState {
    hs: HeaderState,
    width: usize,
    height: usize,
    /// Last, golden and altref frame.
    refs: [Option<Arc<SharedFrame>>; 3],
    /// Persistent per-MB segment ids across frames (section 10).
    segments: Arc<SegmentMap>,
    pool: Arc<Pool>,
    /// For decoding on the calling thread.
    scratch: Scratch,
    /// None to do that.
    workers: Option<Workers<Scratch>>,
    pending: VecDeque<Pending>,
    scalar: bool,
}

impl DecoderState {
    /// A decoder that does all work in the calls to it.
    pub fn new() -> Self {
        Self::with_threads(1)
    }

    /// A decoder that works on up to `threads` frames at the same time.
    pub fn with_threads(threads: usize) -> Self {
        DecoderState {
            hs: HeaderState::new(),
            width: 0,
            height: 0,
            refs: Default::default(),
            segments: Arc::new(SegmentMap::zero(0)),
            pool: Arc::default(),
            scratch: Scratch::default(),
            workers: (threads > 1).then(|| Workers::new(threads)),
            pending: VecDeque::new(),
            scalar: false,
        }
    }

    /// Goes on without vector instructions, to compare with them.
    #[doc(hidden)]
    pub fn set_scalar(&mut self) {
        self.scalar = true;
    }

    /// Decode one packet (one IVF frame / MP4 sample) and get the next
    /// picture to display, if there is one: some frames are hidden. With
    /// several threads, what a packet gives, be it a picture or an error,
    /// comes a few packets later.
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Option<Picture>> {
        let started = self.start(data);
        let Some(workers) = &self.workers else {
            let (picture, show) = started?;
            return Ok(show.then_some(picture));
        };
        let limit = workers.count();
        self.pending.push_back(match started {
            Ok((picture, show)) => Pending::Frame { picture, show },
            Err(error) => Pending::Failed(error),
        });
        self.next(limit).transpose()
    }

    /// The pictures and errors that are left at the end of the stream.
    pub fn flush(&mut self) -> Vec<Result<Picture>> {
        std::iter::from_fn(|| self.next(0)).collect()
    }

    /// The result of the oldest packet that has one, if it is there or if more
    /// than `limit` packets are pending.
    fn next(&mut self, limit: usize) -> Option<Result<Picture>> {
        loop {
            let full = self.pending.len() > limit;
            match self.pending.front()? {
                Pending::Frame { picture, .. } if !full && !picture.frame.is_ended() => {
                    return None;
                }
                _ => {}
            }
            match self.pending.pop_front()? {
                Pending::Failed(error) => return Some(Err(error)),
                Pending::Frame { picture, show } => {
                    if !picture.frame.wait_ended() {
                        return Some(Err(Error::Invalid("frame failed to decode")));
                    }
                    if show {
                        return Some(Ok(picture));
                    }
                }
            }
        }
    }

    /// Reads the headers of a packet and decodes its frame, or has a thread do
    /// that. Returns whether to show it, too.
    fn start(&mut self, data: &[u8]) -> Result<(Picture, bool)> {
        let (ftype, version, show, wtag, htag, part1_off, part0_size) =
            parse_uncompressed(data)?;
        let key = ftype == FrameType::Key;
        if data.len() < part1_off + part0_size {
            return Err(Error::UnexpectedEof);
        }
        if key {
            self.width = wtag;
            self.height = htag;
            // The old references may have another size, and nothing may use
            // them if this frame turns out to be damaged.
            self.refs = Default::default();
        } else {
            if self.width == 0 {
                return Err(Error::Invalid("inter frame before keyframe"));
            }
            if self.refs.iter().any(Option::is_none) {
                return Err(Error::Invalid("missing reference frame"));
            }
        }
        let (width, height) = (self.width, self.height);
        let size = Size {
            cols: width.div_ceil(16),
            rows: height.div_ceil(16),
        };
        let count = size.cols * size.rows;
        let first = part1_off..part1_off + part0_size;
        let mut dec0 = BoolDecoder::new(&data[first.clone()]);
        let header = parse_compressed_header(
            &mut dec0,
            ftype,
            version,
            show,
            width,
            height,
            part0_size,
            part1_off,
            &data[first.end..],
            &mut self.hs,
        )?;
        let tokens = token_partitions(first.end, &header.partition_sizes, data.len())?;

        let hs = self.hs.clone();
        // RFC 6386 does not say how long a map lasts. As with libvpx, it does
        // until the next key frame, also over frames without segments.
        if key {
            self.segments = Arc::new(SegmentMap::zero(count));
        }
        let segments = if !hs.segment.enabled {
            Segments::None
        } else if hs.segment.update_map {
            self.segments = Arc::new(SegmentMap::new(count));
            Segments::Update(SegmentWriter(Arc::clone(&self.segments)))
        } else {
            Segments::Keep(Arc::clone(&self.segments))
        };
        let (frame, writer) = SharedFrame::new(size, &self.pool);
        let job = FrameJob {
            hs,
            key,
            version,
            modes: ModeStream {
                bytes: first,
                state: dec0.position(),
            },
            tokens,
            refs: self.refs.clone(),
            segments,
            writer,
            scalar: self.scalar,
        };
        restore_entropy_if_needed(&mut self.hs);
        self.update_references(&frame);
        match &mut self.workers {
            None => job.run(data, &mut self.scratch)?,
            Some(workers) => {
                let data = data.to_vec();
                // What an error here says shows in the frame as well, which
                // ends too early.
                workers.run(move |scratch| drop(job.run(&data, scratch)));
            }
        }
        let picture = Picture {
            width: width as u32,
            height: height as u32,
            frame,
        };
        Ok((picture, show))
    }

    /// Section 9.7: first the copies between the references, then what the new
    /// frame replaces. Which copy comes first is not said there; with libvpx
    /// it is that to altref, so that golden keeps its frame if both are to be
    /// copied from each other.
    fn update_references(&mut self, frame: &Arc<SharedFrame>) {
        const LAST: usize = REF_LAST - 1;
        const GOLDEN: usize = REF_GOLDEN - 1;
        const ALTREF: usize = REF_ALTREF - 1;
        let reference = &self.hs.reference;
        match reference.copy_arf {
            1 => self.refs[ALTREF] = self.refs[LAST].clone(),
            2 => self.refs[ALTREF] = self.refs[GOLDEN].clone(),
            _ => {}
        }
        match reference.copy_gf {
            1 => self.refs[GOLDEN] = self.refs[LAST].clone(),
            2 => self.refs[GOLDEN] = self.refs[ALTREF].clone(),
            _ => {}
        }
        for (refresh, at) in [
            (reference.refresh_gf, GOLDEN),
            (reference.refresh_arf, ALTREF),
            (reference.refresh_last, LAST),
        ] {
            if refresh {
                self.refs[at] = Some(Arc::clone(frame));
            }
        }
    }
}

/// Where the token partitions are (section 9.5): behind the first partition
/// and the 24-bit sizes of all of them but the last.
fn token_partitions(start: usize, sizes: &[usize], len: usize) -> Result<Vec<Range<usize>>> {
    let mut at = start + 3 * (sizes.len() - 1);
    sizes
        .iter()
        .map(|size| {
            let range = at..at + size;
            at = range.end;
            if at > len {
                return Err(Error::UnexpectedEof);
            }
            Ok(range)
        })
        .collect()
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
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
        // The reserved colour space in the first partition fails the
        // compressed header after the dimension check.
        damaged[10] |= 0x80;
        let mut state = DecoderState::new();
        assert_eq!(
            state.decode_packet(&damaged).unwrap_err(),
            Error::Unsupported("reserved colour space 1")
        );
        assert_eq!(
            state.decode_packet(&interframe()).unwrap_err(),
            Error::Invalid("missing reference frame")
        );
    }

    #[test]
    fn decodes_the_committed_keyframe() {
        let mut state = DecoderState::new();
        let picture = state.decode_packet(&kf64()).unwrap().unwrap();
        assert_eq!((picture.width, picture.height), (64, 64));
        assert!(state.flush().is_empty());
    }

    #[test]
    fn results_keep_the_order_of_the_packets_with_threads() {
        let mut state = DecoderState::with_threads(3);
        let packets = [kf64(), vec![0], interframe(), kf64(), kf64()[..10].to_vec(), kf64()];
        let mut results: Vec<Result<Picture>> = Vec::new();
        for packet in &packets {
            results.extend(state.decode_packet(packet).transpose());
        }
        results.extend(state.flush());
        let results: Vec<_> = results.into_iter().map(|r| r.map(|p| p.width)).collect();
        let eof = Err(Error::UnexpectedEof);
        assert_eq!(results, [Ok(64), eof.clone(), Ok(64), Ok(64), eof, Ok(64)]);
    }
}
