//! Frame-level orchestration: headers, compressed headers, tiles, loop
//! filtering, probability-context refresh/saving (spec sections 6.1,
//! 7.1.2, 8.4, 8.8, 8.9), and output packing.

use crate::compressed::{
    adapt_coef_probs, adapt_noncoef_probs, parse_compressed_header, FrameProbs,
};
use crate::error::{Error, Result};
use crate::header::{parse_frame_header, FrameHeader, FrameType, HeaderState};
use crate::loopfilter::{apply_loop_filter, LoopFilterArrays};
use crate::tile::{StoredFrame, TileDecoder};

/// Largest coded frame accepted, in luma samples: about twice the 35.7
/// million of level 6.3. Header fields alone allow 65536x65536, which a
/// few bytes of input could otherwise turn into gigabytes of buffers.
pub const MAX_FRAME_AREA: u64 = 1 << 26;

/// A decoded frame: tightly packed cropped planes.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub planes: [Vec<u16>; 3],
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    /// `color_space` (section 7.2.2), 0 for unknown.
    pub color_space: u8,
    /// Whether samples use their full range.
    pub color_range: bool,
}

/// AVX2 i32→u16 row conversion for `pack_plane` (values already in
/// [0, 2^bit_depth), so the saturating cvt is exact here).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_rows_avx2(src: &[i32], stride: usize, pw: usize, ph: usize, packed: &mut [u16]) {
    use std::arch::x86_64::*;
    for row in 0..ph {
        let s = &src[row * stride..row * stride + pw];
        let d = &mut packed[row * pw..(row + 1) * pw];
        let mut c = 0usize;
        while c + 8 <= pw {
            let v = _mm256_loadu_si256(s.as_ptr().add(c) as *const __m256i);
            // Pack 8×i32 → 8×u16 by shuffling out the low two bytes of
            // each lane (identical to `as u16` truncation), then
            // compacting the two 128-bit halves. (`_mm256_cvtepi32_epi16`
            // would need AVX-512.) Shuffle control is per-lane.
            let shuf = _mm256_setr_epi8(
                0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
            );
            let packed = _mm256_shuffle_epi8(v, shuf);
            let compact = _mm256_permute4x64_epi64(packed, 0b00_00_10_00);
            _mm_storeu_si128(d.as_mut_ptr().add(c) as *mut __m128i, _mm256_castsi256_si128(compact));
            c += 8;
        }
        for c in c..pw {
            d[c] = s[c] as u16;
        }
    }
}

fn pack_plane(stored: &StoredFrame, plane: usize) -> Vec<u16> {
    let (subx, suby) = if plane > 0 {
        (
            usize::from(stored.subsampling_x),
            usize::from(stored.subsampling_y),
        )
    } else {
        (0, 0)
    };
    let pw = ((stored.width as usize) + (1 << subx) - 1) >> subx;
    let ph = ((stored.height as usize) + (1 << suby) - 1) >> suby;
    let stride = stored.plane_w[plane];
    let mut packed = vec![0u16; pw * ph];
    #[cfg(target_arch = "x86_64")]
    {
        if pw >= 8 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked; values are in [0, 2^bit_depth) by
            // construction, so the saturating conversion is exact.
            unsafe {
                pack_rows_avx2(&stored.planes[plane], stride, pw, ph, &mut packed);
            }
            return packed;
        }
    }
    for row in 0..ph {
        let src = row * stride;
        for (dst, &v) in packed[row * pw..(row + 1) * pw]
            .iter_mut()
            .zip(stored.planes[plane][src..src + pw].iter())
        {
            *dst = v as u16;
        }
    }
    packed
}

fn pack(stored: &StoredFrame) -> Decoded {
    // Stored planes are already clamped to [0, 2^bit_depth) by every
    // reconstruction path, so the narrowing cast needs no per-sample clamp.
    // Planes pack independently, in parallel on large frames.
    let planes: [Vec<u16>; 3] =
        if stored.width as usize * stored.height as usize >= 1 << 16 {
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..3)
                    .map(|plane| scope.spawn(move || pack_plane(stored, plane)))
                    .collect();
                let mut out: [Vec<u16>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                for (plane, handle) in handles.into_iter().enumerate() {
                    out[plane] = handle.join().unwrap();
                }
                out
            })
        } else {
            [
                pack_plane(stored, 0),
                pack_plane(stored, 1),
                pack_plane(stored, 2),
            ]
        };
    Decoded {
        planes,
        width: stored.width,
        height: stored.height,
        bit_depth: stored.bit_depth,
        subsampling_x: stored.subsampling_x,
        subsampling_y: stored.subsampling_y,
        color_space: stored.color_space,
        color_range: stored.color_range,
    }
}

/// Cross-frame decoder state: reference-frame store, probability
/// contexts, previous-frame motion/segment fields, and header state.
pub struct DecoderState {
    header_state: HeaderState,
    contexts: [FrameProbs; 4],
    frames: [Option<std::sync::Arc<StoredFrame>>; 8],
    prev_mvs: Vec<[[i32; 2]; 2]>,
    prev_ref_frames: Vec<[i32; 2]>,
    prev_segment_ids: Vec<u8>,
    mvs_working: Vec<[[i32; 2]; 2]>,
    sub_mvs_working: Vec<[[[i32; 2]; 4]; 2]>,
    prev_width: u32,
    prev_height: u32,
    prev_show_frame: bool,
    have_prev: bool,
}

impl Default for DecoderState {
    fn default() -> Self {
        Self::new()
    }
}

impl DecoderState {
    pub fn new() -> Self {
        DecoderState {
            header_state: HeaderState::default(),
            contexts: [
                FrameProbs::new_defaults(),
                FrameProbs::new_defaults(),
                FrameProbs::new_defaults(),
                FrameProbs::new_defaults(),
            ],
            frames: Default::default(),
            prev_mvs: Vec::new(),
            prev_ref_frames: Vec::new(),
            prev_segment_ids: Vec::new(),
            mvs_working: Vec::new(),
            sub_mvs_working: Vec::new(),
            prev_width: 0,
            prev_height: 0,
            prev_show_frame: false,
            have_prev: false,
        }
    }

    fn stored_from(hdr: &FrameHeader, planes: [Vec<i32>; 3], plane_w: [usize; 3], plane_h: [usize; 3]) -> StoredFrame {
        StoredFrame {
            planes,
            plane_w,
            plane_h,
            width: hdr.frame_width,
            height: hdr.frame_height,
            bit_depth: hdr.bit_depth,
            subsampling_x: hdr.subsampling_x,
            subsampling_y: hdr.subsampling_y,
            color_space: hdr.color_space,
            color_range: hdr.color_range,
        }
    }

    /// Decode one packet (e.g. one IVF frame), splitting VP9 superframes
    /// (Annex B) into their coded frames first. Returns every shown
    /// picture in display order.
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<Decoded>> {
        let mut out = Vec::new();
        for sub in superframe_slices(data)? {
            if let Some(img) = self.decode_frame(sub)? {
                out.push(img);
            }
        }
        Ok(out)
    }

    /// Decode one coded frame (the bytes of a single coded frame, e.g. one
    /// superframe subframe). Returns the displayed picture when this frame
    /// is shown, `None` for a hidden reference frame.
    pub fn decode_frame(&mut self, data: &[u8]) -> Result<Option<Decoded>> {
        let hdr = parse_frame_header(data, &self.header_state)?;
        if hdr.show_existing_frame {
            let slot = hdr.frame_to_show_map_idx as usize;
            return match &self.frames[slot] {
                Some(stored) => Ok(Some(pack(stored))),
                None => Err(Error::Invalid("show_existing_frame with no stored frame")),
            };
        }

        // Header fields allow 65536x65536, which a tiny packet could
        // otherwise turn into gigabytes of buffers (same cap as oc-av1).
        if hdr.frame_width as u64 * hdr.frame_height as u64 > MAX_FRAME_AREA {
            return Err(Error::Unsupported("frames larger than 67 million samples"));
        }

        // UsePrevFrameMvs / segment-map clearing (section 7.2.6): both
        // key off whether the frame dimensions changed since the last
        // compute_image_size invocation.
        let dims_changed = !self.have_prev
            || self.prev_width != hdr.frame_width
            || self.prev_height != hdr.frame_height;
        let use_prev_mvs = self.have_prev
            && !dims_changed
            && self.prev_show_frame
            && !hdr.error_resilient_mode
            && !hdr.frame_is_intra;
        if dims_changed {
            // If the headers fail, the buffers no longer have the size that
            // `prev_width` and `prev_height` say.
            self.have_prev = false;
            let n = hdr.mi_cols as usize * hdr.mi_rows as usize;
            self.prev_segment_ids = vec![0; n];
            self.prev_mvs = vec![[[0, 0]; 2]; n];
            self.prev_ref_frames = vec![[0, 0]; n];
            self.mvs_working = vec![[[0, 0]; 2]; n];
            self.sub_mvs_working = vec![[[[0, 0]; 4]; 2]; n];
        }

        // setup_past_independence + save_probs (sections 7.2, 7.4.1),
        // then load_probs/load_probs2 for this frame's context.
        if hdr.frame_is_intra || hdr.error_resilient_mode {
            let defaults = FrameProbs::new_defaults();
            if hdr.frame_type == FrameType::Key
                || hdr.error_resilient_mode
                || hdr.reset_frame_context == 3
            {
                for ctx in self.contexts.iter_mut() {
                    *ctx = defaults.clone();
                }
            } else if hdr.reset_frame_context == 2 {
                self.contexts[hdr.frame_context_idx_signalled as usize] = defaults;
            }
        }
        let ctx_idx = hdr.frame_context_idx as usize;
        let mut probs = self.contexts[ctx_idx].clone();

        let start = hdr.header_bits / 8;
        let end = start + hdr.header_size_in_bytes as usize;
        if end > data.len() {
            return Err(Error::UnexpectedEof);
        }
        parse_compressed_header(&hdr, &mut probs, &data[start..end])?;

        // If the tiles fail, these buffers are gone, and the next frame has to
        // start with new ones.
        self.have_prev = false;
        let prev_mvs = std::mem::take(&mut self.prev_mvs);
        let prev_ref_frames = std::mem::take(&mut self.prev_ref_frames);
        let prev_segment_ids = std::mem::take(&mut self.prev_segment_ids);
        let mvs_working = std::mem::take(&mut self.mvs_working);
        let sub_mvs_working = std::mem::take(&mut self.sub_mvs_working);
        let (counts, stored, ref_frames, segment_ids);
        let shown;
        {
            let mut td = TileDecoder::new(
                &hdr,
                &mut probs,
                &self.frames,
                self.header_state.ref_width,
                self.header_state.ref_height,
                prev_mvs,
                prev_ref_frames,
                prev_segment_ids,
                mvs_working,
                sub_mvs_working,
                use_prev_mvs,
            );
            td.decode_tiles(&data[end..])?;
            let arrays = LoopFilterArrays {
                skips: &td.skips,
                tx_sizes: &td.tx_sizes,
                mi_sizes: &td.mi_sizes,
                segment_ids: &td.segment_ids,
                y_modes: &td.y_modes,
                ref_frames: &td.ref_frames,
                mi_cols: hdr.mi_cols as usize,
                mi_rows: hdr.mi_rows as usize,
            };
            let mut planes = [
                std::mem::take(&mut td.planes[0]).into_vec(),
                std::mem::take(&mut td.planes[1]).into_vec(),
                std::mem::take(&mut td.planes[2]).into_vec(),
            ];
            apply_loop_filter(&mut planes, td.plane_w, td.plane_h, &hdr, &arrays);
            counts = td.counts.clone();
            self.mvs_working = std::mem::take(&mut td.mvs).into_vec();
            self.sub_mvs_working = std::mem::take(&mut td.sub_mvs).into_vec();
            ref_frames = std::mem::take(&mut td.ref_frames).into_vec();
            segment_ids = std::mem::take(&mut td.segment_ids).into_vec();
            stored = Self::stored_from(&hdr, planes, td.plane_w, td.plane_h);
            shown = hdr.show_frame;
        }

        // refresh_probs (section 6.1.2): load_probs (all tables except
        // tx_probs/skip_prob) from the saved context, adapt_coef_probs,
        // then for inter frames load_probs2 (tx_probs/skip_prob) and
        // adapt_noncoef_probs; finally save_probs if signalled.
        if !hdr.error_resilient_mode && !hdr.frame_parallel_decoding_mode {
            let saved = self.contexts[ctx_idx].clone();
            let mut refreshed = probs.clone();
            refreshed.coef_probs = saved.coef_probs;
            refreshed.partition_probs = saved.partition_probs;
            refreshed.y_mode_probs = saved.y_mode_probs;
            refreshed.uv_mode_probs = saved.uv_mode_probs;
            refreshed.is_inter_prob = saved.is_inter_prob;
            refreshed.comp_mode_prob = saved.comp_mode_prob;
            refreshed.comp_ref_prob = saved.comp_ref_prob;
            refreshed.single_ref_prob = saved.single_ref_prob;
            refreshed.inter_mode_probs = saved.inter_mode_probs;
            refreshed.interp_filter_probs = saved.interp_filter_probs;
            refreshed.mv_joint_probs = saved.mv_joint_probs;
            refreshed.mv_sign_prob = saved.mv_sign_prob;
            refreshed.mv_class_probs = saved.mv_class_probs;
            refreshed.mv_class0_bit_prob = saved.mv_class0_bit_prob;
            refreshed.mv_bits_prob = saved.mv_bits_prob;
            refreshed.mv_class0_fr_probs = saved.mv_class0_fr_probs;
            refreshed.mv_class0_hp_prob = saved.mv_class0_hp_prob;
            refreshed.mv_fr_probs = saved.mv_fr_probs;
            refreshed.mv_hp_prob = saved.mv_hp_prob;
            adapt_coef_probs(
                &mut refreshed,
                &counts,
                hdr.frame_is_intra,
                self.header_state.last_frame_type == FrameType::Key,
            );
            if !hdr.frame_is_intra {
                refreshed.tx_probs_8x8 = saved.tx_probs_8x8;
                refreshed.tx_probs_16x16 = saved.tx_probs_16x16;
                refreshed.tx_probs_32x32 = saved.tx_probs_32x32;
                refreshed.skip_prob = saved.skip_prob;
                adapt_noncoef_probs(&mut refreshed, &counts, &hdr);
            }
            probs = refreshed;
        }
        if hdr.refresh_frame_context {
            self.contexts[ctx_idx] = probs.clone();
        }

        let stored_rc = std::sync::Arc::new(stored);
        for slot in 0..8 {
            if hdr.refresh_frame_flags & (1 << slot) != 0 {
                self.frames[slot] = Some(stored_rc.clone());
            }
        }
        self.prev_mvs = self.mvs_working.clone();
        self.prev_ref_frames = ref_frames;
        self.prev_segment_ids = segment_ids;
        self.header_state.apply(&hdr);
        self.prev_width = hdr.frame_width;
        self.prev_height = hdr.frame_height;
        self.prev_show_frame = hdr.show_frame;
        self.have_prev = true;

        Ok(if shown { Some(pack(&stored_rc)) } else { None })
    }
}

/// Split a packet into coded frames if it carries a superframe index
/// (Annex B, section B.4): the final byte's top three bits are the
/// `0b110` marker, followed by the index trailer
/// `[header][frame_sizes…][header]`; the trailer must start with a byte
/// identical to the final byte.
fn superframe_slices(data: &[u8]) -> Result<Vec<&[u8]>> {
    if data.is_empty() {
        return Ok(vec![data]);
    }
    let last = data[data.len() - 1];
    if last >> 5 != 0b110 {
        return Ok(vec![data]);
    }
    let sz_bytes = ((last >> 3) & 0x3) as usize + 1;
    let num_frames = (last & 0x7) as usize + 1;
    let index_size = 2 + num_frames * sz_bytes;
    if data.len() < index_size {
        return Ok(vec![data]);
    }
    let index_start = data.len() - index_size;
    if data[index_start] != last {
        return Ok(vec![data]);
    }
    let mut sizes = Vec::with_capacity(num_frames);
    let mut off = index_start + 1;
    for _ in 0..num_frames {
        let mut size = 0usize;
        for b in 0..sz_bytes {
            size |= (data[off + b] as usize) << (8 * b);
        }
        sizes.push(size);
        off += sz_bytes;
    }
    if sizes.iter().sum::<usize>() != index_start {
        return Err(Error::Invalid("superframe index sizes do not add up"));
    }
    let mut slices = Vec::with_capacity(num_frames);
    let mut pos = 0usize;
    for size in sizes {
        slices.push(&data[pos..pos + size]);
        pos += size;
    }
    Ok(slices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superframe_split_two_frames() {
        // Two subframes of 3 and 4 bytes, SzBytes=1, NumFrames=2:
        // index = [0xC1][03][04][0xC1].
        let mut data = vec![1u8, 2, 3, 4, 5, 6, 7];
        data.extend_from_slice(&[0xC1, 3, 4, 0xC1]);
        let slices = superframe_slices(&data).unwrap();
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0], &[1u8, 2, 3]);
        assert_eq!(slices[1], &[4u8, 5, 6, 7]);
    }

    #[test]
    fn plain_frame_unchanged() {
        let data = [0x12u8, 0x34, 0x56];
        let slices = superframe_slices(&data).unwrap();
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0], &data);
    }

    #[test]
    fn cyclic_refresh_segmentation_stream_decodes_bit_exact() {
        // segcyc64.ivf: libvpx `-aq-mode cyclic` stream (segmentation
        // with map/temporal updates on inter frames). The expected
        // output is FFmpeg's reference YUV for it, pinned by FNV-1a
        // hash (reference *.yuv files are gitignored repo-wide).
        let ivf = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/segcyc64.ivf"
        ))
        .unwrap();
        assert_eq!(&ivf[0..4], b"DKIF");
        let mut state = DecoderState::new();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut pos = 32usize;
        while pos + 12 <= ivf.len() {
            let size =
                u32::from_le_bytes([ivf[pos], ivf[pos + 1], ivf[pos + 2], ivf[pos + 3]]) as usize;
            pos += 12;
            for img in state.decode_packet(&ivf[pos..pos + size]).unwrap() {
                assert_eq!(img.bit_depth, 8);
                for plane in img.planes.iter() {
                    for &v in plane.iter() {
                        hash ^= v as u64;
                        hash = hash.wrapping_mul(0x100_0000_01b3);
                    }
                }
            }
            pos += size;
        }
        assert_eq!(hash, 0x1042_c370_02f2_9aa3);
    }

    #[test]
    fn segmentation_altq_keyframe_decodes_identically() {
        // seg_kf64.vp9 is kf64.vp9 with segmentation enabled and an
        // absolute ALT_Q feature of delta 0 on segment 0 (all blocks):
        // conforming decoders must produce identical pixels (FFmpeg
        // agrees), exercising the segmentation feature paths.
        let plain = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/kf64.vp9"
        ))
        .unwrap();
        let seg = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/seg_kf64.vp9"
        ))
        .unwrap();
        let mut a = DecoderState::new();
        let mut b = DecoderState::new();
        let img_a = a.decode_frame(&plain).unwrap().expect("shown");
        let img_b = b.decode_frame(&seg).unwrap().expect("shown");
        assert_eq!(img_a.planes, img_b.planes);
    }

    #[test]
    fn rejects_frames_over_the_area_cap() {
        // kf64.vp9 with the 16-bit frame_width/frame_height fields set to
        // 0xffff (65536 each): 4.29 billion samples, far over the cap.
        let mut data = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/kf64.vp9"
        ))
        .unwrap();
        let set_bits = |data: &mut [u8], bit_off: usize, n: usize, value: u32| {
            for i in 0..n {
                let bit = (value >> (n - 1 - i)) & 1;
                let pos = bit_off + i;
                let byte = &mut data[pos / 8];
                let mask = 1 << (7 - (pos % 8));
                if bit != 0 {
                    *byte |= mask;
                } else {
                    *byte &= !mask;
                }
            }
        };
        // Bit 36 is frame_width (after tag 8 bits, sync code 24 bits and
        // color_config 4 bits); bit 52 is frame_height.
        set_bits(&mut data, 36, 16, 0xffff);
        set_bits(&mut data, 52, 16, 0xffff);
        let hdr = parse_frame_header(&data, &HeaderState::default()).unwrap();
        assert_eq!((hdr.frame_width, hdr.frame_height), (65536, 65536));
        let mut state = DecoderState::new();
        assert!(matches!(
            state.decode_frame(&data),
            Err(Error::Unsupported("frames larger than 67 million samples"))
        ));
    }

    #[test]
    fn a_damaged_frame_of_another_size_does_not_leave_its_buffers() {
        let read = |name: &str| {
            std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
        };
        let ivf = read("segcyc64.ivf");
        let mut packets = Vec::new();
        let mut pos = 32;
        while pos + 12 <= ivf.len() {
            let size = u32::from_le_bytes(ivf[pos..pos + 4].try_into().unwrap()) as usize;
            packets.push(&ivf[pos + 12..pos + 12 + size]);
            pos += 12 + size;
        }
        // A key frame of 8x8 samples that ends before its compressed header.
        let mut small = read("kf64.vp9");
        for (bit, value) in (36..68).zip([0u32, 7, 0, 7].iter().flat_map(|v| {
            (0..8).rev().map(move |shift| v >> shift & 1)
        })) {
            small[bit / 8] &= !(0x80 >> (bit % 8));
            small[bit / 8] |= (value as u8) << (7 - bit % 8);
        }
        let hdr = parse_frame_header(&small, &HeaderState::default()).unwrap();
        assert_eq!((hdr.frame_width, hdr.frame_height), (8, 8));
        small.truncate(hdr.header_bits / 8 + 1);

        let mut state = DecoderState::new();
        state.decode_packet(packets[0]).unwrap();
        assert!(matches!(state.decode_frame(&small), Err(Error::UnexpectedEof)));
        // The damaged key frame has reset the probabilities, so this may fail,
        // but not go past the end of a buffer.
        let _ = state.decode_packet(packets[1]);
        // A key frame starts anew.
        let mut fresh = DecoderState::new();
        for packet in packets {
            let (a, b) = (state.decode_packet(packet).unwrap(), fresh.decode_packet(packet).unwrap());
            assert!(a.iter().map(|i| &i.planes).eq(b.iter().map(|i| &i.planes)));
        }
    }
}
