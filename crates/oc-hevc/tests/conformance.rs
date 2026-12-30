//! Regression clips for rules that are easy to get wrong.
//!
//! The clips were encoded with x265 from synthetic sources. Each expected
//! value is the hash of FFmpeg's decode.
//! `tests/hevc_conformance.ps1` covers far more with the JCT-VC streams.

use oc_hevc::picture::Picture;
use oc_hevc::Decoder;

/// FNV-1a over the visible samples of every picture, in output order.
fn hash(pictures: &[Picture]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for pic in pictures {
        for c in 0..3 {
            let plane = pic.plane(c);
            let width = pic.visible_width >> pic.shift_x(c);
            let height = pic.visible_height >> pic.shift_y(c);
            for row in plane.data.chunks(plane.width).take(height) {
                for &sample in &row[..width] {
                    hash = (hash ^ sample as u64).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    hash
}

fn check(name: &str, pictures: usize, expected: u64) {
    let path = format!("{}/tests/data/{name}.265", env!("CARGO_MANIFEST_DIR"));
    let stream = std::fs::read(path).unwrap();
    for threads in [1, 4] {
        let decoded = Decoder::with_threads(threads).decode_annex_b(&stream).unwrap();
        let hash = hash(&decoded);
        assert_eq!((decoded.len(), hash), (pictures, expected), "{name}, {threads} threads: {hash:#x}");
    }
}

/// Strong intra smoothing is for luma only, also in 4:4:4 (8.4.4.2.3).
#[test]
fn smooth_444_chroma() {
    check("intra_444_smooth", 2, 0xd5e7_f0e8_6dee_96d3);
}

/// 32x32 inter blocks use the matrix with matrixId 3 (Table 7-4).
#[test]
fn scaling_list_of_32x32_inter_blocks() {
    check("scaling_32x32_inter", 12, 0x0572_7613_ceac_456d);
}

/// Entry points count from the first row of the slice, not of the picture,
/// and each slice has its own reference lists and filter parameters.
#[test]
fn wavefront_rows_in_several_slices() {
    check("wpp_slices", 8, 0x26c3_22f6_c2fb_3680);
}

/// Inter samples are unavailable for intra prediction (8.4.4.2.2).
#[test]
fn constrained_intra_prediction() {
    check("constrained_intra", 8, 0xc0ee_29ba_26d3_ad77);
}

/// Leading pictures of the first random access point refer to pictures that
/// are not in the stream, and are neither decoded nor output (8.3.3).
#[test]
fn leading_pictures_after_a_random_access() {
    check("cra_start", 4, 0x3e0d_4040_e2bd_781a);
}

#[test]
fn temporal_sub_layers() {
    check("temporal_layers", 8, 0x2eb1_ebe2_5eea_1125);
}

/// Every quarter of an NxN unit keeps its mode below the first split.
#[test]
fn intra_modes_of_deep_transform_trees() {
    check("min_cu16", 3, 0x29c9_6285_d237_b318);
}

/// Decodes as far as possible: the pictures and the number of errors.
fn decode_damaged(stream: &[u8], threads: usize) -> (Vec<Picture>, usize) {
    let mut decoder = Decoder::with_threads(threads);
    let (mut pictures, mut errors) = (Vec::new(), 0);
    let mut take = |result: oc_hevc::Result<Picture>| match result {
        Ok(picture) => pictures.push(picture),
        Err(_) => errors += 1,
    };
    for nal in oc_hevc::nal::split_annex_b(stream) {
        if let Some(result) = decoder.decode_nal(nal).transpose() {
            take(result);
        }
    }
    decoder.flush().into_iter().for_each(&mut take);
    (pictures, errors)
}

/// A stream can end inside a picture, or lose a slice in the middle. That is
/// an error, never a wait for rows that will not come, and the pictures that
/// survive do not depend on the number of threads.
#[test]
fn missing_slices_are_errors_with_any_number_of_threads() {
    let path = format!("{}/tests/data/wpp_slices.265", env!("CARGO_MANIFEST_DIR"));
    let stream = std::fs::read(path).unwrap();
    let nals = oc_hevc::nal::split_annex_b(&stream);
    let slices: Vec<usize> = (0..nals.len()).filter(|&i| nals[i][0] >> 1 < 32).collect();
    for lost in [slices[1], slices[4], slices[5], slices[slices.len() - 1]] {
        let damaged: Vec<u8> = (0..nals.len())
            .filter(|&i| i != lost)
            .flat_map(|i| [&[0, 0, 0, 1], nals[i]].concat())
            .collect();
        let (pictures, errors) = decode_damaged(&damaged, 1);
        assert!(errors > 0, "NAL {lost} is missing");
        for threads in [2, 5] {
            let (others, more) = decode_damaged(&damaged, threads);
            assert!(more > 0);
            assert_eq!(
                (others.len(), hash(&others)),
                (pictures.len(), hash(&pictures)),
                "NAL {lost} missing, {threads} threads"
            );
        }
    }
}

/// The bits of `data` from `from` to `to`.
fn bits(data: &[u8], from: usize, to: usize) -> Vec<bool> {
    (from..to).map(|i| data[i / 8] >> (7 - i % 8) & 1 != 0).collect()
}

fn bytes(bits: &[bool]) -> Vec<u8> {
    bits.chunks(8).map(|byte| (0..8).fold(0, |v, i| v << 1 | *byte.get(i).unwrap_or(&false) as u8)).collect()
}

/// Rewrites a stream so that its pictures have a pic_output_flag of zero.
fn hide_pictures(stream: &[u8]) -> Vec<u8> {
    use oc_hevc::bitreader::{ebsp_to_rbsp, rbsp_to_ebsp, BitReader};
    use oc_hevc::param::{Pps, Sps};
    let (mut sps, mut pps) = (Sps::default(), Pps::default());
    let mut out = Vec::new();
    for nal in oc_hevc::nal::split_annex_b(stream) {
        let mut rbsp = ebsp_to_rbsp(nal);
        let nal_type = nal[0] >> 1;
        match nal_type {
            33 => sps = Sps::parse_nal(nal).unwrap(),
            34 => {
                pps = Pps::parse_nal(nal).unwrap();
                // Two ids of zero and one flag come before
                // output_flag_present_flag.
                assert_eq!((pps.id, pps.sps_id), (0, 0));
                rbsp[2] |= 0x10;
            }
            0..=31 => {
                let ctbs = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
                let header = oc_hevc::slice_header::SliceHeader::parse(nal, &sps, &pps, ctbs).unwrap();
                let mut r = BitReader::new(&rbsp);
                r.skip(16).unwrap();
                let first = r.flag().unwrap();
                if nal_type >= 16 {
                    r.bit().unwrap();
                }
                r.ue().unwrap();
                if !first {
                    r.skip(u32::BITS - (ctbs - 1).leading_zeros()).unwrap();
                }
                r.ue().unwrap(); // slice_type, which pic_output_flag follows
                let end = header.header_byte_offset * 8;
                let mut new = bits(&rbsp, 0, r.bit_pos());
                new.push(false);
                // Without the old alignment: a one and the zeros after it.
                new.extend(bits(&rbsp, r.bit_pos(), end));
                while new.pop() == Some(false) {}
                new.push(true);
                let mut changed = bytes(&new);
                changed.extend(&rbsp[header.header_byte_offset..]);
                rbsp = changed;
            }
            _ => {}
        }
        out.extend([0, 0, 0, 1]);
        out.extend(rbsp_to_ebsp(&rbsp));
    }
    out
}

/// Pictures that are not output are decoded all the same. Nobody may wait for
/// one while its slices are still arriving.
#[test]
fn hidden_pictures_of_several_slices() {
    let path = format!("{}/tests/data/wpp_slices.265", env!("CARGO_MANIFEST_DIR"));
    let hidden = hide_pictures(&std::fs::read(path).unwrap());
    for threads in [1, 3] {
        let (pictures, errors) = decode_damaged(&hidden, threads);
        assert_eq!((pictures.len(), errors), (0, 0), "{threads} threads");
    }
}

/// `decode_frame` lends the samples that `decode_nal` copies.
#[test]
fn frames_have_the_samples_of_the_pictures() {
    let directory = format!("{}/tests/data", env!("CARGO_MANIFEST_DIR"));
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let stream = std::fs::read(&path).unwrap();
        for threads in [1, 4] {
            let mut pictures = Decoder::with_threads(threads)
                .decode_annex_b(&stream)
                .unwrap()
                .into_iter();
            let mut compare = |frame: oc_hevc::DecodedFrame| {
                let picture = pictures.next().expect("as many pictures as frames");
                let [left, top, width, height] = frame.window();
                assert_eq!((frame.poc(), width), (picture.poc, picture.visible_width));
                assert_eq!(height, picture.visible_height);
                for c in 0..3 {
                    let (sx, sy) = (picture.shift_x(c), picture.shift_y(c));
                    let plane = picture.plane(c);
                    let stride = frame.plane_size(c).0;
                    for y in 0..height >> sy {
                        let from = ((top >> sy) + y) * stride + (left >> sx);
                        let row: Vec<u16> = match frame.samples(c) {
                            oc_hevc::Stored::Bytes(s) => {
                                s[from..][..width >> sx].iter().map(|&v| v.into()).collect()
                            }
                            oc_hevc::Stored::Words(s) => s[from..][..width >> sx].to_vec(),
                        };
                        assert_eq!(row, plane.data[y * plane.width..][..width >> sx], "{path:?}");
                    }
                }
            };
            let mut decoder = Decoder::with_threads(threads);
            for nal in oc_hevc::nal::split_annex_b(&stream) {
                if let Some(frame) = decoder.decode_frame(nal).unwrap() {
                    compare(frame);
                }
            }
            let mut rest = decoder.flush();
            while let Some(frame) = rest.next_frame() {
                compare(frame.unwrap());
            }
            assert!(pictures.next().is_none());
        }
    }
}
