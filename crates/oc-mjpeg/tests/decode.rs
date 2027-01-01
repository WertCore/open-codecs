//! The decoder against the encoder of `tests/support`, which writes the
//! coefficients a test chooses: every data unit must come out with exactly
//! those, in the order and at the place the specification puts it, and
//! every sample must be the reconstruction of its unit. Frames are built
//! here for every layout, restart interval and scan arrangement, so the
//! committed frames need not hold them all.

mod support;

use oc_mjpeg::{decode, reconstruct, Decoder, Error, Picture};
use support::{coded_blocks, encode, pattern, FrameSpec};

const LAYOUTS: [&[(u8, u8)]; 10] = [
    &[(1, 1)],
    &[(1, 1), (1, 1)],
    &[(1, 1), (1, 1), (1, 1)],
    &[(2, 1), (1, 1), (1, 1)],
    &[(1, 2), (1, 1), (1, 1)],
    &[(2, 2), (1, 1), (1, 1)],
    &[(4, 1), (1, 1), (1, 1)],
    &[(1, 4), (1, 1), (1, 1)],
    &[(3, 2), (1, 2), (1, 1)],
    &[(4, 4), (2, 2), (1, 1)],
];

const SIZES: [(u16, u16); 7] = [(8, 8), (16, 16), (17, 9), (1, 48), (48, 1), (33, 17), (65, 40)];

fn planar(picture: &Picture) -> Vec<u8> {
    picture.planes.iter().flat_map(|plane| plane.to_packed()).collect()
}

/// Decodes the frame, keeping every data unit, and checks all of them
/// against what was coded.
fn assert_decodes_what_was_coded(spec: &FrameSpec) -> Picture {
    let data = encode(spec);
    let mut units = Vec::new();
    let picture = Decoder::new()
        .decode_with(&data, |coef, out| {
            units.push(*coef);
            reconstruct(coef, out);
        })
        .unwrap_or_else(|error| panic!("{}x{} {:?}: {error}", spec.width, spec.height, spec.sampling));
    let coded = coded_blocks(spec);
    assert_eq!(units.len(), coded.len(), "{} units for {} coded", units.len(), coded.len());

    let (hmax, vmax) = (
        spec.sampling.iter().map(|s| s.0).max().unwrap() as usize,
        spec.sampling.iter().map(|s| s.1).max().unwrap() as usize,
    );
    let mcus = (
        (spec.width as usize).div_ceil(8 * hmax),
        (spec.height as usize).div_ceil(8 * vmax),
    );
    assert_eq!((picture.width, picture.height), (spec.width as usize, spec.height as usize));
    assert_eq!(picture.sampling, spec.sampling);
    assert_eq!(picture.planes.len(), spec.sampling.len());
    for (index, plane) in picture.planes.iter().enumerate() {
        let (h, v) = (spec.sampling[index].0 as usize, spec.sampling[index].1 as usize);
        // A.1.1: the component is its share of the frame, rounded up; and
        // one line when the frame has one.
        let width = (spec.width as usize * h).div_ceil(hmax);
        let height = if spec.height == 1 { 1 } else { (spec.height as usize * v).div_ceil(vmax) };
        assert_eq!((plane.width(), plane.height()), (width, height), "component {index}");
        // The store holds whole MCUs, or the component's own blocks when
        // those are wider (a component finer than the MCU grid).
        let (own_x, own_y) = (width.div_ceil(8), height.div_ceil(8));
        let stride = 8 * (mcus.0 * h).max(own_x);
        let rows = 8 * (mcus.1 * v).max(own_y);
        assert_eq!((plane.stride(), plane.data().len()), (stride, stride * rows), "component {index}");
    }
    for ((index, x, y, coef), unit) in coded.iter().zip(&units) {
        assert_eq!(unit, coef, "component {index}, block ({x}, {y}): coefficients");
        let plane = &picture.planes[*index];
        let mut samples = [0u8; 64];
        reconstruct(coef, &mut samples);
        for row in 0..8 {
            let at = (y * 8 + row) * plane.stride() + x * 8;
            assert_eq!(&plane.data()[at..at + 8], &samples[row * 8..row * 8 + 8], "component {index}, block ({x}, {y}), row {row}");
        }
    }
    picture
}

#[test]
fn every_layout_and_size_decodes_what_was_coded() {
    let mut seed = 100u64;
    for sampling in LAYOUTS {
        for (width, height) in SIZES {
            seed += 1;
            assert_decodes_what_was_coded(&pattern(width, height, sampling, seed));
        }
    }
}

#[test]
fn the_scan_is_decoded_the_same_whatever_scans_hold_it() {
    let (width, height, sampling) = (33u16, 25u16, &[(2, 2), (1, 1), (1, 1)][..]);
    let one_scan = planar(&assert_decodes_what_was_coded(&pattern(width, height, sampling, 7)));
    for scans in [vec![vec![0], vec![1], vec![2]], vec![vec![0, 1], vec![2]], vec![vec![2], vec![0, 1]], vec![vec![1, 2], vec![0]]] {
        let mut spec = pattern(width, height, sampling, 7);
        spec.scans = scans;
        assert_eq!(planar(&assert_decodes_what_was_coded(&spec)), one_scan, "{:?}", spec.scans);
    }
    // Components in an order of their own in a scan: the scan header
    // names them, and they come in that order.
    let mut spec = pattern(width, height, sampling, 7);
    spec.scans = vec![vec![2, 0, 1]];
    assert_eq!(planar(&assert_decodes_what_was_coded(&spec)), one_scan);
}

#[test]
fn restart_markers_change_nothing_but_the_bit_positions() {
    // 96x64 at 4:2:0 is 6 by 4 MCUs.
    let (width, height, sampling) = (96u16, 64u16, &[(2, 2), (1, 1), (1, 1)][..]);
    let plain = planar(&assert_decodes_what_was_coded(&pattern(width, height, sampling, 11)));
    let mcus = 6 * 4;
    for interval in [1u16, 2, 3, 4, 5, 7, 8, 12, 16, 23, 24, 25, 1000] {
        let mut spec = pattern(width, height, sampling, 11);
        spec.restart_interval = interval;
        let data = encode(&spec);
        let markers: Vec<u8> = data
            .windows(2)
            .filter(|pair| pair[0] == 0xFF && (0xD0..=0xD7).contains(&pair[1]))
            .map(|pair| pair[1] & 7)
            .collect();
        // One after every interval but the last, which the frame ends.
        let expected = if interval as usize >= mcus { 0 } else { (mcus - 1) / interval as usize };
        assert_eq!(markers.len(), expected, "interval {interval}");
        // D.2: the markers count 0 to 7 and start again.
        assert!(markers.iter().enumerate().all(|(n, &marker)| marker == (n % 8) as u8), "interval {interval}");
        assert_eq!(planar(&decode(&data).unwrap()), plain, "interval {interval}");
    }
    // Non-interleaved scans count restart intervals in data units.
    let mut spec = pattern(width, height, sampling, 11);
    spec.restart_interval = 5;
    spec.scans = vec![vec![0], vec![1], vec![2]];
    assert_eq!(planar(&decode(&encode(&spec)).unwrap()), plain);
}

#[test]
fn restart_markers_out_of_sequence_or_missing_are_errors() {
    let mut spec = pattern(96, 64, &[(2, 2), (1, 1), (1, 1)], 11);
    spec.restart_interval = 4;
    let data = encode(&spec);
    decode(&data).unwrap();

    let nth = |data: &[u8], marker: u8, n: usize| {
        data.windows(2)
            .enumerate()
            .filter(|(_, pair)| *pair == [0xFF, marker])
            .map(|(at, _)| at)
            .nth(n)
            .unwrap()
    };
    // RST2 where RST1 was looked for.
    let mut wrong = data.clone();
    wrong[nth(&data, 0xD1, 0) + 1] = 0xD2;
    assert_eq!(decode(&wrong), Err(Error::Malformed("restart marker out of sequence")));
    // The first marker gone: RST1 is then first, and RST0 was looked for.
    let at = nth(&data, 0xD0, 0);
    let mut missing = data[..at].to_vec();
    missing.extend_from_slice(&data[at + 2..]);
    assert_eq!(decode(&missing), Err(Error::Malformed("restart marker out of sequence")));
    // The data ends before the first marker.
    let mut cut = data[..at].to_vec();
    cut.extend([0xFF, 0xD9]);
    assert_eq!(decode(&cut), Err(Error::Truncated("restart marker")));
    // The last marker cut in half: the data ends where a restart marker
    // was due.
    let at = nth(&data, 0xD4, 0);
    assert_eq!(decode(&data[..at + 1]), Err(Error::Truncated("restart marker")));
}

#[test]
fn tables_in_force_serve_the_frames_after() {
    let whole = encode(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 20));
    let frame_at = whole.windows(2).position(|pair| pair == [0xFF, 0xC0]).unwrap();
    let mut abbreviated = vec![0xFF, 0xD8];
    abbreviated.extend_from_slice(&whole[frame_at..]);
    let mut tables = whole[..frame_at].to_vec();
    tables.extend([0xFF, 0xD9]);

    // A decoder that has seen the tables decodes the abbreviated frame;
    // one that has not cannot. (The frame still states its Huffman
    // tables, which the encoder writes after the frame header.)
    assert!(!abbreviated.windows(2).any(|pair| pair == [0xFF, 0xDB]));
    assert_eq!(
        decode(&abbreviated),
        Err(Error::Malformed("component uses a quantization table that is not defined"))
    );
    let mut decoder = Decoder::new();
    decoder.decode(&whole).unwrap();
    let later = decoder.decode(&abbreviated).unwrap();
    assert_eq!(planar(&later), planar(&decode(&whole).unwrap()));
    // And so does the copy `prepare` hands out, on its own.
    let mut decoder = Decoder::new();
    assert!(decoder.prepare(&tables).unwrap().is_none());
    let mut prepared = decoder.prepare(&abbreviated).unwrap().expect("a frame");
    assert_eq!(planar(&prepared.decode(&abbreviated).unwrap()), planar(&later));
    // The stream of tables and frame, in one piece.
    let mut stream = tables.clone();
    stream.extend_from_slice(&abbreviated);
    let mut decoder = Decoder::new();
    let frames = oc_mjpeg::split_frames(&stream);
    assert_eq!(frames.len(), 2);
    assert!(decoder.decode(frames[0]).unwrap_err().to_string().contains("frame header"));
    assert_eq!(planar(&decoder.decode(frames[1]).unwrap()), planar(&later));
    // A table stated after the frame header, before the scan that names it,
    // serves that scan. The frame header only selects the table (B.2.2);
    // it is the scan that needs it, and libjpeg and FFmpeg read it there
    // too.
    let mut late = whole.clone();
    let mut quant_tables = Vec::new();
    while let Some(dqt) = late.windows(2).position(|pair| pair == [0xFF, 0xDB]) {
        let dqt_end = dqt + 2 + u16::from_be_bytes([late[dqt + 2], late[dqt + 3]]) as usize;
        quant_tables.extend_from_slice(&late[dqt..dqt_end]);
        late.drain(dqt..dqt_end);
    }
    assert!(!quant_tables.is_empty());
    let scan = late.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    late.splice(scan..scan, quant_tables);
    assert_eq!(planar(&decode(&late).unwrap()), planar(&decode(&whole).unwrap()));
}

#[test]
fn the_transform_can_be_substituted() {
    let data = encode(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 30));
    let mut units = 0usize;
    let picture = Decoder::new()
        .decode_with(&data, |coef, out| {
            units += 1;
            assert_eq!(coef.len(), 64);
            out.fill(7);
        })
        .unwrap();
    // One MCU: four luma units and one of each chroma component.
    assert_eq!(units, 6);
    for plane in &picture.planes {
        assert!(plane.data().iter().all(|&sample| sample == 7));
    }
    // The coefficients are the dequantized ones, in the scan's order.
    let mut seen = Vec::new();
    Decoder::new()
        .decode_with(&data, |coef, _| seen.push(*coef))
        .unwrap();
    let coded: Vec<[i32; 64]> = coded_blocks(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 30))
        .into_iter()
        .map(|(_, _, _, coef)| coef)
        .collect();
    assert_eq!(seen, coded);
}

#[test]
fn damaged_entropy_data_fails_by_name() {
    let data = encode(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 40));
    let scan = data.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    let entropy = scan + 2 + u16::from_be_bytes([data[scan + 2], data[scan + 3]]) as usize;
    // Cut in the middle of the entropy-coded data.
    assert_eq!(decode(&data[..entropy + 20]), Err(Error::Truncated("entropy-coded segment")));
    // A marker where bits were looked for: nothing to read.
    let mut marker = data.clone();
    marker[entropy] = 0xFF;
    marker[entropy + 1] = 0x00;
    marker[entropy + 2] = 0xFF;
    marker[entropy + 3] = 0xD9;
    assert_eq!(decode(&marker), Err(Error::Truncated("entropy-coded segment")));
    // Bits no code starts with: the luma DC table has no code of nine ones.
    let mut ones = data.clone();
    for (n, byte) in ones[entropy..entropy + 8].iter_mut().enumerate() {
        *byte = if n % 2 == 0 { 0xFF } else { 0 };
    }
    assert_eq!(decode(&ones), Err(Error::Malformed("invalid Huffman code")));
}

#[test]
fn tables_a_frame_names_but_does_not_have_are_malformed() {
    let data = encode(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 50));
    let frame = data.windows(2).position(|pair| pair == [0xFF, 0xC0]).unwrap();
    // The quantization table selector of the first component, the
    // thirteenth byte of the segment from its marker.
    let mut quant = data.clone();
    quant[frame + 12] = 3;
    assert_eq!(decode(&quant), Err(Error::Malformed("component uses a quantization table that is not defined")));
    // The Huffman table selectors in the scan header.
    let scan = data.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    // (Numbers 0 and 1 have the typical tables without any DHT.)
    let mut dc = data.clone();
    dc[scan + 6] = 0x30;
    assert_eq!(decode(&dc), Err(Error::Malformed("scan uses a DC Huffman table that is not defined")));
    let mut ac = data.clone();
    ac[scan + 6] = 0x03;
    assert_eq!(decode(&ac), Err(Error::Malformed("scan uses an AC Huffman table that is not defined")));
}

#[test]
fn a_stream_splits_into_its_frames_wherever_the_markers_are() {
    let one = encode(&pattern(8, 8, &[(1, 1)], 60));
    let two = encode(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 61));
    let mut stream = vec![0x00, 0xFF, 0x00, 0xEE];
    stream.extend_from_slice(&one);
    stream.extend_from_slice(&[0x00, 0x00]);
    stream.extend_from_slice(&two);
    stream.extend_from_slice(&one);
    let frames = oc_mjpeg::split_frames(&stream);
    assert_eq!(frames.len(), 3);
    // What follows a frame's end of image marker stays with it.
    assert_eq!(frames[0].len(), one.len() + 2);
    assert_eq!(&frames[1][..two.len()], &two[..]);
    assert_eq!(frames[2], &one[..]);
    assert_eq!(oc_mjpeg::frame_start(&stream), Some(4));
    assert_eq!(oc_mjpeg::frame_start(&[0xFF, 0xD9, 0xFF, 0x00]), None);
    // No start of image can hide in entropy-coded data: every FF there is
    // followed by a zero or a restart marker (B.1.1.5). A frame that
    // ended without its marker is closed by the next one's.
    let mut decoder = Decoder::new();
    assert_eq!(decoder.decode(frames[1]).unwrap().width, 16);
    // Two frames in one unit: the first.
    assert_eq!(decode(&stream[4..]).unwrap().width, 8);
}
