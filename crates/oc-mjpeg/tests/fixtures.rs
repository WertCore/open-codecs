//! The committed frames: what the decoder makes of each, against what it
//! made when they were committed (golden), against what FFmpeg's decoder
//! makes of them (oracle), and against the sum of the specification.

mod support;

use oc_mjpeg::{decode, probe, Decoder, Error, Process};
use std::path::PathBuf;

fn fixture(dir: &str, name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join(dir).join(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

/// Every frame of `tests/data`: the registry decodes all of them.
const DATA: [&str; 16] = [
    "adobe",
    "avi1",
    "avi1_field",
    "extended",
    "gray16",
    "no_tables",
    "padded_no_eoi",
    "restart",
    "restart_without_markers",
    "sampling440",
    "scans",
    "still32",
    "still33x17",
    "still444",
    "stillk",
    "thumbnail",
];

/// The frames FFmpeg coded, for the record.
const FFMPEG_CODED: [&str; 4] = ["still32", "still33x17", "still444", "stillk"];

fn planar(picture: &oc_mjpeg::Picture) -> Vec<u8> {
    picture.planes.iter().flat_map(|plane| plane.to_packed()).collect()
}

#[test]
fn every_frame_decodes_to_what_it_did_when_committed() {
    for name in DATA {
        let picture = decode(&fixture("data", &format!("{name}.jpg"))).unwrap();
        assert_eq!(planar(&picture), fixture("golden", &format!("{name}.yuv")), "{name}");
    }
}

#[test]
fn every_sample_is_within_one_of_ffmpeg_s() {
    // The inverse DCT is the sum of T.81 A.3.3 rounded to nearest, halves
    // up. FFmpeg's integer approximation of the sum lands one off on about
    // one sample in a hundred of a coded picture, and rounds a sum that is
    // exactly on a half down, which the generator's flat blocks produce by
    // the dozen. Nothing else may differ: a layout or entropy decoding
    // difference would be larger than one.
    let mut differing = 0;
    for name in DATA {
        let (golden, oracle) = (fixture("golden", &format!("{name}.yuv")), fixture("oracle", &format!("{name}.yuv")));
        assert_eq!(golden.len(), oracle.len(), "{name}");
        for (ours, theirs) in golden.iter().zip(&oracle) {
            differing += usize::from(ours != theirs);
            assert!(ours.abs_diff(*theirs) <= 1, "{name}: {ours} vs {theirs}");
        }
    }
    assert!(differing > 0, "FFmpeg's transform would be ours");
}

#[test]
fn every_sample_is_the_rounded_sum_of_the_specification() {
    let mut undecided = 0;
    for name in DATA {
        let (checked, ties, mismatched) =
            support::against_written_sum(&fixture("data", &format!("{name}.jpg"))).unwrap();
        assert!(checked > 0, "{name}");
        assert_eq!(mismatched, 0, "{name}");
        undecided += ties;
    }
    // The frames written by the generator have blocks whose sum is
    // exactly on a half; the double precision sum cannot decide those,
    // and the crate decides them exactly.
    assert!(undecided > 0, "no exact tie among the committed frames");
}

#[test]
fn the_frames_ffmpeg_coded_were_coded_by_ffmpeg() {
    // A guard for the oracle outputs: each carries FFmpeg's comment.
    for name in FFMPEG_CODED {
        let data = fixture("data", &format!("{name}.jpg"));
        assert!(data.windows(4).any(|window| window == b"Lavc"), "{name}");
    }
}

#[test]
fn the_headers_come_out_of_a_probe() {
    let info = probe(&fixture("data", "restart.jpg")).unwrap();
    assert_eq!(
        (info.process, info.precision, info.width, info.height),
        (Process::Baseline, 8, 40, 24)
    );
    assert_eq!(info.sampling, [(2, 2), (1, 1), (1, 1)]);
    assert_eq!(info.restart_interval, 2);
    assert_eq!(info.jfif.map(|jfif| (jfif.version, jfif.units)), Some(((1, 1), 0)));
    assert_eq!((info.avi1, info.adobe_transform), (None, None));
    // DRI without a marker to show for it is still a restart interval.
    assert_eq!(probe(&fixture("data", "restart_without_markers.jpg")).unwrap().restart_interval, 7);

    let info = probe(&fixture("data", "gray16.jpg")).unwrap();
    assert_eq!((info.width, info.height, info.sampling.as_slice()), (16, 16, &[(1, 1)][..]));

    let info = probe(&fixture("data", "extended.jpg")).unwrap();
    assert_eq!(info.process, Process::ExtendedSequential);
    assert_eq!(info.jfif, None);

    let info = probe(&fixture("data", "sampling440.jpg")).unwrap();
    assert_eq!(info.sampling, [(1, 2), (1, 1), (1, 1)]);

    let info = probe(&fixture("data", "avi1.jpg")).unwrap();
    let avi1 = info.avi1.expect("an AVI1 segment");
    assert_eq!((avi1.field, avi1.field_size), (oc_mjpeg::Field::Frame, None));
    assert_eq!(info.jfif, None);
    let data = fixture("data", "avi1_field.jpg");
    let avi1 = probe(&data).unwrap().avi1.expect("an AVI1 segment");
    let size = data.len() as u32;
    assert_eq!((avi1.field, avi1.field_size), (oc_mjpeg::Field::Odd, Some((size, size))));

    let info = probe(&fixture("data", "adobe.jpg")).unwrap();
    assert_eq!(info.adobe_transform, Some(1));
    // A probe does not need the samples: the scan may be cut short.
    let data = fixture("data", "still32.jpg");
    let scan = data.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    assert_eq!(probe(&data[..scan + 20]).unwrap().width, 32);
}

#[test]
fn the_application_segments_do_not_move_samples() {
    // The AVI1 segment of a field with its sizes, written over the frame
    // that has the bare one: the samples are the same.
    let plain = fixture("data", "avi1.jpg");
    let avi1 = plain.windows(4).position(|window| window == b"AVI1").unwrap();
    let end = avi1 - 4 + 2 + u16::from_be_bytes([plain[avi1 - 2], plain[avi1 - 1]]) as usize;
    let mut field = plain[..avi1 - 4].to_vec();
    field.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10, b'A', b'V', b'I', b'1', 2, 0]);
    field.extend_from_slice(&256u32.to_be_bytes());
    field.extend_from_slice(&4u32.to_be_bytes());
    field.extend_from_slice(&plain[end..]);
    assert_eq!(field.len(), plain.len() + 9);
    let (one, two) = (decode(&plain).unwrap(), decode(&field).unwrap());
    assert_eq!(planar(&one), planar(&two));
    assert_eq!(
        probe(&field).unwrap().avi1.map(|a| (a.field, a.field_size)),
        Some((oc_mjpeg::Field::Even, Some((256, 4))))
    );
    // The Adobe segment with the transform of YCbCr changes nothing either.
    let bare = decode(&fixture("data", "avi1_field.jpg")).unwrap();
    let adobe = decode(&fixture("data", "adobe.jpg")).unwrap();
    assert_eq!((bare.adobe_transform, adobe.adobe_transform), (None, Some(1)));
    assert_eq!(planar(&bare), fixture("golden", "avi1_field.yuv"));
}

#[test]
fn the_picture_states_its_header() {
    let picture = decode(&fixture("data", "still32.jpg")).unwrap();
    assert_eq!((picture.width, picture.height), (32, 32));
    assert_eq!(picture.sampling, [(2, 2), (1, 1), (1, 1)]);
    assert_eq!(picture.planes.len(), 3);
    assert_eq!((picture.planes[1].width(), picture.planes[1].height()), (16, 16));
    // The store is padded to whole blocks: 16 lines of 16 in 16.
    assert_eq!((picture.planes[1].stride(), picture.planes[1].data().len()), (16, 256));
    assert!(!picture.is_monochrome());
    assert_eq!(picture.plane(3), None);
    let grey = decode(&fixture("data", "gray16.jpg")).unwrap();
    assert!(grey.is_monochrome());
    assert_eq!(grey.planes.len(), 1);

    // Odd sizes: every component is its share, rounded up (T.81 A.1.1).
    let odd = decode(&fixture("data", "still33x17.jpg")).unwrap();
    assert_eq!((odd.width, odd.height), (33, 17));
    assert_eq!(odd.sampling, [(2, 2), (1, 2), (1, 2)]);
    assert_eq!((odd.planes[1].width(), odd.planes[1].height()), (17, 17));
    // 17 lines of 33 in a store 40 wide and 24 high.
    // 33 lines of 33 in a store three MCUs wide and two high.
    assert_eq!((odd.planes[0].stride(), odd.planes[0].data().len()), (48, 32 * 48));
    assert_eq!((odd.planes[1].stride(), odd.planes[1].data().len()), (24, 32 * 24));
}

#[test]
fn an_image_in_an_exif_segment_is_not_the_frame() {
    let data = fixture("data", "thumbnail.jpg");
    let images = (0..data.len() - 1).filter(|&at| data[at..at + 2] == [0xFF, 0xD8]).count();
    assert_eq!((images, oc_mjpeg::split_frames(&data).len()), (2, 1));
    assert_eq!(probe(&data).unwrap().width, 40);
}

#[test]
fn padding_before_and_a_missing_end_of_image_are_fine() {
    let data = fixture("data", "padded_no_eoi.jpg");
    assert_eq!(&data[..4], &[0; 4]);
    assert!(!data.ends_with(&[0xFF, 0xD9]));
    let picture = decode(&data).unwrap();
    assert_eq!(planar(&picture), fixture("golden", "padded_no_eoi.yuv"));
    // What follows the end of image marker is the next frame's business.
    let mut followed = fixture("data", "still32.jpg");
    followed.extend_from_slice(&[0xEE; 8]);
    assert_eq!(planar(&decode(&followed).unwrap()), planar(&decode(&fixture("data", "still32.jpg")).unwrap()));
}

#[test]
fn refused_frames_are_refused_by_name() {
    let refused: [(&str, &str); 11] = [
        ("progressive", "progressive JPEG (SOF2)"),
        ("arithmetic", "arithmetic coding (SOF9 to SOF11)"),
        ("lossless", "lossless JPEG (SOF3)"),
        ("differential", "differential sequential, progressive or lossless JPEG (SOF5 to SOF7)"),
        ("arithmetic_lossless", "arithmetic coding (SOF9 to SOF11)"),
        ("12bit", "12-bit sample precision"),
        ("cmyk", "four-component (CMYK or YCCK) frames"),
        ("jpegls", "JPEG-LS (SOF55)"),
        ("height_by_dnl", "frames whose height is defined after the scan (DNL)"),
        ("16bit_quant", "16-bit quantization table values"),
        ("rgb_adobe", "RGB JPEG (Adobe transform 0)"),
    ];
    for (name, feature) in refused {
        let data = fixture("rejected", &format!("{name}.jpg"));
        assert_eq!(
            decode(&data),
            Err(Error::Unsupported(feature)),
            "{name}: {}",
            decode(&data).unwrap_err()
        );
        // Said before any sample was decoded: a probe refuses too.
        assert_eq!(probe(&data), Err(Error::Unsupported(feature)), "{name}");
        assert_eq!(
            decode(&data).unwrap_err().to_string(),
            format!("unsupported JPEG feature: {feature}")
        );
    }
    // The transform of YCCK on three components contradicts itself: YCCK
    // is four. That is a damaged header, not a feature.
    assert_eq!(
        decode(&fixture("rejected", "ycck_three_components.jpg")),
        Err(Error::Malformed("Adobe YCCK transform on three components"))
    );
    assert_eq!(decode(&[1, 2, 3]).unwrap_err().to_string(), "not a JPEG frame");
}

#[test]
fn samplings_the_registry_cannot_name_still_decode() {
    // 4:1:1, 4:4:0 and the rest are JPEG; it is oc-media's `Chroma` that
    // has no word for them, and the registry says so there.
    for (name, sampling, chroma) in [
        ("sampling411", [(4, 1), (1, 1), (1, 1)], (12usize, 16usize)),
        ("sampling4x4", [(4, 4), (1, 1), (1, 1)], (8, 8)),
        ("sampling3x2", [(3, 2), (1, 1), (1, 1)], (11, 9)),
    ] {
        let picture = decode(&fixture("exotic", &format!("{name}.jpg"))).unwrap();
        assert_eq!(picture.sampling, sampling, "{name}");
        assert_eq!((picture.planes[1].width(), picture.planes[1].height()), chroma, "{name}");
    }
    let two = decode(&fixture("exotic", "twocomponents.jpg")).unwrap();
    assert_eq!(two.planes.len(), 2);
    assert_eq!((two.planes[1].width(), two.planes[1].height()), (8, 8));
}

#[test]
fn tables_stated_once_serve_the_frames_after_them() {
    let tables = fixture("exotic", "tables.jpg");
    let frame = fixture("exotic", "abbreviated.jpg");
    let mut decoder = Decoder::new();
    assert!(decoder.prepare(&tables).unwrap().is_none());
    let picture = decoder.decode(&frame).unwrap();
    assert_eq!(planar(&picture), fixture("golden", "abbreviated.yuv"));
    // Without the tables, the frame names some it does not have.
    assert_eq!(
        decode(&frame),
        Err(Error::Malformed("component uses a quantization table that is not defined"))
    );
    // The tables outlive a frame: a second abbreviated frame decodes too.
    assert_eq!(planar(&decoder.decode(&frame).unwrap()), planar(&picture));
    // A stream of the two splits into its frames.
    let mut stream = tables.clone();
    stream.extend_from_slice(&frame);
    let frames = oc_mjpeg::split_frames(&stream);
    assert_eq!(frames, [&tables[..], &frame[..]]);
    // Tables alone are no frame.
    assert_eq!(
        decode(&tables),
        Err(Error::Malformed("data ends before a frame header"))
    );
}

#[test]
fn a_frame_that_ends_early_says_where() {
    let data = fixture("data", "still32.jpg");
    // Past the scan header, in the entropy-coded data.
    let scan = data.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    let cut = &data[..scan + 40 + 100];
    assert_eq!(decode(cut), Err(Error::Truncated("entropy-coded segment")));
    // In the scan header itself: a segment cut off.
    assert_eq!(decode(&data[..scan + 6]), Err(Error::Truncated("segment")));
    // In a segment: the frame header says how long it is, and the data
    // ends first.
    let frame = data.windows(2).position(|pair| pair == [0xFF, 0xC0]).unwrap();
    assert_eq!(decode(&data[..frame + 3]), Err(Error::Truncated("segment length")));
    for cut in [frame + 9, frame + 16] {
        assert_eq!(decode(&data[..cut]), Err(Error::Truncated("segment")), "cut at {cut}");
    }
    // A marker cut off.
    assert_eq!(decode(&data[..frame + 1]), Err(Error::Truncated("marker")));
    // That of the end of image: nothing is missing.
    decode(&data[..data.len() - 1]).unwrap();
    // The scan decodes, but no end of image and nothing after: fine.
    decode(&data[..data.len() - 2]).unwrap();
    // A scan that should have two more components, but no second scan
    // comes: the frame ends before every component was decoded.
    let scans = fixture("data", "scans.jpg");
    let first_scan = scans.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    let mut first_scan_only = scans[..first_scan].to_vec();
    first_scan_only.extend_from_slice(&scans[first_scan..first_scan + 12]);
    // The entropy-coded data of the first scan, up to its end of image.
    let eoi = scans.len() - 2;
    first_scan_only.extend_from_slice(&scans[first_scan + 12..eoi]);
    first_scan_only.extend([0xFF, 0xD9]);
    let second_scan = scans[first_scan + 12..]
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .map(|at| at + first_scan + 12)
        .unwrap();
    assert!(second_scan < eoi);
    assert_eq!(
        decode(&first_scan_only[..second_scan]),
        Err(Error::Truncated("frame ended before every component was decoded"))
    );
}

#[test]
fn a_second_scan_of_a_component_changes_nothing() {
    // The scan again after the frame is whole, cut off: what is there stays.
    let data = fixture("data", "still32.jpg");
    let scan = data.windows(2).position(|pair| pair == [0xFF, 0xDA]).unwrap();
    let again = [&data[..data.len() - 2], &data[scan..data.len() - 60]].concat();
    let mut tolerant = Decoder::new();
    tolerant.tolerate_damage(true);
    for picture in [decode(&again), tolerant.decode(&again)] {
        assert_eq!(planar(&picture.unwrap()), fixture("golden", "still32.yuv"));
    }
}
