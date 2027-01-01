//! Writes the JPEG frames the tests need and FFmpeg's encoder cannot make:
//! grey, 4:4:0 and other samplings, restart markers, several scans per
//! frame, tables a later frame shares, an AVI1 segment, and the frames
//! every decoder must reject by name.
//!
//! ```text
//! cargo run -p oc-mjpeg --example mjpeg_gen -- <outdir>
//! ```
//!
//! Every frame is written from the same deterministic content, so running
//! this again writes the same bytes; `tests/data`, `tests/rejected` and
//! `tests/golden` under the crate hold what it wrote, and what the decoder
//! makes of it. The coefficients are invented, not a coded picture: a test
//! needs to know what the decoder must produce, not what the picture looks
//! like.

#![allow(dead_code)]

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

#[path = "../tests/support/mod.rs"]
mod support;

use support::{ac_chroma, ac_luma, dc_chroma, dc_luma, encode, pattern};

/// The offset of the first `marker` in `data`.
fn marker_at(data: &[u8], marker: u8) -> usize {
    data.windows(2)
        .position(|pair| pair == [0xFF, marker])
        .unwrap_or_else(|| panic!("no marker {marker:#04x}"))
}

/// The markers of a frame the decoder must refuse: just enough of a frame
/// header for the refusal to have a reason.
fn refused(marker: u8, precision: u8, components: &[(u8, u8)], extra: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    let quant = std::iter::once(0u8)
        .chain(std::iter::repeat(16u8).take(64))
        .collect::<Vec<u8>>();
    segment(&mut out, 0xDB, &quant);
    let mut frame = vec![precision];
    frame.extend(16u16.to_be_bytes());
    frame.extend(16u16.to_be_bytes());
    frame.push(components.len() as u8);
    for (index, &(h, v)) in components.iter().enumerate() {
        frame.extend([index as u8 + 1, h << 4 | v, 0]);
    }
    segment(&mut out, marker, &frame);
    out.extend(extra);
    // One Huffman table of each class, then a scan over every component.
    let mut dc = vec![0u8];
    dc.extend(dc_luma().counts);
    dc.extend(&dc_luma().symbols);
    segment(&mut out, 0xC4, &dc);
    let mut ac = vec![0x10];
    ac.extend(ac_luma().counts);
    ac.extend(&ac_luma().symbols);
    segment(&mut out, 0xC4, &ac);
    let mut scan = vec![components.len() as u8];
    for index in 0..components.len() {
        scan.extend([index as u8 + 1, 0]);
    }
    scan.extend([0, 63, 0]);
    segment(&mut out, 0xDA, &scan);
    out.extend([0x7F, 0x00, 0xFF, 0xD9]);
    out
}

fn segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.extend([0xFF, marker]);
    out.extend((payload.len() as u16 + 2).to_be_bytes());
    out.extend(payload);
}

/// The arithmetic conditioning tables a DAC segment states before an
/// arithmetic scan (T.81 G.1.2).
fn dac() -> Vec<u8> {
    let mut payload = Vec::new();
    for class in [0u8, 1] {
        for table in 0..5u8 {
            payload.push(class << 4 | table);
            let mut values = vec![0u8; 63];
            values[0] = 5;
            payload.extend(values);
        }
    }
    let mut out = Vec::new();
    segment(&mut out, 0xCC, &payload);
    out
}

/// The frame with its first quantization table stated in 16 bits (`Pq = 1`),
/// which T.81 allows and no 8-bit frame has any use for.
fn sixteen_bit_quant(frame: &[u8]) -> Vec<u8> {
    let dqt = marker_at(frame, 0xDB);
    let length = u16::from_be_bytes([frame[dqt + 2], frame[dqt + 3]]) as usize;
    let table = &frame[dqt + 5..dqt + 4 + length];
    let mut payload = vec![0x10u8];
    for &value in table {
        payload.extend((u16::from(value) * 257).to_be_bytes());
    }
    let mut out = frame[..dqt].to_vec();
    segment(&mut out, 0xDB, &payload);
    out.extend_from_slice(&frame[dqt + 4 + length..]);
    out
}

/// The frame with its height changed to 0, which T.81 B.2.3 lets a DNL
/// marker state later.
fn height_zero(frame: &[u8]) -> Vec<u8> {
    let mut out = frame.to_vec();
    let sof = marker_at(&out, 0xC0);
    out[sof + 5..sof + 7].copy_from_slice(&0u16.to_be_bytes());
    out
}

fn write(out: &Path, name: &str, data: &[u8]) -> std::io::Result<()> {
    fs::write(out.join(name), data)?;
    println!("{} {} bytes", out.join(name).display(), data.len());
    Ok(())
}

fn main() -> ExitCode {
    let out: Vec<String> = env::args().skip(1).collect();
    let Some(out) = out.first() else {
        eprintln!("usage: mjpeg_gen <outdir>");
        return ExitCode::from(2);
    };
    let out = Path::new(out);
    let rejected = out.join("rejected");
    if let Err(error) = fs::create_dir_all(&rejected) {
        eprintln!("mjpeg_gen: {}: {error}", rejected.display());
        return ExitCode::FAILURE;
    }
    let mut files: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut refused_files: Vec<(&str, Vec<u8>)> = Vec::new();
    let three = [(1u8, 1u8), (1, 1), (1, 1)];

    // Grey, and the samplings beyond 4:2:0, 4:2:2 and 4:4:4.
    files.push(("gray16.jpg", encode(&pattern(16, 16, &[(1, 1)], 1))));
    files.push(("sampling440.jpg", encode(&pattern(32, 32, &[(1, 2), (1, 1), (1, 1)], 2))));
    files.push(("sampling411.jpg", encode(&pattern(48, 16, &[(4, 1), (1, 1), (1, 1)], 3))));
    files.push(("sampling4x4.jpg", encode(&pattern(32, 32, &[(4, 4), (1, 1), (1, 1)], 4))));
    files.push(("sampling3x2.jpg", encode(&pattern(33, 17, &[(3, 2), (1, 1), (1, 1)], 5))));
    files.push(("twocomponents.jpg", encode(&pattern(16, 16, &[(2, 2), (1, 1)], 6))));

    // Restart markers: 40x24 is 3 by 2 MCUs at 4:2:0, so an interval of 2
    // puts RST0 to RST2 in, and one of 7 puts none although DRI says so.
    let mut spec = pattern(40, 24, &[(2, 2), (1, 1), (1, 1)], 7);
    spec.restart_interval = 2;
    files.push(("restart.jpg", encode(&spec)));
    let mut spec = pattern(40, 24, &[(2, 2), (1, 1), (1, 1)], 8);
    spec.restart_interval = 7;
    files.push(("restart_without_markers.jpg", encode(&spec)));

    // Three scans, one per component; and a stream that states the tables
    // once (T.81 B.2.5) followed by a frame that has none.
    let mut spec = pattern(24, 16, &[(2, 2), (1, 1), (1, 1)], 9);
    spec.scans = vec![vec![0], vec![1], vec![2]];
    files.push(("scans.jpg", encode(&spec)));
    let whole = encode(&pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 10));
    let frame_at = marker_at(&whole, 0xC0);
    let mut tables = whole[..frame_at].to_vec();
    tables.extend([0xFF, 0xD9]);
    files.push(("tables.jpg", tables));
    let mut abbreviated = vec![0xFF, 0xD8];
    abbreviated.extend_from_slice(&whole[frame_at..]);
    files.push(("abbreviated.jpg", abbreviated));

    // The AVI1 segment of a whole frame, and of a field with its sizes; the
    // Adobe segment with the transform of YCbCr.
    let mut spec = pattern(16, 16, &three, 11);
    spec.jfif = None;
    spec.avi1 = Some((0, None));
    files.push(("avi1.jpg", encode(&spec)));
    let mut spec = pattern(16, 16, &three, 12);
    spec.jfif = None;
    spec.avi1 = Some((1, Some((653, 653))));
    files.push(("avi1_field.jpg", encode(&spec)));
    let mut spec = pattern(16, 16, &three, 13);
    spec.jfif = None;
    spec.adobe = Some(1);
    files.push(("adobe.jpg", encode(&spec)));
    // The same frame without its end of image marker, and with padding in
    // front: what a device hands over.
    let mut spec = pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 14);
    spec.omit_eoi = true;
    spec.pad_before = 4;
    files.push(("padded_no_eoi.jpg", encode(&spec)));
    // Extended sequential, a third set of tables in other numbers, and
    // no JFIF segment.
    let mut spec = pattern(16, 16, &[(2, 2), (1, 1), (1, 1)], 15);
    spec.process = 0xC1;
    spec.jfif = None;
    spec.dc_tables = vec![dc_luma(), dc_chroma(), dc_luma()];
    spec.ac_tables = vec![ac_luma(), ac_chroma(), ac_chroma()];
    spec.huffman_of = vec![(0, 0), (1, 1), (2, 2)];
    files.push(("extended.jpg", encode(&spec)));

    // A frame that leaves out the typical Huffman tables, as in AVI files,
    // and a photo with a smaller image in its Exif segment.
    let mut frame = encode(&pattern(40, 24, &[(2, 1), (1, 1), (1, 1)], 18));
    while let Some(at) = frame.windows(2).position(|pair| pair == [0xFF, 0xC4]) {
        let length = u16::from_be_bytes([frame[at + 2], frame[at + 3]]) as usize;
        frame.drain(at..at + 2 + length);
    }
    files.push(("no_tables.jpg", frame));
    let mut photo = vec![0xFF, 0xD8];
    let exif = [b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0".to_vec(), encode(&pattern(16, 8, &three, 19))];
    segment(&mut photo, 0xE1, &exif.concat());
    photo.extend_from_slice(&encode(&pattern(40, 24, &[(2, 2), (1, 1), (1, 1)], 20))[2..]);
    files.push(("thumbnail.jpg", photo));

    // What every decoder must refuse, by name.
    refused_files.push(("progressive.jpg", refused(0xC2, 8, &three, &[])));
    refused_files.push(("arithmetic.jpg", refused(0xC9, 8, &three, &dac())));
    refused_files.push(("lossless.jpg", refused(0xC3, 8, &three, &[])));
    refused_files.push(("differential.jpg", refused(0xC5, 8, &three, &[])));
    refused_files.push(("arithmetic_lossless.jpg", refused(0xCB, 8, &three, &dac())));
    refused_files.push(("12bit.jpg", refused(0xC0, 12, &three, &[])));
    refused_files.push(("cmyk.jpg", refused(0xC0, 8, &[three[0], three[1], three[2], (1, 1)], &[])));
    refused_files.push(("jpegls.jpg", refused(0xF7, 8, &three, &[])));
    refused_files.push(("height_by_dnl.jpg", height_zero(&refused(0xC0, 8, &three, &[]))));
    refused_files.push(("16bit_quant.jpg", sixteen_bit_quant(&whole)));
    // RGB by the Adobe transform, and YCCK on three components.
    let mut rgb = pattern(16, 16, &three, 16);
    rgb.adobe = Some(0);
    refused_files.push(("rgb_adobe.jpg", encode(&rgb)));
    let mut ycck = pattern(16, 16, &three, 17);
    ycck.adobe = Some(2);
    refused_files.push(("ycck_three_components.jpg", encode(&ycck)));

    let mut failed = false;
    for (name, data) in &files {
        if let Err(error) = write(out, name, data) {
            eprintln!("mjpeg_gen: {name}: {error}");
            failed = true;
        }
    }
    for (name, data) in &refused_files {
        if let Err(error) = write(&rejected, name, data) {
            eprintln!("mjpeg_gen: {name}: {error}");
            failed = true;
        }
    }
    if failed {
        return ExitCode::FAILURE;
    }
    println!(
        "{} frames and {} refused ones in {}",
        files.len(),
        refused_files.len(),
        out.display()
    );
    ExitCode::SUCCESS
}
