//! `ochevcenc <input.yuv> <output.265|output.mp4> <W>x<H> [--frames N] [--qp N] [--fps N] [--no-weighted]`
//!
//! Reads raw 4:2:0 8-bit frames and writes an Annex B HEVC stream, or
//! an MP4 file when the output name ends in `.mp4`.
//! First frame IDR (all-intra), then an I-B-B-P GOP: P anchors with
//! fractional-pel motion estimation, merge/skip and AMVP, B frames
//! bi-predicted from neighbouring anchors; 64x64 CTUs, transform
//! units split 32->16->8 with coded residuals.  The encoder is
//! flushed with `finish()` after the last input frame so buffered
//! trailing B frames are emitted (as chained P slices).

use oc_hevc_enc::{Config, SequenceEncoder};
use std::io::{Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: ochevcenc <input.yuv> <output.265|output.mp4> <W>x<H> [--frames N] [--qp N] [--fps N] [--no-weighted]");
        std::process::exit(2);
    }
    let (input, output, size) = (&args[0], &args[1], &args[2]);
    let (width, height) = match size.split_once('x') {
        Some((w, h)) => match (w.parse::<u32>(), h.parse::<u32>()) {
            (Ok(w), Ok(h)) => (w, h),
            _ => {
                eprintln!("invalid size {size}");
                std::process::exit(2);
            }
        },
        None => {
            eprintln!("invalid size {size}");
            std::process::exit(2);
        }
    };
    let mut frames: Option<usize> = None;
    let mut qp = 30i32;
    let mut fps = 30u32;
    let mut weighted = true;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" if i + 1 < args.len() => {
                frames = args[i + 1].parse().ok();
                i += 2;
            }
            "--qp" if i + 1 < args.len() => {
                qp = args[i + 1].parse().unwrap_or(30);
                i += 2;
            }
            "--fps" if i + 1 < args.len() => {
                fps = args[i + 1].parse().unwrap_or(30);
                i += 2;
            }
            "--no-weighted" => {
                weighted = false;
                i += 1;
            }
            other => {
                eprintln!("unknown option {other}");
                std::process::exit(2);
            }
        }
    }
    let mut data = Vec::new();
    if let Err(e) = std::fs::File::open(input)
        .and_then(|mut f| f.read_to_end(&mut data))
    {
        eprintln!("{input}: {e}");
        std::process::exit(1);
    }
    let cfg = Config {
        width,
        height,
        qp,
        weighted,
    };
    let frame_bytes = (width as usize) * (height as usize) * 3 / 2;
    let count = frames.unwrap_or_else(|| data.len() / frame_bytes.max(1));
    let mut encoder = SequenceEncoder::new(cfg);
    let mut out = Vec::new();
    for f in 0..count {
        let start = f * frame_bytes;
        if start + frame_bytes > data.len() {
            eprintln!("input ended after {f} frame(s)");
            break;
        }
        match encoder.encode_frame(&data[start..start + frame_bytes]) {
            Ok(bytes) => out.extend_from_slice(&bytes),
            Err(e) => {
                eprintln!("encode failed: {e}");
                std::process::exit(1);
            }
        }
    }
    // Flush any buffered trailing B frames (coded as P slices).
    match encoder.finish() {
        Ok(bytes) => out.extend_from_slice(&bytes),
        Err(e) => {
            eprintln!("encode failed: {e}");
            std::process::exit(1);
        }
    }
    let payload: Vec<u8> = if output.to_ascii_lowercase().ends_with(".mp4") {
        match mux_mp4(&out, width, height, fps, count) {
            Ok(bytes) => bytes,
            Err(e) => {
                eprintln!("mp4 mux failed: {e}");
                std::process::exit(1);
            }
        }
    } else {
        out
    };
    if let Err(e) = std::fs::File::create(output).and_then(|mut f| f.write_all(&payload)) {
        eprintln!("{output}: {e}");
        std::process::exit(1);
    }
    eprintln!("wrote {count} frame(s) ({} bytes) -> {output}", payload.len());
}

/// Splits the Annex B stream into NAL units, builds the hvcC record
/// from the first parameter sets, and muxes one sample per slice NAL.
fn mux_mp4(annexb: &[u8], width: u32, height: u32, fps: u32, frames: usize) -> Result<Vec<u8>, String> {
    let nals = oc_hevc::nal::split_annex_b(annexb);
    let pick = |ty: u8| -> Result<Vec<u8>, String> {
        nals.iter()
            .find(|n| !n.is_empty() && ((n[0] >> 1) & 0x3f) == ty)
            .map(|n| n.to_vec())
            .ok_or_else(|| format!("missing NAL type {ty}"))
    };
    let (vps, sps_nal, pps) = (pick(32)?, pick(33)?, pick(34)?);
    let sps = oc_hevc::param::Sps::parse_nal(&sps_nal).map_err(|e| e.to_string())?;
    let ptl = &sps.profile_tier_level;
    let mut constraint = 0u64;
    for b in ptl.constraint_flags {
        constraint = (constraint << 8) | b as u64;
    }
    let mut hvcc = oc_mp4::hvcc::HvcC::default();
    hvcc.configuration_version = 1;
    hvcc.general_profile_space = ptl.profile_space;
    hvcc.general_tier_flag = ptl.tier_flag as u8;
    hvcc.general_profile_idc = ptl.profile_idc;
    hvcc.general_profile_compatibility_flags = ptl.compatibility_flags;
    hvcc.general_constraint_indicator_flags = constraint << 16;
    hvcc.general_level_idc = ptl.level_idc;
    hvcc.min_spatial_segmentation_idc = 0;
    hvcc.parallelism_type = 0;
    hvcc.chroma_format = sps.chroma_format_idc as u8;
    hvcc.bit_depth_luma_minus8 = sps.bit_depth_luma.saturating_sub(8) as u8;
    hvcc.bit_depth_chroma_minus8 = sps.bit_depth_chroma.saturating_sub(8) as u8;
    hvcc.constant_frame_rate = 1;
    hvcc.num_temporal_layers = 1;
    hvcc.temporal_id_nested = 1;
    hvcc.length_size_minus_one = 3;
    hvcc.arrays = vec![
        (32, true, vec![vps]),
        (33, true, vec![sps_nal]),
        (34, true, vec![pps.clone()]),
    ];
    let mut samples = Vec::new();
    let mut pocs: Vec<i32> = Vec::new();
    let pps = oc_hevc::param::Pps::parse_nal(&pps).map_err(|e| e.to_string())?;
    let pic_ctbs = (((width + 63) / 64) * ((height + 63) / 64)) as u32;
    let mut prev_poc: i32 = 0;
    for nal in &nals {
        // IDR (19) for the first frame, TRAIL_R (1) for inter slices.
        if !nal.is_empty() && matches!((nal[0] >> 1) & 0x3f, 19 | 1) {
            let mut sample = Vec::with_capacity(nal.len() + 4);
            sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            sample.extend_from_slice(nal);
            samples.push(sample);
            // Unwrap the 4-bit POC lsb against the previous sample so
            // composition offsets survive reordering (B frames).
            let hdr = oc_hevc::slice_header::SliceHeader::parse(nal, &sps, &pps, pic_ctbs)
                .map_err(|e| e.to_string())?;
            let lsb = hdr.poc_lsb as i32;
            let mut poc = (prev_poc & !0xF) | lsb;
            if poc < prev_poc - 8 {
                poc += 16;
            } else if poc > prev_poc + 8 {
                poc -= 16;
            }
            prev_poc = poc;
            pocs.push(poc);
        }
    }
    if samples.len() != frames {
        return Err(format!("expected {frames} slice samples, found {}", samples.len()));
    }
    let timescale = fps.saturating_mul(3000).max(1);
    let durations = vec![3000u32; samples.len()];
    // ctts offset of decode-order sample i: (poc_i - i) frames.
    let offsets: Vec<i32> = pocs
        .iter()
        .enumerate()
        .map(|(i, &poc)| (poc - i as i32) * 3000)
        .collect();
    if offsets.iter().any(|&o| o != 0) {
        Ok(oc_mp4::mux::write_hvc1_mp4_with_offsets(
            &hvcc, width, height, timescale, &durations, &samples, &offsets,
        ))
    } else {
        Ok(oc_mp4::mux::write_hvc1_mp4(&hvcc, width, height, timescale, &durations, &samples))
    }
}
