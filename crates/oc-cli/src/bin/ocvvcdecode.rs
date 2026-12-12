//! ocvvcdecode: VVC / H.266 tooling backed by oc-vvc.
//!
//! Accepts an Annex-B elementary stream (`.vvc` / `.266`) and, by
//! default, feeds it through the oc-codecs registry decoder. Slice
//! data decoding is not implemented yet, so a stream containing
//! slices fails with the decoder's named unsupported error instead
//! of producing wrong pictures.
//!
//! `--probe` parses and prints the parameter sets, picture headers
//! and slice-header prefixes of every NAL unit and exits without
//! decoding slice data (the output path argument is still required
//! for interface symmetry and is not written in this mode).

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

use oc_media::Frame;

fn usage() -> ExitCode {
    eprintln!("usage: ocvvcdecode <input.vvc|input.266> <output.yuv> [--frames N] [--probe]");
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocvvcdecode: {message}");
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut limit = usize::MAX;
    let mut probe = false;
    {
        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--frames" => {
                    i += 1;
                    if i >= args.len() {
                        return usage();
                    }
                    match args[i].parse::<usize>() {
                        Ok(n) => limit = n,
                        Err(_) => return usage(),
                    }
                }
                "--probe" => probe = true,
                _ => return usage(),
            }
            i += 1;
        }
    }

    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => return fail(format!("{}: {error}", args[0])),
    };
    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        return fail("MP4/vvcC input is not yet supported; provide an Annex-B .vvc stream");
    }
    if !oc_vvc::nal::starts_annex_b(&data) {
        return fail("input is not an Annex-B VVC stream");
    }
    let nals = oc_vvc::nal::split_annex_b(&data);

    if probe {
        return probe_stream(&nals);
    }

    let codec = match oc_codecs::find("vvc") {
        Some(codec) => codec,
        None => return fail("the vvc codec is not registered"),
    };
    let mut decoder = codec.create();
    let mut frames: Vec<Frame> = Vec::new();
    for nal in nals {
        match decoder.decode(nal) {
            Ok(Some(frame)) => frames.push(frame),
            Ok(None) => {}
            Err(error) => return fail(error),
        }
        if frames.len() >= limit {
            break;
        }
    }
    frames.extend(decoder.flush());
    frames.truncate(limit);

    let mut out: Vec<u8> = Vec::new();
    for frame in &frames {
        let (subx, suby) = frame.info.chroma.subsampling();
        let shift_x = subx.trailing_zeros() as usize;
        let shift_y = suby.trailing_zeros() as usize;
        let dims = [
            (frame.info.width, frame.info.height),
            (
                (frame.info.width + (1 << shift_x) - 1) >> shift_x,
                (frame.info.height + (1 << shift_y) - 1) >> shift_y,
            ),
            (
                (frame.info.width + (1 << shift_x) - 1) >> shift_x,
                (frame.info.height + (1 << shift_y) - 1) >> shift_y,
            ),
        ];
        for (component, plane) in [Some(&frame.y), frame.u.as_ref(), frame.v.as_ref()]
            .into_iter()
            .enumerate()
        {
            let Some(plane) = plane else { continue };
            let (pw, ph) = dims[component];
            for row in 0..ph.min(plane.height) {
                let line = &plane.row(row)[..pw.min(plane.stride)];
                if frame.info.bit_depth <= 8 {
                    out.extend(line.iter().map(|&v| v as u8));
                } else {
                    for &v in line {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }

    if let Err(error) = fs::write(&args[1], &out) {
        return fail(format!("{}: {error}", args[1]));
    }
    let _ = std::io::stdout().flush();
    println!("wrote {} frames ({} bytes) -> {}", frames.len(), out.len(), args[1]);
    ExitCode::SUCCESS
}

fn probe_stream(nals: &[&[u8]]) -> ExitCode {
    let mut errors = 0u32;
    let (mut n_sps, mut n_pps, mut n_vcl) = (0u32, 0u32, 0u32);
    for nal in nals {
        let header = match oc_vvc::nal::NalHeader::parse(nal) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("ocvvcdecode: {e}");
                errors += 1;
                continue;
            }
        };
        let t = header.nuh_unit_type;
        let name = oc_vvc::nal::nal_type_name(t);
        match t {
            oc_vvc::nal::NAL_VPS => match oc_vvc::param::Vps::parse_nal(nal) {
                Ok(v) => println!(
                    "VPS id={} max_layers_minus1={} max_sub_layers_minus1={}",
                    v.video_parameter_set_id, v.max_layers_minus1, v.max_sub_layers_minus1
                ),
                Err(e) => {
                    eprintln!("ocvvcdecode: VPS: {e}");
                    errors += 1;
                }
            },
            oc_vvc::nal::NAL_SPS => {
                n_sps += 1;
                match oc_vvc::param::Sps::parse_nal(nal) {
                    Ok(s) => println!(
                        "SPS id={} max_sub_layers_minus1={} ptl_profile_idc={:?} ptl_level_idc={:?} chroma_format_idc={} width={} height={} cropped={}x{} bit_depth_luma={} bit_depth_chroma={} log2_max_pic_order_cnt_lsb={} no_pic_partition={} log2_ctu_size={} entropy_coding_sync={} subpic_info_present={}",
                        s.seq_parameter_set_id,
                        s.max_sub_layers_minus1,
                        s.ptl_profile_idc,
                        s.ptl_level_idc,
                        s.chroma_format_idc,
                        s.pic_width_in_luma_samples,
                        s.pic_height_in_luma_samples,
                        s.cropped_width(),
                        s.cropped_height(),
                        s.bit_depth_luma(),
                        s.bit_depth_chroma(),
                        s.log2_max_pic_order_cnt_lsb(),
                        s.no_pic_partition_flag,
                        s.log2_ctu_size
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "-".to_string()),
                        s.entropy_coding_sync_enabled_flag,
                        s.subpic_info_present_flag,
                    ),
                    Err(e) => {
                        eprintln!("ocvvcdecode: SPS: {e}");
                        errors += 1;
                    }
                }
            }
            oc_vvc::nal::NAL_PPS => {
                n_pps += 1;
                match oc_vvc::param::Pps::parse_nal(nal) {
                    Ok(p) => println!(
                        "PPS id={} sps_id={} mixed_nalu_allowed={}",
                        p.pic_parameter_set_id, p.seq_parameter_set_id, p.mixed_nalu_allowed_flag
                    ),
                    Err(e) => {
                        eprintln!("ocvvcdecode: PPS: {e}");
                        errors += 1;
                    }
                }
            }
            oc_vvc::nal::NAL_PH => match oc_vvc::picture::PictureHeader::parse_nal(nal) {
                Ok(p) => println!("PH pps_id={}", p.pic_parameter_set_id),
                Err(e) => {
                    eprintln!("ocvvcdecode: PH: {e}");
                    errors += 1;
                }
            },
            _ if oc_vvc::nal::is_vcl(t) => {
                n_vcl += 1;
                match oc_vvc::slice::SliceHeader::parse_nal(nal) {
                    Ok(sh) => println!(
                        "SLICE {} layer={} temporal_id={} picture_header_in_slice={} pps_id={} first_slice={:?} (slice data not decoded)",
                        name,
                        header.nuh_layer_id,
                        header.temporal_id(),
                        sh.picture_header_in_slice_header_flag,
                        sh.pic_parameter_set_id
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "-".to_string()),
                        sh.first_slice_segment_in_pic_flag,
                    ),
                    Err(e) => {
                        eprintln!("ocvvcdecode: SLICE {name}: {e}");
                        errors += 1;
                    }
                }
            }
            _ => println!("{name} layer={} temporal_id={}", header.nuh_layer_id, header.temporal_id()),
        }
    }
    println!(
        "probe: {n_sps} SPS, {n_pps} PPS, {n_vcl} VCL slices (slice data not decoded), {errors} parse errors"
    );
    if errors > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
