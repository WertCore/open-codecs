//! ocavcdecode: decode an H.264/AVC Annex-B stream with oc-avc and
//! write display-order planar YUV (8-bit samples packed one byte each).

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_avc::nal::split_annex_b;
use oc_avc::Picture;

fn usage() -> ExitCode {
    eprintln!("usage: ocavcdecode <input.264> <output.yuv> [--frames N]");
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocavcdecode: {message}");
    ExitCode::FAILURE
}

fn write_frame(out: &mut Vec<u8>, pic: &Picture) {
    let (vw, vh) = (pic.visible_width, pic.visible_height);
    // Luma
    for row in 0..vh {
        let y = pic.crop_top + row;
        if y >= pic.y.height {
            break;
        }
        let start = y * pic.y.width + pic.crop_left;
        for &v in &pic.y.data[start..start + vw.min(pic.y.width - pic.crop_left)] {
            out.push(v as u8);
        }
    }
    if pic.chroma_format_idc == 0 {
        return;
    }
    let (sub_w, sub_h) = (pic.sub_w, pic.sub_h);
    let cw = vw.div_ceil(sub_w);
    let ch = vh.div_ceil(sub_h);
    let (cl, ct) = (pic.crop_left / sub_w, pic.crop_top / sub_h);
    for comp in 1..3usize {
        let plane = pic.plane(comp);
        for row in 0..ch {
            let y = ct + row;
            if y >= plane.height {
                break;
            }
            let start = y * plane.width + cl;
            let n = cw.min(plane.width.saturating_sub(cl));
            for &v in &plane.data[start..start + n] {
                out.push(v as u8);
            }
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut limit = usize::MAX;
    let mut i = 2usize;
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
            _ => return usage(),
        }
        i += 1;
    }
    let data = match fs::read(&args[0]) {
        Ok(d) => d,
        Err(e) => return fail(format!("{}: {e}", args[0])),
    };
    let mut decoder = oc_avc::Decoder::new();
    let mut frames: Vec<Picture> = Vec::new();
    for nal in split_annex_b(&data) {
        match decoder.decode_nal(nal) {
            Ok(Some(pic)) => frames.push(pic),
            Ok(None) => {}
            Err(e) => return fail(e),
        }
        if frames.len() >= limit {
            break;
        }
    }
    if frames.len() < limit {
        frames.extend(decoder.flush());
    }
    frames.truncate(limit);
    let mut out: Vec<u8> = Vec::new();
    for pic in &frames {
        write_frame(&mut out, pic);
    }
    if let Err(e) = fs::write(&args[1], &out) {
        return fail(format!("{}: {e}", args[1]));
    }
    println!("wrote {} frames ({} bytes) -> {}", frames.len(), out.len(), args[1]);
    ExitCode::SUCCESS
}
