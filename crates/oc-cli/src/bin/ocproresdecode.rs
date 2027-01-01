//! ocproresdecode: parse Apple ProRes frames with oc-prores.
//!
//! Accepts a QuickTime/MOV file (`.mov`) with a ProRes video track
//! or a raw stream of concatenated ProRes frames (each starting
//! with its big-endian size field and the `icpf` tag, exactly as
//! frames are carried in MOV samples). Output: raw planar
//! little-endian `u16` planes in Y, Cb, Cr order holding 10-bit
//! samples (the FFmpeg `yuv422p10le` / `yuv444p10le` rawvideo
//! layout), appended per frame. Each frame is fully decoded
//! before any of its samples are written, so a failing frame
//! contributes nothing; the output file is created only when
//! the first frame decodes successfully. If a later frame fails,
//! the file contains the successfully decoded earlier frames and
//! the exit code is nonzero; a file that was there before stays. Frames using unimplemented
//! features fail by name.

use std::env;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use oc_cli::new_file::{self, NewFile};

fn usage() -> ExitCode {
    eprintln!("usage: ocproresdecode <input.mov|input.raw> <output.yuv> [--frames N]");
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocproresdecode: {message}");
    ExitCode::FAILURE
}

fn describe(header: &oc_prores::FrameHeader) -> String {
    format!(
        "{}x{} chroma={} bit_depth={} alpha_type={} colour={},{},{} matrices={} slices={}",
        header.width,
        header.height,
        header.chroma.name(),
        header.bit_depth,
        header.alpha_channel_type,
        header.colour_primaries,
        header.transfer_characteristics,
        header.matrix_coefficients,
        if header.has_matrices() {
            "embedded"
        } else {
            "missing"
        },
        header.slices.len(),
    )
}

/// Parse one frame, print its header, decode it and append its
/// planar samples (little-endian `u16`) to `out` (created lazily
/// on the first successful frame). Returns the size consumed.
fn handle_frame(
    index: usize,
    sample: &[u8],
    out_path: &str,
    out: &mut Option<NewFile>,
    clamp: Option<(i64, i64)>,
) -> Result<usize, String> {
    let header = oc_prores::parse_frame(sample)
        .map_err(|e| format!("frame {index}: {e}"))?;
    let consumed = header.frame_size;
    println!("frame {index}: {} ({} bytes)", describe(&header), consumed);
    let decoded = match clamp {
        Some((lo, hi)) => oc_prores::decode_frame_with_clamp(sample, lo, hi),
        None => oc_prores::decode_frame(sample),
    }
    .map_err(|e| format!("frame {index}: {e}"))?;
    if out.is_none() {
        *out = Some(
            NewFile::create(Path::new(out_path))
                .map_err(|e| format!("{}: {e}", out_path))?
                .keep_part(),
        );
    }
    let file = out.as_mut().unwrap();
    for plane in &decoded.planes {
        for &v in plane {
            file.write_all(&v.to_le_bytes())
                .map_err(|e| format!("{}: {e}", out_path))?;
        }
    }
    Ok(consumed)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut limit = usize::MAX;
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
                _ => return usage(),
            }
            i += 1;
        }
    }

    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => return fail(format!("{}: {error}", args[0])),
    };

    // MOV/MP4 container: the first top-level box type decides.
    // `oc-mp4` walks boxes generically, so a leading `free`/`wide`
    // box before `ftyp`/`mdat`/`moov` is handled as well; a raw
    // ProRes stream's first box type reads `icpf` instead.
    let is_container = data.len() >= 8
        && matches!(
            &data[4..8],
            b"ftyp" | b"free" | b"wide" | b"skip" | b"mdat" | b"moov"
        );
    if let Err(error) = new_file::check_paths(&args[0], &args[1]) {
        return fail(format!("{}: {error}", args[0]));
    }
    let mut out_file: Option<NewFile> = None;
    let result: Result<(), String> = (|| {
        if is_container {
            let movie = oc_mp4::open(&args[0])
                .map_err(|e| format!("{}: {e}", args[0]))?;
            let track = movie
                .video_track()
                .cloned()
                .ok_or_else(|| "no video track".to_string())?;
            let entry = track
                .sample_entry
                .clone()
                .ok_or_else(|| "video track has no sample entry".to_string())?;
            const PRORES_FOURCCS: [&[u8; 4]; 10] = [
                b"apco", b"apcl", b"apcs", b"apch", b"ap4b", b"ap4x", b"ap4h", b"apcn", b"apra",
                b"aprh",
            ];
            if !PRORES_FOURCCS.contains(&&entry.fourcc) {
                return Err(format!(
                    "video track is {}, not a ProRes codec",
                    entry.codec_name()
                ));
            }
            // IDCT output saturation bounds depend on the
            // container profile (verified by crafted frames):
            // 4:4:4 profiles (ap4h/ap4x/ap4b) saturate to
            // [1, 1023]; the 4:2:2 profiles to [4, 1019].
            let clamp = if matches!(&entry.fourcc, b"ap4h" | b"ap4x" | b"ap4b") {
                Some((1, 1023))
            } else {
                Some((4, 1019))
            };
            let mut file = fs::File::open(&args[0])
                .map_err(|e| format!("{}: {e}", args[0]))?;
            let table = track.sample_table();
            if table.is_empty() {
                return Err("the video track has no samples".to_string());
            }
            for (idx, &(offset, size)) in table.iter().enumerate() {
                if idx >= limit {
                    break;
                }
                let sample = oc_mp4::read_at(&mut file, offset, size as usize)
                    .map_err(|e| format!("sample {idx}: {e}"))?;
                handle_frame(idx, &sample, &args[1], &mut out_file, clamp)?;
            }
            Ok(())
        } else {
            // Raw concatenated ProRes frames.
            let mut pos = 0usize;
            let mut idx = 0usize;
            while pos + 8 <= data.len() {
                if idx >= limit {
                    break;
                }
                let consumed = handle_frame(idx, &data[pos..], &args[1], &mut out_file, None)?;
                if consumed == 0 {
                    return Err(format!("frame {idx}: zero frame size"));
                }
                pos += consumed;
                idx += 1;
            }
            if idx == 0 {
                return Err(
                    "input is neither a MOV file nor a raw ProRes frame stream".to_string(),
                );
            }
            Ok(())
        }
    })();

    let result = result.and_then(|()| match out_file.take() {
        Some(file) => file.finish().map_err(|e| format!("{}: {e}", args[1])),
        None => Ok(()),
    });
    let _ = std::io::stdout().flush();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => fail(message),
    }
}
