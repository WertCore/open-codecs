//! ocproresdecode: parse Apple ProRes frames with oc-prores.
//!
//! Accepts a QuickTime/MOV file (`.mov`) with a ProRes video track
//! or a raw stream of concatenated ProRes frames (each starting
//! with its big-endian size field and the `icpf` tag, exactly as
//! frames are carried in MOV samples). Planned output once
//! coefficient decoding lands: raw planar little-endian `u16`
//! planes in Y, Cb, Cr (, alpha) order holding 10-bit samples
//! (the FFmpeg `yuv422p10le` / `yuv444p10le` / `yuva444p10le`
//! rawvideo layout). Until then each frame's header is printed
//! and decoding fails by name — no output file is written.

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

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

/// Parse one frame, print its header, then attempt the decode
/// (which currently rejects by name). Returns the size consumed.
fn handle_frame(index: usize, sample: &[u8]) -> Result<usize, String> {
    let header = oc_prores::parse_frame(sample)
        .map_err(|e| format!("frame {index}: {e}"))?;
    let consumed = header.frame_size;
    println!("frame {index}: {} ({} bytes)", describe(&header), consumed);
    oc_prores::decode_frame(sample)
        .map(|_| consumed)
        .map_err(|e| format!("frame {index}: {e}"))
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
            let mut file = fs::File::open(&args[0])
                .map_err(|e| format!("{}: {e}", args[0]))?;
            for (idx, &(offset, size)) in track.sample_table().iter().enumerate() {
                if idx >= limit {
                    break;
                }
                let sample = oc_mp4::read_at(&mut file, offset, size as usize)
                    .map_err(|e| format!("sample {idx}: {e}"))?;
                handle_frame(idx, &sample)?;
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
                let consumed = handle_frame(idx, &data[pos..])?;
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

    let _ = std::io::stdout().flush();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => fail(message),
    }
}
