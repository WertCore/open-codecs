//! ocvp9decode: decode a VP9 stream with oc-vp9, through the oc-codecs
//! registry.
//!
//! Accepts an IVF file (`.ivf`), an MP4 file with a `vp09` video track, or
//! a Matroska file with a `V_VP9` video track,
//! and writes the shown frames as raw planar YUV: one byte per sample at
//! 8 bits, little-endian u16 above 8 bits. Frame order is display order,
//! exactly as the decoder emits it (including `show_existing_frame`
//! replays and superframe subframes).

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

use oc_media::Frame;

fn usage() -> ExitCode {
    eprintln!("usage: ocvp9decode <input.ivf|input.mp4|input.mkv> <output.yuv> [--frames N]");
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocvp9decode: {message}");
    ExitCode::FAILURE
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

    let codec = match oc_codecs::find("vp9") {
        Some(codec) => codec,
        None => return fail("the vp9 codec is not registered"),
    };
    let mut decoder = codec.create();
    let mut frames: Vec<Frame> = Vec::new();

    macro_rules! feed {
        ($unit:expr) => {
            match decoder.decode($unit) {
                Ok(Some(frame)) => frames.push(frame),
                Ok(None) => {}
                Err(error) => return fail(error),
            }
        };
    }

    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => return fail(format!("{}: {error}", args[0])),
    };

    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        let movie = match oc_mp4::open(&args[0]) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track.clone(),
            None => return fail("no video track"),
        };
        let entry = match &track.sample_entry {
            Some(entry) => entry.clone(),
            None => return fail("video track has no sample entry"),
        };
        const VP9_FOURCCS: [&[u8; 4]; 6] = [b"vp08", b"vp09", b"VP90", b"VP91", b"VP92", b"VP93"];
        if !VP9_FOURCCS.contains(&&entry.fourcc) {
            return fail(format!(
                "video track is {}, not vp09",
                entry.codec_name()
            ));
        }
        let config = match codec.parse_config(entry.vp9_c.as_deref().unwrap_or(&[])) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set);
        }
        let mut file = match fs::File::open(&args[0]) {
            Ok(file) => file,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        for (idx, &(offset, size)) in track.sample_table().iter().enumerate() {
            if frames.len() >= limit {
                break;
            }
            let sample = match oc_mp4::read_at(&mut file, offset, size as usize) {
                Ok(sample) => sample,
                Err(error) => return fail(format!("sample {idx}: {error}")),
            };
            let units = match codec.split(&sample, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized VP9 framing")),
            };
            for unit in units {
                feed!(unit);
                if frames.len() >= limit {
                    break;
                }
            }
        }
    } else if oc_mkv::is_mkv(&data) {
        let movie = match oc_mkv::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{}: {error}", args[0])),
        };
        let track = match movie.video_track() {
            Some(track) => track.clone(),
            None => return fail("no video track"),
        };
        if !track.codec_id.starts_with("V_VP9") {
            return fail(format!("video track is {}, not V_VP9", track.codec_id));
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => {
                eprintln!("video track missing from track list");
                std::process::exit(1);
            }
        };
        for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
            feed!(sample.data);
            if frames.len() >= limit {
                break;
            }
        }
    } else if data.len() >= 32 && &data[0..4] == b"DKIF" {
        let mut pos = 32usize;
        while pos + 12 <= data.len() {
            let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 12;
            if pos + size > data.len() {
                return fail("truncated IVF frame");
            }
            feed!(&data[pos..pos + size]);
            if frames.len() >= limit {
                break;
            }
            pos += size;
        }
    } else {
        return fail("input is neither an MP4 file, a Matroska file, nor a VP9 IVF stream");
    }
    for frame in decoder.flush() {
        match frame {
            Ok(frame) => frames.push(frame),
            Err(error) => return fail(error),
        }
    }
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
