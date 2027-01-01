//! ocavcdecode: decode an H.264/AVC stream with oc-avc, through the
//! oc-codecs registry.
//!
//! Accepts an Annex-B elementary stream (`.264`), an MP4 file with an
//! `avc1` video track, an AVI file, or an MPEG-TS file, and writes the shown frames as raw planar YUV:
//! one byte per sample at 8 bits. Frame order is display order. Frames are
//! written as they come, so if decoding fails, the ones before that remain.
//!
//! Without an output file the frames are decoded and dropped. With `--stats`
//! that measures the decoder alone, like `ffmpeg -f null -`. `--no-avx2`
//! keeps it from using AVX2 on x86_64, to see what that is worth.

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use oc_cli::output::Output;
use oc_media::Codec;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocavcdecode <input.264|input.mp4|input.avi|input.ts> [output.yuv] [--frames N] [--threads N] \
         [--stats] [--no-avx2]"
    );
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocavcdecode: {message}");
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut files: Vec<String> = Vec::new();
    let mut limit = usize::MAX;
    let mut threads = oc_media::default_threads();
    let mut stats = false;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut number = || rest.next().and_then(|n| n.parse::<usize>().ok());
        match arg.as_str() {
            "--frames" => match number() {
                Some(n) => limit = n,
                None => return usage(),
            },
            "--threads" => match number() {
                Some(n) if n > 0 => threads = n,
                _ => return usage(),
            },
            "--stats" => stats = true,
            "--no-avx2" => {
                #[cfg(target_arch = "x86_64")]
                oc_avc::avx2::disable();
            }
            option if option.starts_with("--") => return usage(),
            file => files.push(file.to_string()),
        }
    }
    if files.is_empty() || files.len() > 2 {
        return usage();
    }
    let input = files.remove(0);
    if let Some(Err(error)) = files.first().map(|output| oc_cli::new_file::check_paths(&input, output)) {
        return fail(format!("{input}: {error}"));
    }
    let mut output = Output::new(files.pop(), limit);

    // Named directly: the registry would link every other codec too.
    let codec = &oc_codecs::avc::AVC;
    let mut decoder = codec.create_with_threads(threads);

    macro_rules! feed {
        ($unit:expr) => {
            match decoder.decode($unit) {
                Ok(Some(frame)) => {
                    if let Err(error) = output.write(&frame) {
                        return fail(error);
                    }
                }
                Ok(None) => {}
                Err(error) => return fail(error),
            }
        };
    }

    let data = match fs::read(&input) {
        Ok(data) => data,
        Err(error) => return fail(format!("{input}: {error}")),
    };

    let start = Instant::now();
    if data.len() >= 8 && &data[4..8] == b"ftyp" {
        let movie = match oc_mp4::open(&input) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        let track = match movie.video_track() {
            Some(track) => track.clone(),
            None => return fail("no video track"),
        };
        let entry = match &track.sample_entry {
            Some(entry) => entry.clone(),
            None => return fail("video track has no sample entry"),
        };
        const AVC_FOURCCS: [&[u8; 4]; 5] = [b"avc1", b"AVC1", b"H264", b"h264", b"DAVC"];
        if !AVC_FOURCCS.contains(&&entry.fourcc) {
            return fail(format!("video track is {}, not avc1", entry.codec_name()));
        }
        let config = match codec.parse_config(entry.avc_c.as_deref().unwrap_or(&[])) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set);
        }
        let mut file = match fs::File::open(&input) {
            Ok(file) => file,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        for (idx, &(offset, size)) in track.sample_table().iter().enumerate() {
            if output.full() {
                break;
            }
            let sample = match oc_mp4::read_at(&mut file, offset, size as usize) {
                Ok(sample) => sample,
                Err(error) => return fail(format!("sample {idx}: {error}")),
            };
            let units = match codec.split(&sample, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized AVC framing")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_avi::is_avi(&data) {
        let movie = match oc_avi::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        let track = match movie.video_track() {
            Some(track) => track,
            None => return fail("no video track"),
        };
        if track.codec != oc_avi::Codec::Avc {
            return fail(format!(
                "unsupported AVI video codec {} ({}), not AVC",
                track.codec_tag,
                track.codec.name()
            ));
        }
        let config = match codec.parse_config(track.extradata) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set.as_slice());
            if output.full() {
                break;
            }
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => return fail("video track missing from track list"),
        };
        for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix)
        {
            if output.full() {
                break;
            }
            let units = match codec.split(sample.data, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: unrecognized AVC framing")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_ts::is_ts(&data) && !oc_avc::nal::starts_annex_b(&data) {
        let movie = match oc_ts::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        let track = match movie.video_track() {
            Some(track) => track,
            None => return fail("no video track"),
        };
        if track.codec != oc_ts::Codec::Avc {
            return fail(format!("video track is {}, not AVC", track.codec.name()));
        }
        let tix = match movie.track_index(track.pid) {
            Some(i) => i,
            None => return fail("video track missing from track list"),
        };
        for sample in movie.track_samples(tix) {
            if output.full() {
                break;
            }
            for nal in oc_avc::nal::split_annex_b(&sample.data) {
                feed!(nal);
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_avc::nal::starts_annex_b(&data) {
        for nal in oc_avc::nal::split_annex_b(&data) {
            feed!(nal);
            if output.full() {
                break;
            }
        }
    } else {
        return fail("input is neither an MP4, AVI or MPEG-TS file nor an Annex-B H.264 stream");
    }
    for frame in decoder.flush() {
        if output.full() {
            break;
        }
        match frame.and_then(|frame| output.write(&frame)) {
            Ok(()) => {}
            Err(error) => return fail(error),
        }
    }
    if let Err(error) = output.finish() {
        return fail(error);
    }
    let seconds = start.elapsed().as_secs_f64();

    let (frames, bytes) = (output.frames(), output.bytes());
    match output.path() {
        Some(path) => println!("wrote {frames} frames ({bytes} bytes) -> {path}"),
        None => println!("decoded {frames} frames"),
    }
    if stats {
        let rate = frames as f64 / seconds;
        println!("{seconds:.3} s, {rate:.1} frames per second, up to {threads} threads");
    }
    ExitCode::SUCCESS
}
