//! ocmjpegdecode: decode a Motion JPEG stream with oc-mjpeg, through the
//! oc-codecs registry.
//!
//! Accepts a JPEG still or a stream of concatenated frames (`.jpg`,
//! `.mjpeg`, `.mjpg`), an AVI file with an `MJPG` video track, a Matroska
//! file with a `V_MJPEG` video track, or an MP4 file with a `jpeg` video
//! track or an `mp4v` track whose object type is MPEG-JPEG, and writes the
//! shown frames as raw planar YUV: one byte per
//! sample at 8 bits, each component as the frame sampled it (4:2:0 frames
//! come out as 4:2:0, and so on; a greyscale frame as luma only). Frame
//! order is the order of the stream. Frames are written as they come, so if
//! decoding fails, the ones before that remain.
//!
//! Without an output file the frames are decoded and dropped. With
//! `--stats` that measures the decoder alone, like `ffmpeg -f null -`.

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use oc_cli::output::Output;
use oc_media::{Codec, Frame};

/// The `objectTypeIndication` of MPEG-JPEG in an `mp4v` entry's `esds`
/// (ISO/IEC 14496-1, Table 9).
const MPEG_JPEG: u8 = 0x6c;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocmjpegdecode <input.mjpeg|input.jpg|input.avi|input.mkv|input.mp4> [output.yuv] \
         [--frames N] [--threads N] [--stats]"
    );
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocmjpegdecode: {message}");
    ExitCode::FAILURE
}

/// Writes one frame, after checking that it has the layout of the first:
/// one raw file holds one layout, so a stream that changes its picture size
/// or sampling part way stops there.
fn show(output: &mut Output, shown: &mut usize, frame: &Frame) -> Result<(), String> {
    if let Some(first) = output.first() {
        if frame.info != *first {
            return Err(format!(
                "frame {shown} is {}x{} {:?}, but the first frame was {}x{} {:?}",
                frame.info.width,
                frame.info.height,
                frame.info.chroma,
                first.width,
                first.height,
                first.chroma
            ));
        }
    }
    *shown += 1;
    output.write(frame)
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
            option if option.starts_with("--") => return usage(),
            file => files.push(file.to_string()),
        }
    }
    if files.is_empty() || files.len() > 2 {
        return usage();
    }
    let input = files.remove(0);
    if let Some(error) = files.first().and_then(|file| oc_cli::output::check_paths(&input, file).err()) {
        return fail(format!("{input}: {error}"));
    }
    let mut output = Output::new(files.pop(), limit);

    // Named directly: the registry would link every other codec too.
    let codec = &oc_codecs::mjpeg::MJPEG;
    let mut decoder = codec.create_with_threads(threads);
    let mut shown = 0usize;

    macro_rules! feed {
        ($unit:expr) => {
            match decoder.decode($unit) {
                Ok(Some(frame)) => {
                    if let Err(error) = show(&mut output, &mut shown, &frame) {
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
        // A `jpeg` entry is the codec's own; an `mp4v` entry holds Motion
        // JPEG when its object type says MPEG-JPEG (ISO/IEC 14496-1, 0x6c),
        // which is what FFmpeg's muxer writes for it.
        let mpeg_jpeg = entry.fourcc == *b"mp4v"
            && entry
                .mpeg4_config()
                .is_some_and(|(object_type, _)| object_type == MPEG_JPEG);
        if !mpeg_jpeg && !codec.info().fourccs.contains(&oc_media::fourcc(&entry.fourcc)) {
            return fail(format!(
                "video track is {}{}, not jpeg",
                entry.codec_name(),
                entry
                    .mpeg4_config()
                    .map_or_else(String::new, |(object_type, _)| format!(" (object type {object_type:#04x})"))
            ));
        }
        let specific: &[u8] = if mpeg_jpeg {
            entry.mpeg4_config().map_or(&[][..], |(_, info)| info)
        } else {
            &[]
        };
        let config = match codec.parse_config(specific) {
            Ok(config) => config,
            Err(error) => return fail(error),
        };
        let mut file = match fs::File::open(&input) {
            Ok(file) => file,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        for parameter_set in &config.parameter_sets {
            feed!(parameter_set.as_slice());
            if output.full() {
                break;
            }
        }
        for (idx, &(offset, size)) in track.sample_table().iter().enumerate() {
            if output.full() {
                break;
            }
            let sample = match oc_mp4::read_at(&mut file, offset, size as usize) {
                Ok(sample) => sample,
                Err(error) => return fail(format!("sample {idx}: {error}")),
            };
            // An empty chunk holds no frame and is not an error.
            if sample.is_empty() {
                continue;
            }
            let units = match codec.split(&sample, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: no JPEG frame")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_mkv::is_mkv(&data) {
        let movie = match oc_mkv::Movie::open(&data) {
            Ok(movie) => movie,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        let track = match movie.video_track() {
            Some(track) => track,
            None => return fail("no video track"),
        };
        if track.codec_id != "V_MJPEG" {
            return fail(format!("video track is {}, not V_MJPEG", track.codec_id));
        }
        let config = match codec.parse_config(&track.codec_private) {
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
        let mut frames = match movie.frame_decoder(tix) {
            Ok(frames) => frames,
            Err(error) => return fail(format!("{input}: {error}")),
        };
        for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
            let frame = match frames.decode(sample.stored) {
                Ok(frame) => frame,
                Err(error) => return fail(error),
            };
            feed!(&frame);
            if output.full() {
                break;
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
        if track.codec != oc_avi::Codec::Mjpeg {
            return fail(format!(
                "unsupported AVI video codec {} ({}), not MJPEG",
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
            // An empty chunk holds no frame and is not an error: FFmpeg's
            // muxer writes them between the frames of a copied stream.
            if sample.data.is_empty() {
                continue;
            }
            let units = match codec.split(sample.data, config.length_size) {
                Some(units) => units,
                None => return fail(format!("sample {idx}: no JPEG frame")),
            };
            for unit in units {
                feed!(unit);
                if output.full() {
                    break;
                }
            }
        }
    } else if oc_mjpeg::frame_start(&data).is_some() {
        for frame in oc_mjpeg::split_frames(&data) {
            feed!(frame);
            if output.full() {
                break;
            }
        }
    } else {
        return fail("input is neither an MP4, Matroska or AVI file nor a JPEG stream");
    }
    for frame in decoder.flush() {
        if output.full() {
            break;
        }
        match frame.and_then(|frame| show(&mut output, &mut shown, &frame)) {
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
