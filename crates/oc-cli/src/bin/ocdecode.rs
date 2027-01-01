//! ocdecode: decode the HEVC video track of an MP4, Matroska, AVI or MPEG-TS
//! file to raw YUV.
//!
//! With `--preview WxH` the output is 8 bit 4:2:0 resampled to the requested
//! size.  An output path ending in `.avi` is written as uncompressed BGR AVI
//! instead of raw planes, so any player can open the result directly.
//!
//! With `--verify` the pictures are also compared with the MD5s in the stream,
//! and it is an error if one of them has none that matches.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use oc_cli::avi::AviWriter;
use oc_cli::output::check_paths;
use oc_cli::picture_hash::Verifier;
use oc_hevc::picture::{Picture, Plane};
use oc_hevc::{DecodedFrame, Decoder, Stored};

fn usage() -> ! {
    eprintln!(
        "usage: ocdecode <input.mp4|input.mkv|input.avi|input.ts> <output.yuv|output.avi> [--frames N] [--preview WxH] \
         [--fps F] [--threads N] [--verify] [--stats] [--verbose]"
    );
    std::process::exit(2);
}

/// One 8 bit 4:2:0 frame produced by the resampler.
struct Preview {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

/// Where decoded pictures go.
enum Sink {
    /// Raw planes, 16 bit per sample when the stream is deeper than 8 bit.
    Raw { path: String, out: Option<BufWriter<File>> },
    /// Uncompressed AVI, always 8 bit.
    Avi {
        path: String,
        fps: f64,
        size: Option<(usize, usize)>,
        writer: Option<AviWriter>,
    },
}

impl Sink {
    fn write(&mut self, frame: DecodedFrame, preview: Option<(usize, usize)>) -> std::io::Result<()> {
        match self {
            Sink::Raw { path, out } => {
                if out.is_none() {
                    *out = Some(BufWriter::new(File::create(path)?));
                }
                let Some(out) = out else {
                    return Ok(());
                };
                match preview {
                    Some((w, h)) => {
                        let p = preview_planes(&frame.into_picture(), w, h);
                        out.write_all(&p.y)?;
                        out.write_all(&p.u)?;
                        out.write_all(&p.v)?;
                    }
                    None => write_frame(out, &frame)?,
                }
                Ok(())
            }
            Sink::Avi { path, fps, size, writer } => {
                let pic = &frame.into_picture();
                let (w, h) = match size {
                    Some(s) => *s,
                    None => {
                        let s = (pic.visible_width, pic.visible_height);
                        *size = Some(s);
                        s
                    }
                };
                if writer.is_none() {
                    *writer = Some(AviWriter::create(path, w, h, *fps)?);
                }
                let p = preview_planes(pic, w, h);
                writer.as_mut().unwrap().write_frame(&p.y, &p.u, &p.v)
            }
        }
    }

    /// Completes the file, if anything was written.
    fn finish(&mut self) -> std::io::Result<()> {
        match self {
            Sink::Raw { out, .. } => out.take().map_or(Ok(()), |mut out| out.flush()),
            Sink::Avi { writer, .. } => writer.take().map_or(Ok(()), AviWriter::finish),
        }
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        let path = match self {
            Sink::Raw { path, out: Some(_) } => path.clone(),
            Sink::Avi { path, writer: Some(_), .. } => path.clone(),
            _ => return,
        };
        if self.finish().is_ok() {
            eprintln!("{path}: has the pictures before the error");
        }
    }
}

/// True when the file starts with an ISO base media format box header.
fn is_mp4(path: &str) -> bool {
    let mut head = [0u8; 12];
    match File::open(path) {
        Ok(mut f) => {
            std::io::Read::read_exact(&mut f, &mut head).is_ok() && &head[4..8] == b"ftyp"
        }
        Err(_) => false,
    }
}

/// True when the file starts with the EBML header element ID.
fn is_mkv(path: &str) -> bool {
    let mut head = [0u8; 4];
    match File::open(path) {
        Ok(mut f) => {
            std::io::Read::read_exact(&mut f, &mut head).is_ok() && oc_mkv::is_mkv(&head)
        }
        Err(_) => false,
    }
}

/// True when the file starts with a RIFF/AVI header.
fn is_avi(path: &str) -> bool {
    let mut head = [0u8; 12];
    match File::open(path) {
        Ok(mut f) => {
            std::io::Read::read_exact(&mut f, &mut head).is_ok() && oc_avi::is_avi(&head)
        }
        Err(_) => false,
    }
}

/// True when the file has an MPEG-TS sync-byte pattern in its first 8 KiB, and
/// does not begin like an Annex B stream, where chance can make that pattern.
fn is_ts(path: &str) -> bool {
    let mut head = [0u8; 8192];
    match File::open(path) {
        Ok(mut f) => {
            let n = std::io::Read::read(&mut f, &mut head).unwrap_or(0);
            oc_ts::is_ts(&head[..n]) && !oc_hevc::nal::starts_annex_b(&head[..n])
        }
        Err(_) => false,
    }
}

/// Writes one decoded picture; returns false once enough pictures were
/// written. --frames counts displayed pictures, like most decoders.
fn emit(
    sink: &mut Sink,
    preview: Option<(usize, usize)>,
    frame: DecodedFrame,
    written: &mut usize,
    frames: usize,
    verbose: bool,
) -> Result<bool, Failed> {
    let (poc, (width, height)) = (frame.poc(), frame.plane_size(0));
    if let Err(e) = sink.write(frame, preview) {
        eprintln!("write failed: {}", e);
        return Err(Failed);
    }
    *written += 1;
    if verbose {
        eprintln!("picture {} poc {} size {}x{}", written, poc, width, height);
    }
    Ok(*written < frames)
}

/// What was wrong has been printed. An exit in the middle would leave the file
/// without its end.
struct Failed;

fn main() -> ExitCode {
    match decode() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failed) => ExitCode::FAILURE,
    }
}

fn decode() -> Result<(), Failed> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let mut frames: usize = usize::MAX;
    let mut verbose = false;
    let mut stats = false;
    let mut verifier: Option<Verifier> = None;
    let mut preview: Option<(usize, usize)> = None;
    let mut fps_override: Option<f64> = None;
    let mut i = 3;
    let mut threads: Option<usize> = None;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                frames = args[i + 1].parse().expect("bad frame count");
                i += 2;
            }
            "--preview" => {
                let spec = &args[i + 1];
                let (w, h) = spec.split_once('x').expect("preview size must be WxH");
                preview = Some((
                    w.parse().expect("bad preview width"),
                    h.parse().expect("bad preview height"),
                ));
                i += 2;
            }
            "--fps" => {
                fps_override = Some(args[i + 1].parse().expect("bad fps"));
                i += 2;
            }
            "--threads" => {
                threads = Some(args[i + 1].parse().expect("bad thread count"));
                i += 2;
            }
            "--verify" => {
                verifier = Some(Verifier::default());
                i += 1;
            }
            "--stats" => {
                stats = true;
                i += 1;
            }
            "--verbose" => {
                verbose = true;
                i += 1;
            }
            other => panic!("unknown option {}", other),
        }
    }

    if let Err(e) = check_paths(&args[1], &args[2]) {
        eprintln!("{}: {}", args[1], e);
        return Err(Failed);
    }

    // MP4 files keep the parameter sets in the sample entry; Annex-B streams
    // carry them in band, so both are decoded by the same loop below.
    let movie = if is_mp4(&args[1]) {
        Some(oc_mp4::open(&args[1]).expect("cannot open mp4"))
    } else {
        None
    };
    let track = movie.as_ref().and_then(|m| m.video_track());
    let entry = track.and_then(|t| t.sample_entry.clone());
    let table = track.map(|t| t.sample_table());

    let stream_fps = fps_override.unwrap_or_else(|| track.map(|t| t.fps()).unwrap_or(25.0));
    let mut sink = if args[2].to_ascii_lowercase().ends_with(".avi") {
        Sink::Avi {
            path: args[2].clone(),
            fps: stream_fps,
            size: preview,
            writer: None,
        }
    } else {
        Sink::Raw { path: args[2].clone(), out: None }
    };

    let threads = threads.unwrap_or_else(oc_media::default_threads);
    let mut decoder = Decoder::with_threads(threads);
    let mut written = 0usize;
    let mut complete = true;
    if let (Some(entry), Some(table)) = (&entry, &table) {
        let mut file = File::open(&args[1]).expect("open failed");
        if let Some(hvcc) = &entry.hvc_c {
            for (nal_type, _complete, nalus) in &hvcc.arrays {
                for nal in nalus {
                    if let Err(e) = decoder.decode_frame(nal) {
                        eprintln!("parameter set array {} ({} bytes): {}", nal_type, nal.len(), e);
                        return Err(Failed);
                    }
                }
            }
        }
        'samples: for (idx, &(offset, size)) in table.iter().enumerate() {
            let data = oc_mp4::read_at(&mut file, offset, size as usize).expect("read sample");
            for nal in oc_mp4::sample_nals(&data, entry) {
                if let Some(verifier) = &mut verifier {
                    verifier.unit(&nal);
                }
                let pic = match decoder.decode_frame(&nal) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("sample {}: {}", idx, e);
                        return Err(Failed);
                    }
                };
                if let Some(pic) = pic {
                    if let Some(verifier) = &mut verifier {
                        verifier.frame(&pic);
                    }
                    if !emit(&mut sink, preview, pic, &mut written, frames, verbose)? {
                        complete = false;
                        break 'samples;
                    }
                }
            }
        }
    } else if is_mkv(&args[1]) {
        let data = match std::fs::read(&args[1]) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        let movie = match oc_mkv::Movie::open(&data) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        let track = match movie.video_track() {
            Some(t) => t,
            None => {
                eprintln!("no video track");
                return Err(Failed);
            }
        };
        if track.codec_id != "V_MPEGH/ISO/HEVC" {
            eprintln!("video track is {}, not HEVC", track.codec_id);
            return Err(Failed);
        }
        let hvcc = match oc_mp4::hvcc::HvcC::parse(&track.codec_private) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("bad HEVCCodecPrivate: {}", e);
                return Err(Failed);
            }
        };
        for (nal_type, _complete, nalus) in &hvcc.arrays {
            for nal in nalus {
                if let Err(e) = decoder.decode_frame(nal) {
                    eprintln!("parameter set array {} ({} bytes): {}", nal_type, nal.len(), e);
                    return Err(Failed);
                }
            }
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => {
                eprintln!("video track missing from track list");
                return Err(Failed);
            }
        };
        let ls = hvcc.length_size();
        let mut frame_decoder = match movie.frame_decoder(tix) {
            Ok(decoder) => decoder,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        'mkv_samples: for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix && !s.discardable)
        {
            let frame = match frame_decoder.decode(sample.stored) {
                Ok(frame) => frame,
                Err(e) => {
                    eprintln!("sample {}: {}", idx, e);
                    return Err(Failed);
                }
            };
            let mut pos = 0usize;
            while pos + ls <= frame.len() {
                let mut nlen = 0usize;
                for &b in &frame[pos..pos + ls] {
                    nlen = (nlen << 8) | b as usize;
                }
                pos += ls;
                if pos + nlen > frame.len() {
                    eprintln!("sample {}: truncated NAL", idx);
                    return Err(Failed);
                }
                let nal = &frame[pos..pos + nlen];
                if let Some(verifier) = &mut verifier {
                    verifier.unit(nal);
                }
                let pic = match decoder.decode_frame(nal) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("sample {}: {}", idx, e);
                        return Err(Failed);
                    }
                };
                pos += nlen;
                if let Some(pic) = pic {
                    if let Some(verifier) = &mut verifier {
                        verifier.frame(&pic);
                    }
                    if !emit(&mut sink, preview, pic, &mut written, frames, verbose)? {
                        complete = false;
                        break 'mkv_samples;
                    }
                }
            }
        }
    } else if is_avi(&args[1]) {
        let data = match std::fs::read(&args[1]) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        let movie = match oc_avi::Movie::open(&data) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        let track = match movie.video_track() {
            Some(t) => t,
            None => {
                eprintln!("no video track");
                return Err(Failed);
            }
        };
        if track.codec != oc_avi::Codec::Hevc {
            eprintln!(
                "unsupported AVI video codec {} ({}), not HEVC",
                track.codec_tag,
                track.codec.name()
            );
            return Err(Failed);
        }
        let config = match oc_media::Codec::parse_config(&oc_codecs::hevc::HEVC, track.extradata) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("bad HEVC extradata: {}", e);
                return Err(Failed);
            }
        };
        for parameter_set in &config.parameter_sets {
            if let Err(e) = decoder.decode_frame(parameter_set) {
                eprintln!(
                    "parameter set ({} bytes): {}",
                    parameter_set.len(),
                    e
                );
                return Err(Failed);
            }
        }
        let tix = match movie.track_index(track.number) {
            Some(i) => i,
            None => {
                eprintln!("video track missing from track list");
                return Err(Failed);
            }
        };
        'avi_samples: for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix)
        {
            let units = match oc_media::Codec::split(&oc_codecs::hevc::HEVC, sample.data, config.length_size) {
                Some(u) => u,
                None => {
                    eprintln!("sample {}: unrecognized HEVC framing", idx);
                    return Err(Failed);
                }
            };
            for nal in units {
                if let Some(verifier) = &mut verifier {
                    verifier.unit(nal);
                }
                let pic = match decoder.decode_frame(nal) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("sample {}: {}", idx, e);
                        return Err(Failed);
                    }
                };
                if let Some(pic) = pic {
                    if let Some(verifier) = &mut verifier {
                        verifier.frame(&pic);
                    }
                    if !emit(&mut sink, preview, pic, &mut written, frames, verbose)? {
                        complete = false;
                        break 'avi_samples;
                    }
                }
            }
        }
    } else if is_ts(&args[1]) {
        let data = match std::fs::read(&args[1]) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        let movie = match oc_ts::Movie::open(&data) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{}: {}", args[1], e);
                return Err(Failed);
            }
        };
        let track = match movie.video_track() {
            Some(t) => t,
            None => {
                eprintln!("no video track");
                return Err(Failed);
            }
        };
        if track.codec != oc_ts::Codec::Hevc {
            eprintln!("video track is {}, not HEVC", track.codec.name());
            return Err(Failed);
        }
        let tix = match movie.track_index(track.pid) {
            Some(i) => i,
            None => {
                eprintln!("video track missing from track list");
                return Err(Failed);
            }
        };
        'ts_samples: for (idx, sample) in movie
            .samples
            .iter()
            .enumerate()
            .filter(|(_, s)| s.track == tix)
        {
            for nal in oc_hevc::nal::split_annex_b(&sample.data) {
                if let Some(verifier) = &mut verifier {
                    verifier.unit(nal);
                }
                let pic = match decoder.decode_frame(nal) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("sample {}: {}", idx, e);
                        return Err(Failed);
                    }
                };
                if let Some(pic) = pic {
                    if let Some(verifier) = &mut verifier {
                        verifier.frame(&pic);
                    }
                    if !emit(&mut sink, preview, pic, &mut written, frames, verbose)? {
                        complete = false;
                        break 'ts_samples;
                    }
                }
            }
        }
    } else {
        let data = std::fs::read(&args[1]).expect("cannot read input");
        let mut found = 0usize;
        'nals: for (idx, nal) in oc_hevc::nal::split_annex_b(&data).into_iter().enumerate() {
            found += 1;
            if let Some(verifier) = &mut verifier {
                verifier.unit(nal);
            }
            let pic = match decoder.decode_frame(nal) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("NAL {}: {}", idx, e);
                    return Err(Failed);
                }
            };
            if let Some(pic) = pic {
                if let Some(verifier) = &mut verifier {
                    verifier.frame(&pic);
                }
                if !emit(&mut sink, preview, pic, &mut written, frames, verbose)? {
                    complete = false;
                    break 'nals;
                }
            }
        }
        if found == 0 {
            eprintln!("{}: no Annex-B NAL units", args[1]);
            return Err(Failed);
        }
    }
    if complete {
        let mut rest = decoder.flush();
        while let Some(pic) = rest.next_frame() {
            let pic = match pic {
                Ok(pic) => pic,
                Err(e) => {
                    eprintln!("end of stream: {}", e);
                    return Err(Failed);
                }
            };
            if let Some(verifier) = &mut verifier {
                verifier.frame(&pic);
            }
            if !emit(&mut sink, preview, pic, &mut written, frames, verbose)? {
                break;
            }
        }
    }
    if written == 0 && frames > 0 {
        eprintln!("{}: no picture could be decoded", args[1]);
        return Err(Failed);
    }
    if let Err(e) = sink.finish() {
        eprintln!("finish failed: {}", e);
        return Err(Failed);
    }
    eprintln!("decoded {} pictures", written);
    if let Some(verifier) = verifier {
        let (pictures, matching) = verifier.finish();
        eprintln!("{matching} of {pictures} pictures match an MD5 in the stream");
        if matching < pictures || pictures == 0 {
            return Err(Failed);
        }
    }
    if stats {
        let t = decoder.timings;
        let n = written.max(1) as f64;
        eprintln!(
            "fps {:.3}  per picture: parse {:.1} ms, deblock {:.1} ms, sao {:.1} ms, total {:.1} ms",
            stream_fps,
            t.parse_ns as f64 / 1e6 / n,
            t.deblock_ns as f64 / 1e6 / n,
            t.sao_ns as f64 / 1e6 / n,
            t.total_ns() as f64 / 1e6 / n,
        );
        eprintln!(
            "slice data {:.1} Mbit per picture, {:.2} ns/bit, {:.1} Mbit/s",
            t.bits as f64 / 1e6 / n,
            t.ns_per_bit(),
            if t.ns_per_bit() > 0.0 { 1e3 / t.ns_per_bit() } else { 0.0 },
        );
    }
    Ok(())
}

/// Writes the part to display. All samples take two bytes when those of one
/// component need it. Monochrome pictures have luma only.
fn write_frame<W: Write>(out: &mut W, frame: &DecodedFrame) -> std::io::Result<()> {
    let (sub_w, sub_h) = Picture::subsampling(frame.chroma_format_idc());
    let [left, top, width, height] = frame.window();
    for c in 0..3 {
        let (stride, _) = frame.plane_size(c);
        if stride == 0 {
            continue;
        }
        let (sub_w, sub_h) = if c == 0 { (1, 1) } else { (sub_w, sub_h) };
        let (left, width) = (left / sub_w, width.div_ceil(sub_w));
        let first = top / sub_h * stride;
        let rows = height.div_ceil(sub_h);
        match frame.samples(c) {
            Stored::Bytes(samples) => {
                let samples = &samples[first..first + rows * stride];
                if width == stride {
                    out.write_all(samples)?;
                    continue;
                }
                for row in samples.chunks_exact(stride) {
                    out.write_all(&row[left..left + width])?;
                }
            }
            Stored::Words(samples) => {
                let mut bytes = vec![0; 2 * width];
                for row in samples[first..].chunks_exact(stride).take(rows) {
                    let row = &row[left..left + width];
                    for (to, from) in bytes.chunks_exact_mut(2).zip(row) {
                        to.copy_from_slice(&from.to_le_bytes());
                    }
                    out.write_all(&bytes)?;
                }
            }
        }
    }
    Ok(())
}

/// Resamples one picture to 8 bit 4:2:0 at `dw`x`dh`.
fn preview_planes(pic: &Picture, dw: usize, dh: usize) -> Preview {
    let (cw, ch) = (dw.div_ceil(2), dh.div_ceil(2));
    let mut y = vec![0u8; dw * dh];
    resample(&pic.y, pic.visible_width, pic.visible_height, dw, dh, pic.bit_depth, &mut y);
    if pic.chroma_format_idc == 0 {
        // Without colour.
        return Preview { y, u: vec![128; cw * ch], v: vec![128; cw * ch] };
    }
    let sw = pic.visible_width.div_ceil(pic.sub_w);
    let sh = pic.visible_height.div_ceil(pic.sub_h);
    let mut u = vec![0u8; cw * ch];
    resample(&pic.u, sw, sh, cw, ch, pic.bit_depth_chroma, &mut u);
    let mut v = vec![0u8; cw * ch];
    resample(&pic.v, sw, sh, cw, ch, pic.bit_depth_chroma, &mut v);
    Preview { y, u, v }
}

/// Bilinear resample of one plane to `dw`x`dh`, scaled down to 8 bits.
fn resample(
    plane: &Plane,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    bit_depth: u32,
    out: &mut [u8],
) {
    let shift = bit_depth.saturating_sub(8);
    let stride = plane.width;
    let data = &plane.data;
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).max(0.0);
        let y0 = sy as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).max(0.0);
            let x0 = sx as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let p00 = data[y0 * stride + x0] as f32;
            let p01 = data[y0 * stride + x1] as f32;
            let p10 = data[y1 * stride + x0] as f32;
            let p11 = data[y1 * stride + x1] as f32;
            let top = p00 + (p01 - p00) * fx;
            let bot = p10 + (p11 - p10) * fx;
            let v = top + (bot - top) * fy;
            out[y * dw + x] = ((v as u32) >> shift).min(255) as u8;
        }
    }
}
