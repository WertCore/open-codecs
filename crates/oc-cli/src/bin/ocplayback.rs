//! ocplayback: demux and decode an MP4/MKV/WAV with the oc-player core.
//!
//! Writes raw planar YUV (8-bit or little-endian u16), interleaved f32 PCM,
//! or RGBA frames, and prints per-frame/per-chunk timing.

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;

use oc_player::Player;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocplayback <input> [info] [--video out.yuv] [--audio out.f32] [--rgba out.rgba] \
         [--frames N] [--audio-frames N] [--timing] [--seek-ns T]"
    );
    ExitCode::from(2)
}

fn fail(message: impl std::fmt::Display) -> ExitCode {
    eprintln!("ocplayback: {message}");
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return usage();
    }
    let mut input = String::new();
    let mut video_out: Option<String> = None;
    let mut audio_out: Option<String> = None;
    let mut rgba_out: Option<String> = None;
    let mut frames = usize::MAX;
    let mut audio_frames = usize::MAX;
    let mut timing = false;
    let mut seek_ns: Option<i64> = None;
    let mut show_info = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--video" => {
                i += 1;
                if i >= args.len() {
                    return usage();
                }
                video_out = Some(args[i].clone());
            }
            "--audio" => {
                i += 1;
                if i >= args.len() {
                    return usage();
                }
                audio_out = Some(args[i].clone());
            }
            "--rgba" => {
                i += 1;
                if i >= args.len() {
                    return usage();
                }
                rgba_out = Some(args[i].clone());
            }
            "--frames" => {
                i += 1;
                if i >= args.len() {
                    return usage();
                }
                match args[i].parse::<usize>() {
                    Ok(n) => frames = n,
                    Err(_) => return usage(),
                }
            }
            "--audio-frames" => {
                i += 1;
                if i >= args.len() {
                    return usage();
                }
                match args[i].parse::<usize>() {
                    Ok(n) => audio_frames = n,
                    Err(_) => return usage(),
                }
            }
            "--timing" => timing = true,
            "--seek-ns" => {
                i += 1;
                if i >= args.len() {
                    return usage();
                }
                match args[i].parse::<i64>() {
                    Ok(n) => seek_ns = Some(n),
                    Err(_) => return usage(),
                }
            }
            "info" => show_info = true,
            other if input.is_empty() && !other.starts_with("--") => input = other.to_string(),
            _ => return usage(),
        }
        i += 1;
    }
    if input.is_empty() {
        return usage();
    }
    let mut player = match Player::open(&input) {
        Ok(player) => player,
        Err(error) => return fail(format!("{input}: {error}")),
    };
    if show_info {
        let info = player.info();
        println!("container: {}", info.container);
        println!("duration: {:.3} s", info.duration_ns as f64 / 1e9);
        if let Some(video) = &info.video {
            println!(
                "video: {} {}x{} {:.3} fps",
                video.codec, video.width, video.height, video.fps
            );
        }
        if let Some(audio) = &info.audio {
            println!(
                "audio: {} {} Hz {} ch",
                audio.codec, audio.sample_rate, audio.channels
            );
        }
    }
    if let Some(seek) = seek_ns {
        if let Err(error) = player.seek(seek) {
            return fail(format!("seek: {error}"));
        }
    }
    let mut video_bytes: Vec<u8> = Vec::new();
    let mut rgba_bytes: Vec<u8> = Vec::new();
    let mut audio_bytes: Vec<u8> = Vec::new();
    let mut video_count = 0usize;
    if video_out.is_some() || rgba_out.is_some() {
        loop {
            if video_count >= frames {
                break;
            }
            match player.next_video_frame() {
                Ok(Some(frame)) => {
                    if timing {
                        println!(
                            "v {} {} {}x{}",
                            frame.pts_ns,
                            frame.duration_ns,
                            frame.width(),
                            frame.height()
                        );
                    }
                    if video_out.is_some() {
                        video_bytes.extend_from_slice(&frame.to_planar());
                    }
                    if rgba_out.is_some() {
                        rgba_bytes.extend_from_slice(&frame.to_rgba());
                    }
                    video_count += 1;
                }
                Ok(None) => break,
                Err(error) => return fail(format!("video: {error}")),
            }
        }
    }
    let mut audio_count = 0usize;
    if audio_out.is_some() {
        loop {
            if audio_count >= audio_frames {
                break;
            }
            let want = (audio_frames - audio_count).min(4096);
            match player.next_audio(want) {
                Ok(Some(chunk)) => {
                    if timing {
                        println!(
                            "a {} {} {}",
                            chunk.pts_ns,
                            chunk.frames(),
                            chunk.channels
                        );
                    }
                    for &sample in &chunk.samples {
                        audio_bytes.extend_from_slice(&sample.to_le_bytes());
                    }
                    audio_count += chunk.frames();
                }
                Ok(None) => break,
                Err(error) => return fail(format!("audio: {error}")),
            }
        }
    }
    if let Some(path) = video_out {
        if let Err(error) = fs::write(&path, &video_bytes) {
            return fail(format!("{path}: {error}"));
        }
        eprintln!(
            "wrote {video_count} video frame(s) ({} bytes) -> {path}",
            video_bytes.len()
        );
    }
    if let Some(path) = rgba_out {
        if let Err(error) = fs::write(&path, &rgba_bytes) {
            return fail(format!("{path}: {error}"));
        }
        eprintln!(
            "wrote {video_count} RGBA frame(s) ({} bytes) -> {path}",
            rgba_bytes.len()
        );
    }
    if let Some(path) = audio_out {
        if let Err(error) = fs::write(&path, &audio_bytes) {
            return fail(format!("{path}: {error}"));
        }
        eprintln!(
            "wrote {audio_count} audio frame(s) ({} bytes) -> {path}",
            audio_bytes.len()
        );
    }
    let _ = std::io::stdout().flush();
    match (player.lost_pictures(), player.lost_audio()) {
        (0, 0) => ExitCode::SUCCESS,
        (pictures, audio) => fail(format!(
            "{pictures} picture(s) and {audio} audio sample(s) could not be decoded"
        )),
    }
}
