//! ocaudio: decode an AAC (ADTS, MP4, Matroska, AVI or MPEG-TS), MP3 (raw, MP4,
//! Matroska, AVI or MPEG-TS), Vorbis (Ogg or Matroska), Apple Lossless (MP4,
//! QuickTime, Matroska or CAF), PCM AVI or CAF, or WAVE file to WAVE or float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default, except that
//! Apple Lossless and integers in CAF files keep their bit depth and every sample
//! its exact value.  With `--raw` the interleaved `f32` samples are written
//! little-endian instead, which is what the regression suite compares against
//! FFmpeg.
//!
//! A damaged packet becomes silence of its length, and of a file that was cut off
//! the whole packets are decoded.  Both are reported, and then the exit code is 3.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use oc_aac::{AdtsReader, Decoder};
use oc_cli::sound::Played;
use oc_wav::{Format, Wav};

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.mp4|input.m4a|input.caf|input.mkv|input.avi|input.ts|input.ogg|input.wav> <output.wav|output.f32> [--raw]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut raw = false;
    for arg in &args[2..] {
        match arg.as_str() {
            "--raw" => raw = true,
            _ => return usage(),
        }
    }

    match convert(&args[0], &args[1], raw) {
        Ok(Some(played)) if played.is_whole() => return ExitCode::SUCCESS,
        Ok(Some(_)) => return ExitCode::from(3),
        Ok(None) => {}
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    }
    // The others need the whole file.
    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let wav = match decode(&data) {
        Ok(wav) => wav,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "{}: {} Hz, {} channel(s), {} frames, {:?}",
        args[0],
        wav.sample_rate,
        wav.channels,
        wav.frames(),
        wav.format
    );

    let bytes = if raw {
        let mut out = Vec::with_capacity(wav.samples.len() * 4);
        for sample in &wav.samples {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    } else {
        wav.to_pcm16_bytes()
    };
    if let Err(error) = fs::write(&args[1], &bytes) {
        eprintln!("{}: {error}", args[1]);
        return ExitCode::FAILURE;
    }
    if is_incomplete(&args[0], &data) {
        eprintln!("{}: {LEFT_OUT}", args[0]);
        return ExitCode::from(3);
    }
    ExitCode::SUCCESS
}

const LEFT_OUT: &str = "a part of the file is damaged or missing and was left out";

/// Whether the container of MP3 or Vorbis is not all there.
fn is_incomplete(path: &str, data: &[u8]) -> bool {
    if oc_mkv::is_mkv(data) {
        let movie = fs::File::open(path).ok().map(oc_mkv::IndexedMovie::open_file);
        return matches!(movie, Some(Ok(movie)) if movie.is_damaged());
    }
    let movie = oc_mp4::parse(data).ok();
    let track = movie.as_ref().and_then(|movie| movie.audio_track());
    track.is_some_and(|track| track.missing > 0)
}

/// Converts a file of the formats that are decoded packet by packet. `None` is
/// for all others.
fn convert(input: &str, output: &str, raw: bool) -> Result<Option<Played>, String> {
    let file = fs::File::open(input).map_err(|error| error.to_string())?;
    let Some(mut track) = oc_cli::sound::open(Box::new(file))? else {
        return Ok(None);
    };
    // The input is read while the output is written.
    let same = fs::canonicalize(output).ok() == fs::canonicalize(input).ok();
    if same {
        return Err("the output would overwrite the input".into());
    }
    let played = track.write(Path::new(output), raw)?;
    eprintln!(
        "{input}: {} in {}, {} Hz, {} channel(s), {} frames",
        track.codec.name(),
        track.container,
        track.sample_rate,
        track.channels,
        played.frames
    );
    if let Some(error) = &played.first_error {
        match played.damaged {
            0 => eprintln!("{input}: decoding ended at {error}"),
            n => eprintln!("{input}: {n} damaged packet(s) became silence, the first is {error}"),
        }
    }
    if played.missing > 0 {
        let count = played.missing;
        eprintln!("{input}: the file was cut off, {count} packet(s) are missing at the end");
    }
    if played.left_out {
        eprintln!("{input}: {LEFT_OUT}");
    }
    Ok(Some(played))
}

fn decode(data: &[u8]) -> Result<Wav, String> {
    if oc_avi::is_avi(data) {
        return decode_avi(data);
    }
    if oc_mkv::is_mkv(data) {
        return decode_mkv(data);
    }
    // An ISO BMFF file starts with a `ftyp` box at offset 4.  Peak on the
    // major brand to tell it from anything else that begins with a size.
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        return decode_mp4(data);
    }
    if oc_ts::is_ts(data) {
        return decode_ts(data);
    }
    if oc_vorbis::ogg::is_ogg(data) {
        return decode_ogg(data);
    }
    if oc_mp3::next_frame(data, oc_mp3::skip_id3v2(data)).is_some() {
        return Ok(from_mpeg(oc_mp3::decode(data).map_err(|error| error.to_string())?));
    }
    decode_adts(data)
}

/// The part of MPEG audio that is to be played.
fn from_mpeg(pcm: oc_mp3::Pcm) -> Wav {
    Wav {
        channels: pcm.channels as u16,
        sample_rate: pcm.sample_rate,
        format: Format::F32,
        samples: pcm.trimmed().to_vec(),
    }
}

/// Decode an MPEG audio track (.mp3 / mp3  sample entry) of an MP4 file.
fn decode_mp4_mpeg_audio(data: &[u8], track: &oc_mp4::Track) -> Result<Wav, String> {
    let mut joined: Vec<u8> = Vec::new();
    for (offset, size) in track.sample_table() {
        let start = offset as usize;
        let end = start
            .checked_add(size as usize)
            .filter(|&end| end <= data.len())
            .ok_or_else(|| format!("sample at {offset} runs past the end of the file"))?;
        joined.extend_from_slice(&data[start..end]);
    }
    let pcm = oc_mp3::decode(&joined).map_err(|error| error.to_string())?;
    eprintln!(
        "decoded {} MPEG audio sample(s) from track {}",
        pcm.frames(),
        track.id
    );
    Ok(Wav {
        channels: pcm.channels as u16,
        sample_rate: pcm.sample_rate,
        format: Format::F32,
        samples: pcm.samples,
    })
}

/// Decode the MPEG audio track of an MP4/M4A file.  AAC and Apple Lossless are
/// decoded packet by packet instead.
fn decode_mp4(data: &[u8]) -> Result<Wav, String> {
    let movie = oc_mp4::parse(data).map_err(|error| error.to_string())?;
    let track = movie
        .audio_track()
        .ok_or_else(|| "MP4 has no audio track".to_string())?;
    let entry = track
        .sample_entry
        .as_ref()
        .ok_or_else(|| "audio track has no sample entry".to_string())?;
    // MPEG audio has entries of its own, or one for AAC that says so inside.
    if !entry.is_mpeg_audio() {
        return Err(format!("unsupported audio sample entry {}", entry.codec_name()));
    }
    decode_mp4_mpeg_audio(data, track)
}

fn decode_adts(data: &[u8]) -> Result<Wav, String> {
    let mut reader = AdtsReader::new(data);
    let mut decoder: Option<Decoder> = None;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut samples: Vec<f32> = Vec::new();
    let mut frames = 0usize;
    while let Some(frame) = reader.next_frame() {
        let (payload, header) = frame.map_err(|error| error.to_string())?;
        if decoder.is_none() {
            decoder = Some(Decoder::new(header.config).map_err(|error| error.to_string())?);
            channels = header.config.channels as u16;
            sample_rate = header.config.sample_rate;
        }
        let decoder = decoder.as_mut().unwrap();
        decoder
            .decode_frame(payload, &mut samples)
            .map_err(|error| error.to_string())?;
        frames += 1;
    }
    if decoder.is_none() {
        return Err("no ADTS frames found".to_string());
    }
    eprintln!("decoded {frames} ADTS frame(s)");
    Ok(Wav {
        channels,
        sample_rate,
        format: Format::F32,
        samples,
    })
}
/// Decode an Ogg/Vorbis file with oc-vorbis (chained streams included).
fn decode_ogg(data: &[u8]) -> Result<Wav, String> {
    let pcm = oc_vorbis::decode_ogg(data).map_err(|error| error.to_string())?;
    eprintln!(
        "decoded {} Vorbis sample(s) from Ogg (vendor {:?})",
        pcm.frames(),
        pcm.vendor
    );
    Ok(Wav {
        channels: pcm.channels as u16,
        sample_rate: pcm.sample_rate,
        format: Format::F32,
        samples: pcm.wave_ordered_samples(),
    })
}

/// Decode the MP3 or Vorbis track of a Matroska file.
fn decode_mkv(data: &[u8]) -> Result<Wav, String> {
    let movie = oc_mkv::Movie::open(data).map_err(|error| error.to_string())?;
    let track = movie
        .audio_track()
        .ok_or_else(|| "Matroska has no audio track".to_string())?;
    let tix = movie
        .track_index(track.number)
        .ok_or_else(|| "audio track not in track list".to_string())?;
    match track.codec_id.as_str() {
        "A_MPEG/L3" => {
            let mut joined: Vec<u8> = Vec::new();
            for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
                joined.extend_from_slice(sample.data);
            }
            let pcm = oc_mp3::decode(&joined).map_err(|error| error.to_string())?;
            // Present the gapless-trimmed span, as ocmp3decode does by
            // default.  When the stream carries no Xing gapless info,
            // fall back to the Matroska CodecDelay.
            let mut samples = pcm.trimmed().to_vec();
            if samples.len() == pcm.samples.len() && track.codec_delay_ns > 0 {
                let delay = (track.codec_delay_ns as f64 * pcm.sample_rate as f64 / 1e9)
                    .round() as usize
                    * pcm.channels;
                let n = samples.len();
                samples = samples.into_iter().skip(delay.min(n)).collect();
            }
            Ok(Wav {
                channels: pcm.channels as u16,
                sample_rate: pcm.sample_rate,
                format: Format::F32,
                samples,
            })
        }
        "A_VORBIS" => {
            // CodecPrivate is the packed header configuration (RFC 5215
            // section 3.1.1): the identification, comment and setup
            // packets, then one packet per frame.
            let headers =
                oc_vorbis::parse_packed_headers(track.codec_private).map_err(|e| e.to_string())?;
            if headers.len() != 3 {
                return Err(format!(
                    "Matroska A_VORBIS CodecPrivate carries {} header(s), expected 3",
                    headers.len()
                ));
            }
            let mut decoder = oc_vorbis::Decoder::from_headers(headers[0], headers[1], headers[2])
                .map_err(|e| e.to_string())?;
            let mut samples: Vec<f32> = Vec::new();
            let mut frames = 0usize;
            // Matroska carries the end-of-stream padding as BlockGroup
            // DiscardPadding (positive = drop from the tail, negative =
            // drop from the front).  Vorbis has no encoder priming delay,
            // so CodecDelay is only the seek pre-roll and is not trimmed.
            let mut discard_ns: i64 = 0;
            for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
                let produced = decoder
                    .decode_packet(sample.data)
                    .map_err(|error| format!("sample {frames}: {error}"))?;
                samples.extend_from_slice(&produced);
                if sample.discard_padding_ns != 0 {
                    discard_ns = discard_ns.saturating_add(sample.discard_padding_ns);
                }
                frames += 1;
            }
            let info = decoder
                .info()
                .ok_or_else(|| "Vorbis headers missing identification".to_string())?;
            eprintln!("decoded {frames} Matroska Vorbis sample(s)");
            let pcm = oc_vorbis::Pcm {
                sample_rate: info.sample_rate,
                channels: info.channels,
                samples,
                vendor: decoder.vendor().to_string(),
                comments: decoder.comments().to_vec(),
            };
            let mut samples = pcm.wave_ordered_samples();
            let pad = (discard_ns as f64 * pcm.sample_rate as f64 / 1e9).round() as i64
                * pcm.channels as i64;
            if pad > 0 {
                let keep = samples.len().saturating_sub(pad as usize);
                samples.truncate(keep);
            } else if pad < 0 {
                let skip = (-pad) as usize;
                let n = samples.len();
                samples = samples.into_iter().skip(skip.min(n)).collect();
            }
            Ok(Wav {
                channels: pcm.channels as u16,
                sample_rate: pcm.sample_rate,
                format: Format::F32,
                samples,
            })
        }
        other => Err(format!("unsupported Matroska audio codec {other}")),
    }
}

/// Decode the audio track of an AVI file (AAC, MP3/MPEG audio, or PCM/float).
fn decode_avi(data: &[u8]) -> Result<Wav, String> {
    let movie = oc_avi::Movie::open(data).map_err(|error| error.to_string())?;
    let track = movie
        .audio_track()
        .ok_or_else(|| "AVI has no audio track".to_string())?;
    let tix = movie
        .track_index(track.number)
        .ok_or_else(|| "audio track not in track list".to_string())?;
    match track.codec {
        oc_avi::Codec::Aac => {
            if track.extradata.is_empty() {
                return Err("AVI AAC track has no AudioSpecificConfig".to_string());
            }
            let config = oc_aac::parse_audio_specific_config(track.extradata)
                .map_err(|error| error.to_string())?;
            let mut decoder = Decoder::new(config).map_err(|error| error.to_string())?;
            let mut samples: Vec<f32> = Vec::new();
            let mut frames = 0usize;
            for sample in movie.samples.iter().filter(|s| s.track == tix) {
                decoder
                    .decode_frame(sample.data, &mut samples)
                    .map_err(|error| format!("sample {frames}: {error}"))?;
                frames += 1;
            }
            eprintln!("decoded {frames} AVI AAC sample(s)");
            Ok(Wav {
                channels: config.channels as u16,
                sample_rate: config.sample_rate,
                format: Format::F32,
                samples,
            })
        }
        oc_avi::Codec::Mp3 | oc_avi::Codec::MpegAudio => {
            let mut joined: Vec<u8> = Vec::new();
            for sample in movie.samples.iter().filter(|s| s.track == tix) {
                joined.extend_from_slice(sample.data);
            }
            let pcm = oc_mp3::decode(&joined).map_err(|error| error.to_string())?;
            eprintln!("decoded {} MPEG audio frame(s) from AVI", pcm.frames());
            Ok(Wav {
                channels: pcm.channels as u16,
                sample_rate: pcm.sample_rate,
                format: Format::F32,
                samples: pcm.trimmed().to_vec(),
            })
        }
        oc_avi::Codec::Pcm | oc_avi::Codec::IeeeFloat => {
            let mut audio: Vec<u8> = Vec::new();
            for sample in movie.samples.iter().filter(|s| s.track == tix) {
                audio.extend_from_slice(sample.data);
            }
            let fmt = track.format;
            let fmt_pad = fmt.len() & 1;
            let data_pad = audio.len() & 1;
            let riff_size = 4usize
                .checked_add(8 + fmt.len() + fmt_pad)
                .and_then(|v| v.checked_add(8 + audio.len() + data_pad))
                .ok_or_else(|| "AVI PCM audio is too large".to_string())?;
            if riff_size > u32::MAX as usize {
                return Err("AVI PCM audio is too large for a WAVE header".to_string());
            }
            let mut wav = Vec::with_capacity(8 + riff_size);
            wav.extend_from_slice(b"RIFF");
            wav.extend_from_slice(&(riff_size as u32).to_le_bytes());
            wav.extend_from_slice(b"WAVE");
            wav.extend_from_slice(b"fmt ");
            wav.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
            wav.extend_from_slice(fmt);
            if fmt_pad != 0 {
                wav.push(0);
            }
            wav.extend_from_slice(b"data");
            wav.extend_from_slice(&(audio.len() as u32).to_le_bytes());
            wav.extend_from_slice(&audio);
            if data_pad != 0 {
                wav.push(0);
            }
            eprintln!("decoded AVI {} track ({})", track.codec_tag, track.codec.name());
            Wav::parse(&wav).map_err(|error| error.to_string())
        }
        other => {
            if other.name() == "unknown" {
                Err(format!("unsupported AVI audio codec {}", track.codec_tag))
            } else {
                Err(format!(
                    "unsupported AVI audio codec {} ({})",
                    track.codec_tag,
                    other.name()
                ))
            }
        }
    }
}

/// Decode the audio track of an MPEG-TS file (AAC ADTS or MPEG audio).
fn decode_ts(data: &[u8]) -> Result<Wav, String> {
    let movie = oc_ts::Movie::open(data).map_err(|error| error.to_string())?;
    let track = movie
        .audio_track()
        .ok_or_else(|| "MPEG-TS has no audio track".to_string())?;
    let tix = movie
        .track_index(track.pid)
        .ok_or_else(|| "audio track not in track list".to_string())?;
    match track.codec {
        oc_ts::Codec::AacAdts => {
            let mut joined: Vec<u8> = Vec::new();
            for sample in movie.track_samples(tix) {
                joined.extend_from_slice(&sample.data);
            }
            decode_adts(&joined)
        }
        oc_ts::Codec::Mpeg1Audio | oc_ts::Codec::Mpeg2Audio => {
            let mut joined: Vec<u8> = Vec::new();
            for sample in movie.track_samples(tix) {
                joined.extend_from_slice(&sample.data);
            }
            let pcm = oc_mp3::decode(&joined).map_err(|error| error.to_string())?;
            eprintln!("decoded {} MPEG audio frame(s) from MPEG-TS", pcm.frames());
            Ok(Wav {
                channels: pcm.channels as u16,
                sample_rate: pcm.sample_rate,
                format: Format::F32,
                samples: pcm.trimmed().to_vec(),
            })
        }
        other => Err(format!("unsupported MPEG-TS audio codec {}", other.name())),
    }
}
