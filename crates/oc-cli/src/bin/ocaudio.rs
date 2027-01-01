//! ocaudio: decode an AAC (ADTS, MP4, Matroska, AVI or MPEG-TS), MP3 (raw,
//! Matroska, AVI or MPEG-TS), Vorbis (Ogg or Matroska), PCM AVI or WAVE
//! file to WAVE or float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default.  With
//! `--raw` the interleaved `f32` samples are written little-endian instead,
//! which is what the regression suite compares against FFmpeg.
//!
//! DTS and DTS-HD decode from raw streams, `.dtshd`, WAVE, Matroska, MP4 and
//! MPEG-TS files; Master Audio keeps its bit depth.  `--core` decodes only the
//! core of such a stream.

use std::env;
use std::fs;
use std::process::ExitCode;

use oc_aac::{AdtsReader, Decoder};
use oc_wav::{Format, Wav};

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.mp4|input.m4a|input.mkv|input.avi|input.ts|input.ogg|input.wav> <output.wav|output.f32> [--raw]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("DTS files (.dts, .dtshd and all of the containers) also take [--core]");
        return usage();
    }
    let mut raw = false;
    let mut dts = oc_dts::Options::default();
    for arg in &args[2..] {
        match arg.as_str() {
            "--raw" => raw = true,
            "--core" => dts.core_only = true,
            _ => return usage(),
        }
    }

    let data = match fs::read(&args[0]) {
        Ok(data) => {
            if let Some(code) = write_dts(&args, &data, raw, dts) {
                return code;
            }
            data
        }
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
    ExitCode::SUCCESS
}

/// Decodes a DTS file; `None` if this is not one.
fn write_dts(
    args: &[String],
    data: &[u8],
    raw: bool,
    options: oc_dts::Options,
) -> Option<ExitCode> {
    let result = match oc_cli::dts::find(data) {
        Ok(None) => return None,
        Ok(Some(track)) => track
            .write(args[1].as_ref(), raw, options)
            .map(|summary| report_dts(&args[0], track.container, &summary)),
        Err(error) => Err(error),
    };
    Some(match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            ExitCode::FAILURE
        }
    })
}

fn report_dts(name: &str, container: &str, summary: &oc_cli::dts::Summary) {
    let info = &summary.info;
    let lossless = if info.lossless { ", lossless" } else { "" };
    eprintln!("{name}: {info}{lossless}, in {container}, {} frames", summary.samples);
    if info.source_rate > info.sample_rate {
        eprintln!(
            "{name}: the source has {} Hz; only the band that {} Hz can hold is decoded",
            info.source_rate, info.sample_rate
        );
    }
    if info.beyond {
        eprintln!("{name}: only the channel bed is decoded; the stream has more (DTS:X)");
    }
    if summary.failed + summary.partial > 0 {
        eprintln!(
            "{name}: of {} access units, {} did not decode and {} only in part",
            summary.units, summary.failed, summary.partial
        );
    }
    if let Some(error) = &summary.first_error {
        eprintln!("{name}: {error}");
    }
}

fn decode(data: &[u8]) -> Result<Wav, String> {
    if data.len() >= 12 && &data[0..4] == b"RIFF" {
        if &data[8..12] == b"WAVE" {
            return Wav::parse(data).map_err(|error| error.to_string());
        }
        if oc_avi::is_avi(data) {
            return decode_avi(data);
        }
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
    decode_adts(data)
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
/// Decode the AAC audio track of an MP4/M4A file.
///
/// The demuxer gives us sample offsets and sizes; the codec configuration
/// comes from the `esds` descriptor rather than from an ADTS header, so the
/// decoder is built once up front and every sample is fed to it directly.
fn decode_mp4(data: &[u8]) -> Result<Wav, String> {
    let movie = oc_mp4::parse(data).map_err(|error| error.to_string())?;
    let track = movie
        .audio_track()
        .ok_or_else(|| "MP4 has no audio track".to_string())?;
    let entry = track
        .sample_entry
        .as_ref()
        .ok_or_else(|| "audio track has no sample entry".to_string())?;
    if !entry.is_mpeg_audio() {
        return Err(format!("unsupported audio sample entry {}", entry.codec_name()));
    }
    // An .mp3 / mp3  sample entry carries MPEG audio frames, not an AAC
    // AudioSpecificConfig: route those to oc-mp3 instead of parsing esds as
    // AAC.
    if entry.fourcc == *b".mp3" || entry.fourcc == *b"mp3 " {
        return decode_mp4_mpeg_audio(data, track);
    }
    let asc = entry
        .audio_specific_config()
        .ok_or_else(|| "audio sample entry has no AudioSpecificConfig".to_string())?;
    let config = oc_aac::parse_audio_specific_config(asc).map_err(|e| e.to_string())?;
    let mut decoder = Decoder::new(config).map_err(|error| error.to_string())?;

    let mut samples: Vec<f32> = Vec::new();
    let mut frames = 0usize;
    for (offset, size) in track.sample_table() {
        let start = offset as usize;
        let end = start
            .checked_add(size as usize)
            .filter(|&end| end <= data.len())
            .ok_or_else(|| format!("sample at {offset} runs past the end of the file"))?;
        decoder
            .decode_frame(&data[start..end], &mut samples)
            .map_err(|error| format!("sample {frames}: {error}"))?;
        frames += 1;
    }
    eprintln!(
        "decoded {frames} MP4 sample(s) from {} track {}",
        entry.codec_name(),
        track.id
    );

    // An AAC encoder's priming samples sit in the first frames and are
    // announced by a composition offset, so playback starts at that
    // timestamp.  Dropping the same span here is what makes our output the
    // same length as a player's; without it the file has a silent lead-in.
    let start = track.first_pts() as usize * config.channels;
    let presented = track.presented_duration() as usize * config.channels;
    let start = start.min(samples.len());
    let end = (start + presented).min(samples.len());
    let trimmed = samples[start..end].to_vec();

    Ok(Wav {
        channels: config.channels as u16,
        sample_rate: config.sample_rate,
        format: Format::F32,
        samples: trimmed,
    })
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

/// Decode the audio track of a Matroska file (AAC from its
/// AudioSpecificConfig CodecPrivate, or MP3 frames concatenated).
fn decode_mkv(data: &[u8]) -> Result<Wav, String> {
    let movie = oc_mkv::Movie::open(data).map_err(|error| error.to_string())?;
    let track = movie
        .audio_track()
        .ok_or_else(|| "Matroska has no audio track".to_string())?;
    let tix = movie
        .track_index(track.number)
        .ok_or_else(|| "audio track not in track list".to_string())?;
    match track.codec_id.as_str() {
        "A_AAC" => {
            let config = oc_aac::parse_audio_specific_config(track.codec_private)
                .map_err(|error| error.to_string())?;
            let mut decoder = Decoder::new(config).map_err(|error| error.to_string())?;
            let mut samples: Vec<f32> = Vec::new();
            let mut frames = 0usize;
            for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
                decoder
                    .decode_frame(sample.data, &mut samples)
                    .map_err(|error| format!("sample {frames}: {error}"))?;
                frames += 1;
            }
            eprintln!("decoded {frames} Matroska AAC sample(s)");
            // Matroska carries the encoder delay as CodecDelay (no
            // composition offset like MP4): drop that many samples
            // per channel from the front, as players do.
            let delay = (track.codec_delay_ns as f64 * config.sample_rate as f64 / 1e9)
                .round() as usize
                * config.channels as usize;
            let n = samples.len();
            let samples = samples.into_iter().skip(delay.min(n)).collect();
            Ok(Wav {
                channels: config.channels as u16,
                sample_rate: config.sample_rate,
                format: Format::F32,
                samples,
            })
        }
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
