//! ocaudio: decode an AAC (ADTS, MP4, Matroska or MPEG-TS), MP3 (raw,
//! Matroska or MPEG-TS), Apple Lossless (MP4, QuickTime, Matroska or CAF) or
//! WAVE file to WAVE or float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default, except that
//! Apple Lossless keeps its bit depth and every sample its exact value.  With
//! `--raw` the interleaved `f32` samples are written little-endian instead,
//! which is what the regression suite compares against FFmpeg.

use std::env;
use std::fs;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::process::ExitCode;

use oc_aac::{AdtsReader, Decoder};
use oc_wav::{Format, Wav};

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.mp4|input.m4a|input.caf|input.mkv|input.ts|input.wav> <output.wav|output.f32> [--raw]");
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

    let data = match fs::read(&args[0]) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match oc_cli::alac::find(&data).and_then(|track| match track {
        Some(track) => write_alac(&args[0], &track, &args[1], raw).map(Some),
        None => Ok(None),
    }) {
        Ok(Some(())) => return ExitCode::SUCCESS,
        Ok(None) => {}
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    }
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

/// Decode an Apple Lossless track into a WAVE file of its own bit depth, or
/// with `raw` into floats.  The file grows as packets are decoded; what comes
/// before a damaged packet stays in it.
fn write_alac(
    input: &str,
    track: &oc_cli::alac::Track<'_>,
    output: &str,
    raw: bool,
) -> Result<(), String> {
    let config = &track.config;
    let (depth, channels) = (config.bit_depth, config.channels as u16);
    let header = |len| {
        oc_wav::pcm_header(channels, config.sample_rate, depth, config.channel_mask(), len)
            .map_err(|error| error.to_string())
    };
    let failed = |error: io::Error| format!("{output}: {error}");
    // Not before the first packet turned out to be good.
    let create = || -> io::Result<BufWriter<fs::File>> {
        let mut file = BufWriter::new(fs::File::create(output)?);
        if !raw {
            let header = header(0).map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            file.write_all(&header)?;
        }
        Ok(file)
    };
    let mut out: Option<BufWriter<fs::File>> = None;
    let mut bytes = Vec::new();
    let mut written = 0u64;
    let decoded = track.decode(|samples| {
        let file = match &mut out {
            Some(file) => file,
            none => none.insert(create()?),
        };
        bytes.clear();
        if raw {
            let scale = 1.0 / (1u64 << (depth - 1)) as f32;
            bytes.extend(samples.iter().flat_map(|&s| (s as f32 * scale).to_le_bytes()));
        } else {
            oc_wav::pack_pcm(samples, depth, &mut bytes);
        }
        written += bytes.len() as u64;
        file.write_all(&bytes)
    });
    if out.is_none() && decoded.is_ok() {
        out = Some(create().map_err(failed)?);
    }
    if let Some(mut file) = out {
        if !raw {
            if written % 2 != 0 {
                file.write_all(&[0]).map_err(failed)?;
            }
            file.seek(SeekFrom::Start(0)).map_err(failed)?;
            file.write_all(&header(written)?).map_err(failed)?;
        }
        file.flush().map_err(failed)?;
    }
    eprintln!(
        "{input}: ALAC in {}, {} Hz, {channels} channel(s), {depth} bits, {} frames",
        track.container, config.sample_rate, decoded?
    );
    Ok(())
}

fn decode(data: &[u8]) -> Result<Wav, String> {
    if data.len() >= 12 && &data[0..4] == b"RIFF" {
        return Wav::parse(data).map_err(|error| error.to_string());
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
        other => Err(format!("unsupported Matroska audio codec {other}")),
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
