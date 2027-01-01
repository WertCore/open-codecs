//! ocaudio: decode an AAC (ADTS, MP4, Matroska, AVI or MPEG-TS), MP3 (raw, MP4,
//! Matroska, AVI or MPEG-TS), Vorbis (Ogg or Matroska), Apple Lossless (MP4,
//! QuickTime, Matroska or CAF), DTS (raw, `.dtshd`, WAVE, MP4, Matroska, AVI,
//! MPEG-TS or MPEG program stream), AC-3 or E-AC-3 (the same and QuickTime),
//! PCM AVI or CAF, or WAVE file to WAVE or float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default, except that
//! Apple Lossless, DTS-HD Master Audio and integers in CAF files keep their bit
//! depth and every sample its exact value.  With `--raw` the interleaved `f32` samples are written
//! little-endian instead, which is what the regression suite compares against
//! FFmpeg.
//!
//! A damaged packet becomes silence of its length, and of a file that was cut off
//! the whole packets are decoded.  Both are reported, and then the exit code is 3.
//!
//! `--core` decodes only the core of DTS, as the first decoders did.
//!
//! For AC-3 and E-AC-3 all channels come out, with the dynamic range that the encoder
//! asks for. `--drc off` leaves it as it was, and `--drc heavy` makes it small.
//! `--dialnorm` makes speech as loud in all streams. `--downmix stereo` or `matrix`
//! (for a surround decoder) makes two channels, and `auto` the one of them that the
//! stream prefers. `--programme` is for streams with several. `--no-dither` puts
//! nothing where the encoder asks for noise, and `--ignore-crc` decodes frames whose
//! check sums are wrong.
//!
//! DTS has the same options. It stays as it was without them: `--drc line` uses the
//! gains of the encoder, and `heavy` the same, as there is one kind. `--programme` is
//! the number of an audio asset, and `--presentation` mixes those that the stream says
//! belong together; `ocprobe` lists both.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use oc_aac::{AdtsReader, Decoder};
use oc_ac3::{Compression, Downmix};
use oc_cli::output::check_paths;
use oc_cli::sound::{Codec, Options, Track};
use oc_dts::Downmix as Dts;
use oc_wav::{Format, Wav};

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.mp4|input.m4a|input.caf|input.mkv|input.avi|input.ts|input.ogg|input.dts|input.ac3|input.eac3|input.wav> <output.wav|output.f32> [--raw] [--core] [--drc off|line|heavy] [--dialnorm] [--downmix auto|stereo|matrix] [--programme 0-31] [--presentation 0-31] [--no-dither] [--ignore-crc]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut raw = false;
    let mut options = Options::default();
    let (ac3, dts) = (&mut options.ac3, &mut options.dts);
    let mut rest = args[2..].iter().map(String::as_str);
    while let Some(arg) = rest.next() {
        match arg {
            "--raw" => raw = true,
            "--core" => dts.core_only = true,
            "--dialnorm" => {
                ac3.normalize_dialogue = true;
                dts.normalize_dialogue = true;
            }
            "--no-dither" => ac3.dither = false,
            "--ignore-crc" => ac3.verify = false,
            "--programme" => match rest.next().and_then(|number| number.parse().ok()) {
                Some(number @ 0..=31) => (ac3.programme, dts.asset) = (number, number),
                _ => return usage(),
            },
            "--presentation" => match rest.next().and_then(|number| number.parse().ok()) {
                Some(number @ 0..=31) => dts.presentation = Some(number),
                _ => return usage(),
            },
            "--drc" => match rest.next() {
                Some("off") => ac3.compression = Compression::Off,
                Some("line") => (ac3.compression, dts.compress) = (Compression::Line, true),
                Some("heavy") => (ac3.compression, dts.compress) = (Compression::Heavy, true),
                _ => return usage(),
            },
            "--downmix" => match rest.next() {
                Some("auto") => (ac3.downmix, dts.downmix) = (Downmix::Auto, Dts::Auto),
                Some("stereo") => (ac3.downmix, dts.downmix) = (Downmix::Stereo, Dts::Stereo),
                Some("matrix") => (ac3.downmix, dts.downmix) = (Downmix::Matrix, Dts::Matrix),
                _ => return usage(),
            },
            _ => return usage(),
        }
    }

    match convert(&args[0], &args[1], raw, options) {
        Ok(Some(code)) => return code,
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
    let movie = oc_ts::is_ts(&data).then(|| oc_ts::Movie::open(&data));
    let movie = match movie.transpose() {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    let wav = match decode(&data, movie) {
        Ok(wav) => wav,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    if wav.samples.is_empty() {
        eprintln!("{}: no sound could be decoded", args[0]);
        return ExitCode::FAILURE;
    }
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
    if FRAMES_LEFT_OUT.load(Ordering::Relaxed) || is_incomplete(&args[0], &data) {
        eprintln!("{}: {LEFT_OUT}", args[0]);
        return ExitCode::from(3);
    }
    ExitCode::SUCCESS
}

const LEFT_OUT: &str = "a part of the file is damaged or missing and was left out";

/// Whether the container of MP3 is not all there.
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
fn convert(
    input: &str,
    output: &str,
    raw: bool,
    options: Options,
) -> Result<Option<ExitCode>, String> {
    check_paths(input, output)?;
    let file = fs::File::open(input).map_err(|error| error.to_string())?;
    let track = oc_cli::sound::open_with(Box::new(file), options)?;
    track.map(|track| write(track, input, output, raw)).transpose()
}

/// Writes a track that is decoded packet by packet, and says what became of it.
fn write(mut track: Track, input: &str, output: &str, raw: bool) -> Result<ExitCode, String> {
    let played = track.write(Path::new(output), raw)?;
    eprintln!(
        "{input}: {} in {}, {} Hz, {} channel(s), {} frames",
        track.codec.name(),
        track.container,
        track.sample_rate,
        track.channels,
        played.frames
    );
    let notes = match &track.codec {
        Codec::Dts(dts) => dts.notes(),
        Codec::Ac3(ac3) => ac3.notes(),
        _ => Vec::new(),
    };
    for note in notes {
        eprintln!("{input}: {note}");
    }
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
    Ok(match played.is_whole() {
        true => ExitCode::SUCCESS,
        false => ExitCode::from(3),
    })
}

/// `movie` is the file if it is MPEG-TS.
fn decode(data: &[u8], movie: Option<oc_ts::Movie>) -> Result<Wav, String> {
    if let Some(movie) = movie {
        return decode_ts(&movie);
    }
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
    if oc_vorbis::ogg::is_ogg(data) {
        return decode_ogg(data);
    }
    if oc_mp3::next_frame(data, oc_mp3::skip_id3v2(data)).is_some() {
        return Ok(from_mpeg(decode_mpeg(data)?));
    }
    decode_adts(data)
}

/// Set if frames of MPEG audio were left out.
static FRAMES_LEFT_OUT: AtomicBool = AtomicBool::new(false);

/// Decodes MPEG audio, and looks whether there is as much of it as there should
/// be: the decoder passes over what it cannot read.
fn decode_mpeg(data: &[u8]) -> Result<oc_mp3::Pcm, String> {
    let pcm = oc_mp3::decode(data).map_err(|error| error.to_string())?;
    let frames = oc_mp3::frames(data);
    let sound = frames.iter().skip_while(|frame| oc_mp3::is_metadata_frame(frame));
    let samples: usize = sound.map(|frame| frame.header.samples_per_frame).sum();
    let bytes: usize = frames.iter().map(|frame| frame.header.frame_len).sum();
    if pcm.frames() == 0 || bytes < data.len() / 20 {
        return Err("no MPEG audio could be decoded".into());
    }
    if pcm.frames() < samples || bytes < data.len() / 2 {
        FRAMES_LEFT_OUT.store(true, Ordering::Relaxed);
    }
    Ok(pcm)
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
    let pcm = decode_mpeg(&joined)?;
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

/// Decode the MP3 track of a Matroska file.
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
            let mut frames = movie.frame_decoder(tix).map_err(|error| error.to_string())?;
            let mut padding = 0;
            for sample in movie.samples.iter().filter(|s| s.track == tix && !s.discardable) {
                let frame = frames.decode(sample.stored);
                padding += sample.discard_padding_ns.max(0) as u128;
                joined.extend_from_slice(&frame.map_err(|error| error.to_string())?);
            }
            let pcm = decode_mpeg(&joined)?;
            // Present the gapless-trimmed span, as ocmp3decode does by
            // default.  When the stream carries no Xing gapless info,
            // fall back to CodecDelay and DiscardPadding of Matroska.
            let mut samples = pcm.trimmed();
            if samples.len() == pcm.samples.len() {
                let count = |ns: u128| {
                    let frames = (ns * pcm.sample_rate as u128 + 500_000_000) / 1_000_000_000;
                    usize::try_from(frames).unwrap_or(usize::MAX).saturating_mul(pcm.channels)
                };
                samples = &samples[count(track.codec_delay_ns.into()).min(samples.len())..];
                samples = &samples[..samples.len().saturating_sub(count(padding))];
            }
            Ok(Wav {
                channels: pcm.channels as u16,
                sample_rate: pcm.sample_rate,
                format: Format::F32,
                samples: samples.to_vec(),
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
            let pcm = decode_mpeg(&joined)?;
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
fn decode_ts(movie: &oc_ts::Movie) -> Result<Wav, String> {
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
            let pcm = decode_mpeg(&joined)?;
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
