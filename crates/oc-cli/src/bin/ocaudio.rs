//! ocaudio: decode an AAC (ADTS, MP4, Matroska, AVI or MPEG-TS), MP3 (raw, MP4,
//! Matroska, AVI or MPEG-TS), Vorbis (Ogg or Matroska), Opus (Ogg, MP4, Matroska,
//! CAF or MPEG-TS), Apple Lossless (MP4,
//! QuickTime, Matroska or CAF), DTS (raw, `.dtshd`, WAVE, MP4, Matroska or
//! MPEG-TS), FLAC (raw, Ogg, MP4, Matroska, CAF, WAVE or AVI), PCM AVI or CAF, or
//! WAVE file to WAVE or float PCM.
//!
//! The output is a canonical 16-bit PCM RIFF/WAVE file by default, except that
//! FLAC, Apple Lossless, DTS-HD Master Audio and integers in CAF files keep their bit
//! depth and every sample its exact value.  With `--raw` the interleaved `f32` samples are written
//! little-endian instead, which is what the regression suite compares against
//! FFmpeg.
//!
//! `--start` and `--length` take a part of the sound.  Where the format changes, as it
//! can in FLAC, the sound goes on in another file, `name.part2.wav`.
//!
//! A damaged packet becomes silence of its length, and of a file that was cut off
//! the whole packets are decoded.  Both are reported, and then the exit code is 3.
//!
//! `--core` decodes only the core of DTS, as the first decoders did.

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use oc_aac::{AdtsReader, Decoder};
use oc_cli::output::check_paths;
use oc_cli::sound::{part_path, Codec, Track};
use oc_wav::{Format, Wav};

fn usage() -> ExitCode {
    eprintln!("usage: ocaudio <input.aac|input.flac|input.mp4|input.m4a|input.caf|input.mkv|input.avi|input.ts|input.ogg|input.opus|input.dts|input.wav> <output.wav|output.f32> [--raw] [--core] [--start <seconds>] [--length <seconds>]");
    eprintln!("Where the format of the sound changes, it goes on in output.part2.wav and so on, which must not exist.");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        return usage();
    }
    let mut raw = false;
    let mut dts = oc_dts::Options::default();
    let mut part = Part::default();
    let mut options = args[2..].iter();
    while let Some(arg) = options.next() {
        let seconds = |value: Option<&String>| {
            let value = value?.parse::<f64>().ok()?;
            (value >= 0.0 && value.is_finite()).then_some(value)
        };
        match arg.as_str() {
            "--raw" => raw = true,
            "--core" => dts.core_only = true,
            "--start" => match seconds(options.next()) {
                Some(start) => part.start = start,
                None => return usage(),
            },
            "--length" => match seconds(options.next()) {
                Some(length) => part.length = Some(length),
                None => return usage(),
            },
            _ => return usage(),
        }
    }

    match convert(&args[0], &args[1], raw, dts, &part) {
        Ok(Some(code)) => return code,
        Ok(None) if !part.is_all() => {
            eprintln!("{}: --start and --length are not for this kind of file", args[0]);
            return ExitCode::FAILURE;
        }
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
    let mut movie = match movie.transpose() {
        Ok(movie) => movie,
        Err(error) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
    };
    match movie.as_mut().map(oc_cli::sound::opus_in_ts) {
        Some(Ok(Some(track))) => {
            drop(data);
            return match write(track, &args[0], &args[1], raw) {
                Ok(code) => code,
                Err(error) => {
                    eprintln!("{}: {error}", args[0]);
                    ExitCode::FAILURE
                }
            };
        }
        Some(Err(error)) => {
            eprintln!("{}: {error}", args[0]);
            return ExitCode::FAILURE;
        }
        _ => {}
    }
    let track = movie.as_ref().and_then(|movie| movie.audio_track());
    if let Some(pid) = track.filter(|t| t.codec == oc_ts::Codec::Dts).map(|t| t.pid) {
        drop(data);
        return match dts_of_ts(movie, pid, dts).and_then(|t| write(t, &args[0], &args[1], raw)) {
            Ok(code) => code,
            Err(error) => {
                eprintln!("{}: {error}", args[0]);
                ExitCode::FAILURE
            }
        };
    }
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

/// What to convert of a file, in seconds.
#[derive(Default)]
struct Part {
    start: f64,
    length: Option<f64>,
}

impl Part {
    fn is_all(&self) -> bool {
        self.start == 0.0 && self.length.is_none()
    }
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
    dts: oc_dts::Options,
    part: &Part,
) -> Result<Option<ExitCode>, String> {
    check_paths(input, output)?;
    let file = fs::File::open(input).map_err(|error| error.to_string())?;
    let mut track = oc_cli::sound::open_with(Box::new(file), dts)?;
    if let (Some(track), false) = (&mut track, part.is_all()) {
        let samples = |seconds: f64| (seconds * f64::from(track.sample_rate)).round() as u64;
        let (start, length) = (samples(part.start), part.length.map(samples));
        track.cut(start, length);
    }
    track.map(|track| write(track, input, output, raw)).transpose()
}

/// The DTS stream of an MPEG-TS file. Access units do not have to start with a PES
/// packet, and that reader has the whole file in memory.
fn dts_of_ts(
    movie: Option<oc_ts::Movie>,
    pid: u16,
    options: oc_dts::Options,
) -> Result<Track, String> {
    let mut stream = Vec::new();
    for sample in movie.into_iter().flat_map(|movie| movie.samples) {
        if sample.pid == pid {
            stream.extend_from_slice(&sample.data);
        }
    }
    oc_cli::sound::open_dts(stream, "MPEG-TS", options)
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
    if let Codec::Dts(dts) = &track.codec {
        for note in dts.notes() {
            eprintln!("{input}: {note}");
        }
    }
    if let Some(error) = &played.first_error {
        match played.damaged {
            0 => eprintln!("{input}: what could not be decoded is {error}"),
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
    if played.parts > 1 {
        let last = part_path(Path::new(output), played.parts);
        eprintln!(
            "{input}: the format changes, so there are {} files, up to {}",
            played.parts,
            last.display()
        );
    }
    match played.checksum {
        Some(true) => eprintln!("{input}: the samples have the MD5 sum that the file says"),
        Some(false) => eprintln!("{input}: the samples do not have the MD5 sum that the file says"),
        None => {}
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
        return Err("no stream in this Ogg file has a codec that can be decoded".into());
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
