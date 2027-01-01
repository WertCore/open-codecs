//! `ochevcenc <input.y4m|input.yuv> <output.265|output.mp4> [<W>x<H>] [options]`
//!
//! Codes raw 4:2:0 video as HEVC. See [`USAGE`].

use std::fs::File;
use std::io::{BufReader, BufWriter, IsTerminal, Read, Write};
use std::time::Instant;

use oc_hevc_enc::{Buffer, Encoder, EncoderConfig, Packet, Preset, RateControl};

const USAGE: &str = "usage: ochevcenc <input.y4m|input.yuv> <output.265|output.mp4> [<W>x<H>] [options]
  <W>x<H>             size of the pictures, for .yuv
  --fps N[/D]         pictures per second (30, or what .y4m says)
  --bit-depth 8|10    of the input (.yuv: words of two bytes for 10) and output
  --frames N          stop after this many
  --preset NAME       fastest, faster, fast, medium, slow or slowest
  --qp N              the same quantiser for all, 0 to 51
  --crf N             about the same quality for all, on the scale of --qp
  --bitrate N         kbit/s on the mean
  --two-pass          look at all pictures once before, for --bitrate
  --maxrate N         kbit/s that a receiver gets at most, with --bufsize
  --bufsize N         kbit that it holds
  --cbr               the rate is constant, at --maxrate, with filler data
  --hrd               tell the receiver about that in the stream
  --tree X            how much quantisers follow what is predicted from a part (1)
  --aq X              how much quantisers follow how busy a part is (1)
  --no-weighted       no explicit weights in fades
  --no-scenecut       no keyframes where the scene changes
  --lookahead N       pictures to look at before deciding on one
  --keyint N          the most pictures between keyframes (250)
  --group N           pictures between those that only refer back: 1, 2, 4, 8
  --threads N         0 for one per core
  --slices N          slices of each picture
  --lossless          no loss at all
  --quiet             no progress";

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("ochevcenc: {message}");
    std::process::exit(1)
}

struct Options {
    input: String,
    output: String,
    size: Option<(usize, usize)>,
    fps: Option<(u32, u32)>,
    depth: Option<u32>,
    frames: usize,
    quiet: bool,
    two_pass: bool,
    config: EncoderConfig,
}

fn parse() -> Result<Options, String> {
    let mut config = EncoderConfig::default();
    let mut names = Vec::new();
    let (mut fps, mut depth, mut frames, mut quiet) = (None, None, usize::MAX, false);
    let (mut two_pass, mut max, mut size, mut constant) = (false, None, None, false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        fn number<N: std::str::FromStr>(name: &str, text: String) -> Result<N, String> {
            text.parse().map_err(|_| format!("{name}: {text:?} is not a number that fits"))
        }
        let kilo = |v: f64| (v * 1000.0) as u64;
        match arg.as_str() {
            "--fps" => {
                let text = value()?;
                let (n, d) = text.split_once('/').unwrap_or((&text, "1"));
                let (n, d): (f64, u32) = (number(&arg, n.into())?, number(&arg, d.into())?);
                // Such as 29.97.
                fps = Some(if n.fract() == 0.0 { (n as u32, d) } else { ((n * 1000.0).round() as u32, d * 1000) });
            }
            "--bit-depth" => depth = Some(number(&arg, value()?)?),
            "--frames" => frames = number(&arg, value()?)?,
            "--preset" => {
                let text = value()?;
                config.preset = Preset::ALL.into_iter().find(|p| p.name() == text).ok_or(format!("no preset {text:?}"))?;
            }
            "--qp" => config.rate = RateControl::Quantizer(number(&arg, value()?)?),
            "--crf" => config.rate = RateControl::Quality(number(&arg, value()?)?),
            "--bitrate" => config.rate = RateControl::Bitrate(kilo(number(&arg, value()?)?)),
            "--two-pass" => two_pass = true,
            "--maxrate" => max = Some(kilo(number(&arg, value()?)?)),
            "--bufsize" => size = Some(kilo(number(&arg, value()?)?)),
            "--cbr" => constant = true,
            "--hrd" => config.signal_buffer = true,
            "--tree" => config.tree = number(&arg, value()?)?,
            "--aq" => config.adaptive = number(&arg, value()?)?,
            "--no-weighted" => config.weighted = false,
            "--no-scenecut" => config.scene_cuts = false,
            "--lookahead" => config.lookahead = number(&arg, value()?)?,
            "--keyint" => config.keyframe_interval = number(&arg, value()?)?,
            "--group" => config.group = number(&arg, value()?)?,
            "--threads" => config.threads = number(&arg, value()?)?,
            "--slices" => config.slices = number(&arg, value()?)?,
            "--lossless" => config.lossless = true,
            "--quiet" => quiet = true,
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ => names.push(arg),
        }
    }
    let mean = if let RateControl::Bitrate(bits) = config.rate { Some(bits) } else { None };
    if two_pass && mean.is_none() {
        return Err("--two-pass needs a --bitrate".into());
    }
    config.buffer = match (max.or(mean.filter(|_| size.is_some() || constant)), size) {
        (None, None) if !constant && !config.signal_buffer => None,
        (Some(rate), size) => Some(Buffer { rate, size: size.unwrap_or(rate), constant }),
        _ => return Err("--bufsize, --cbr and --hrd need a --maxrate or --bitrate".into()),
    };
    let mut names = names.into_iter();
    let (Some(input), Some(output)) = (names.next(), names.next()) else { return Err("needs an input and an output".into()) };
    let size = match names.next() {
        None => None,
        Some(text) => {
            let size = text.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
            Some(size.ok_or(format!("{text:?} is not a size"))?)
        }
    };
    if let Some(more) = names.next() {
        return Err(format!("unexpected {more:?}"));
    }
    Ok(Options { input, output, size, fps, depth, frames, quiet, two_pass, config })
}

/// Raw pictures from a file.
struct Source {
    reader: BufReader<File>,
    y4m: bool,
}

impl Source {
    /// Reads the header of a .y4m file into the configuration.
    fn open(options: &mut Options) -> Result<Source, String> {
        let file = File::open(&options.input).map_err(|e| format!("{}: {e}", options.input))?;
        let mut source = Source { reader: BufReader::with_capacity(1 << 20, file), y4m: false };
        let config = &mut options.config;
        if options.input.to_ascii_lowercase().ends_with(".y4m") {
            source.y4m = true;
            let header = source.line()?.ok_or("the input is empty")?;
            let mut fields = header.split(' ');
            if fields.next() != Some("YUV4MPEG2") {
                return Err("the input is not a YUV4MPEG2 file".into());
            }
            for field in fields.filter(|f| f.is_ascii() && !f.is_empty()) {
                let (key, text) = field.split_at(1);
                match key {
                    "W" => config.width = text.parse().unwrap_or(0),
                    "H" => config.height = text.parse().unwrap_or(0),
                    "F" => {
                        if let Some((n, d)) = text.split_once(':') {
                            config.fps = (n.parse().unwrap_or(0), d.parse().unwrap_or(0));
                        }
                    }
                    "C" => match text {
                        "420" | "420jpeg" | "420mpeg2" | "420paldv" => config.bit_depth = 8,
                        "420p10" => config.bit_depth = 10,
                        _ => return Err(format!("samples of kind {text} are not supported, only 4:2:0 with 8 or 10 bits")),
                    },
                    "I" if !matches!(text, "p" | "?") => return Err("interlaced video is not supported".into()),
                    _ => {}
                }
            }
        }
        if let Some((w, h)) = options.size {
            (config.width, config.height) = (w, h);
        } else if !source.y4m {
            return Err("a .yuv input needs a size, such as 1920x1080".into());
        }
        config.bit_depth = options.depth.filter(|_| !source.y4m).unwrap_or(config.bit_depth);
        if options.depth.is_some_and(|d| d != config.bit_depth) {
            return Err(format!("the input has {} bits", config.bit_depth));
        }
        config.fps = options.fps.unwrap_or(config.fps);
        Ok(source)
    }

    fn line(&mut self) -> Result<Option<String>, String> {
        let mut line = Vec::new();
        let mut byte = [0];
        while line.len() < 4096 {
            match self.reader.read(&mut byte) {
                Ok(0) if line.is_empty() => return Ok(None),
                Ok(0) => break,
                Ok(_) if byte[0] == b'\n' => break,
                Ok(_) => line.push(byte[0]),
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(Some(String::from_utf8_lossy(&line).into_owned()))
    }

    /// Fills `picture`, or tells that there is no other one.
    fn next(&mut self, picture: &mut [u8]) -> Result<bool, String> {
        if self.y4m {
            match self.line()? {
                None => return Ok(false),
                Some(line) if line.starts_with("FRAME") => {}
                Some(_) => return Err("the input is damaged".into()),
            }
        }
        let mut filled = 0;
        while filled < picture.len() {
            match self.reader.read(&mut picture[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) => return Err(e.to_string()),
            }
        }
        if filled > 0 && filled < picture.len() {
            eprintln!("ochevcenc: the last picture is not complete and left out");
        }
        Ok(filled == picture.len())
    }
}

/// The samples of an MP4 file, which pictures they are, and which are keyframes.
type Track = (Vec<Vec<u8>>, Vec<usize>, Vec<bool>);

/// What the stream is written to.
struct Sink {
    file: BufWriter<File>,
    /// For MP4.
    samples: Option<Track>,
    bytes: u64,
    error: [u64; 3],
    pictures: u64,
    qp: f64,
}

impl Sink {
    fn add(&mut self, packet: Packet) -> std::io::Result<()> {
        self.bytes += packet.bytes() as u64;
        self.pictures += 1;
        self.qp += packet.qp;
        for c in 0..3 {
            self.error[c] += packet.error[c];
        }
        if let Some((samples, order, keys)) = &mut self.samples {
            let mut sample = Vec::with_capacity(packet.bytes());
            // Parameter sets are in the description of the track.
            for nal in packet.nals.iter().filter(|nal| !matches!(nal[0] >> 1, 32..=34)) {
                sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                sample.extend_from_slice(nal);
            }
            samples.push(sample);
            order.push(packet.index);
            keys.push(packet.keyframe);
            return Ok(());
        }
        for nal in &packet.nals {
            self.file.write_all(&[0, 0, 0, 1])?;
            self.file.write_all(nal)?;
        }
        Ok(())
    }
}

/// Reads and codes all pictures.
fn code(options: &Options, source: &mut Source, encoder: &mut Encoder, mut take: impl FnMut(Packet) -> Result<(), String>) -> Result<(), String> {
    let config = encoder.config();
    let words = config.bit_depth > 8;
    let mut picture = vec![0u8; config.width * config.height * 3 / 2 * if words { 2 } else { 1 }];
    let mut read = 0;
    while read < options.frames && source.next(&mut picture)? {
        read += 1;
        let packets = if words {
            let samples: Vec<u16> = picture.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]).min(1023)).collect();
            encoder.encode_words(&samples)
        } else {
            encoder.encode(&picture)
        };
        packets.map_err(|e| e.to_string())?.into_iter().try_for_each(&mut take)?;
    }
    encoder.finish().into_iter().try_for_each(take)
}

fn run(mut options: Options) -> Result<(), String> {
    let mut source = Source::open(&mut options)?;
    let start = Instant::now();
    let live = !options.quiet && std::io::stderr().is_terminal();
    if options.two_pass {
        // Quickly, and without the buffer.
        let preset = options.config.preset.min(Preset::Faster);
        let config = EncoderConfig { preset, buffer: None, signal_buffer: false, ..options.config.clone() };
        let mut encoder = Encoder::new(config).map_err(|e| e.to_string())?;
        if live {
            eprint!("first pass ");
        }
        code(&options, &mut source, &mut encoder, |_| Ok(()))?;
        options.config.first_pass = encoder.statistics();
        source = Source::open(&mut options)?;
    }
    let config = options.config.clone();
    let mut encoder = Encoder::new(config.clone()).map_err(|e| e.to_string())?;
    let file = File::create(&options.output).map_err(|e| format!("{}: {e}", options.output))?;
    let mp4 = options.output.to_ascii_lowercase().ends_with(".mp4");
    let mut sink = Sink { file: BufWriter::new(file), samples: mp4.then(Default::default), bytes: 0, error: [0; 3], pictures: 0, qp: 0.0 };
    let mut shown = Instant::now();
    let fps = config.fps.0 as f64 / config.fps.1 as f64;
    let rate = |sink: &Sink| sink.bytes as f64 * 8.0 * fps / sink.pictures.max(1) as f64 / 1000.0;
    code(&options, &mut source, &mut encoder, |packet| {
        sink.add(packet).map_err(|e| e.to_string())?;
        if live && shown.elapsed().as_millis() > 500 {
            shown = Instant::now();
            let speed = sink.pictures as f64 / start.elapsed().as_secs_f64();
            eprint!("\r{} pictures, {speed:.1} per second, {:.0} kbit/s ", sink.pictures, rate(&sink));
        }
        Ok(())
    })?;
    let seconds = start.elapsed().as_secs_f64();
    if let Some((samples, order, keys)) = &sink.samples {
        let sets = encoder.parameter_sets();
        let movie = oc_hevc_enc::mp4(&config, &sets, samples, order, keys)?;
        sink.file.write_all(&movie).map_err(|e| e.to_string())?;
    }
    sink.file.flush().map_err(|e| e.to_string())?;
    if !options.quiet {
        let samples = (config.width * config.height) as f64 * sink.pictures.max(1) as f64;
        let most = ((1u32 << config.bit_depth) - 1) as f64;
        let psnr = |c: usize| {
            let mean = sink.error[c] as f64 / if c == 0 { samples } else { samples / 4.0 };
            if mean == 0.0 { f64::INFINITY } else { 20.0 * most.log10() - 10.0 * mean.log10() }
        };
        eprintln!(
            "{}{} pictures in {seconds:.2} s ({:.1} per second), {} bytes, {:.2} kbit/s, mean qp {:.2}, psnr {:.3} {:.3} {:.3}",
            if live { "\r" } else { "" },
            sink.pictures,
            sink.pictures as f64 / seconds,
            sink.bytes,
            rate(&sink),
            sink.qp / sink.pictures.max(1) as f64,
            psnr(0),
            psnr(1),
            psnr(2),
        );
    }
    Ok(())
}

fn main() {
    let options = match parse() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("ochevcenc: {message}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(message) = run(options) {
        fail(message);
    }
}
