//! ocmjpegdecode: decode a Motion JPEG stream with oc-mjpeg, through the
//! oc-codecs registry.
//!
//! Accepts a JPEG still or a stream of concatenated frames (`.jpg`,
//! `.mjpeg`, `.mjpg`), an AVI file with an `MJPG` video track, a Matroska
//! file with a `V_MJPEG` video track, or an MP4 or QuickTime file with a
//! `jpeg` or `mjpa` video track or an `mp4v` track whose object type is
//! MPEG-JPEG, and writes the shown frames as raw planar YUV: one byte per
//! sample at 8 bits and two at more, the low one first, each component as the
//! frame sampled it (4:2:0 frames come out as 4:2:0, and so on; a greyscale
//! frame as luma only). Samplings without a name come out as 4:4:4, and so do
//! RGB, CMYK and YCCK frames, converted to YCbCr. Frame order is the order of
//! the stream. Frames are written as they come.
//!
//! An output whose name ends in `.ppm` or `.pgm` is an image in that format
//! instead (one after the other, if there are several), with two bytes for a
//! sample of more than 8 bits, the high one first. RGB and greyscale samples are
//! in it exactly as they were coded. YCbCr is converted as JFIF has it, with each
//! chroma sample as often as it takes, and CMYK and YCCK without a profile.
//! `--planes` writes the samples of every component as they were coded, whatever
//! they stand for and however many there are, one component after the other,
//! with the bytes of `.yuv`.
//! AVI and QuickTime files with another tag are read if their samples are
//! JPEG images, as many a capture card had a tag of its own.
//!
//! The two fields of an interlaced frame come out as one picture. Which one
//! has the first line is known from the file, unless its writer got it
//! wrong: `--swap-fields` is for that.
//!
//! A damaged frame is written with the part that could be decoded, the rest
//! in grey, and one without any is left out. Both are reported, and then the
//! exit code is 3. A frame that needs something oc-mjpeg does not have ends
//! the run.
//!
//! Without an output file the frames are decoded and dropped. With
//! `--stats` that measures the decoder alone, like `ffmpeg -f null -`.

use std::env;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use oc_cli::output::{check_paths, Output};
use oc_codecs::mjpeg::{frame_of, rgb_lines, MjpegDecoder, Shown, MJPEG};
use oc_media::{Codec, Frame};
use oc_mjpeg::{Colour, Container, Picture, Process};

/// The `objectTypeIndication` of MPEG-JPEG in an `mp4v` entry's `esds`
/// (ISO/IEC 14496-1, Table 9).
const MPEG_JPEG: u8 = 0x6c;
/// What is read at once of a stream without a container.
const CHUNK: u64 = 1 << 20;
/// Problems that are told one by one.
const TOLD: usize = 10;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ocmjpegdecode <input.mjpeg|input.jpg|input.avi|input.mkv|input.mp4> \
         [output.yuv|output.ppm|output.pgm] [--planes] [--frames N] [--threads N] [--swap-fields] [--stats]\n\
         .yuv has RGB, CMYK and YCCK converted to YCbCr; .ppm and .pgm have RGB and grey samples as they are \
         coded, and --planes those of every component"
    );
    ExitCode::from(2)
}

/// What is made of a picture before it is written.
enum Made {
    /// For `.yuv`, and the process if it is a lossless one and the samples were
    /// converted.
    Frame(Frame, Option<&'static str>),
    Picture(Picture),
}

fn make_frame(picture: Picture) -> Result<Made, String> {
    let lossless = matches!(picture.process, Process::Lossless | Process::JpegLs);
    let converted = matches!(picture.colour, Colour::Rgb | Colour::Cmyk | Colour::Ycck);
    let process = (lossless && converted).then(|| picture.process.marker(picture.arithmetic));
    frame_of(picture).map(|frame| Made::Frame(frame, process))
}

/// How pictures are written.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Yuv,
    Ppm,
    Pgm,
    Planes,
}

impl Format {
    fn of(path: Option<&str>, planes: bool) -> Result<Format, String> {
        let extension = path.and_then(|path| Path::new(path).extension()).and_then(|extension| extension.to_str());
        let named = match extension.map(str::to_ascii_lowercase).as_deref() {
            Some("ppm") => Format::Ppm,
            Some("pgm") => Format::Pgm,
            _ => Format::Yuv,
        };
        match (planes, named) {
            (false, named) => Ok(named),
            (true, Format::Yuv) => Ok(Format::Planes),
            (true, _) => Err("--planes writes samples without a header, not a .ppm or .pgm image".into()),
        }
    }
}

/// Decodes units and writes the frames.
struct Player {
    decoder: MjpegDecoder<Made>,
    format: Format,
    /// Size and depth of each component of the first picture.
    planes: Vec<(usize, usize, u8)>,
    /// That the output is not lossless was said.
    told_converted: bool,
    output: Output,
    swap_fields: bool,
    /// Frames that came out or should have.
    frames: usize,
    problems: usize,
}

impl Player {
    fn set_container(&mut self, container: Container) {
        self.decoder.set_container(Container {
            second_field_on_top: container.second_field_on_top != self.swap_fields,
            ..container
        });
    }

    fn feed(&mut self, unit: &[u8]) -> Result<(), String> {
        let shown = self.decoder.decode_shown(unit);
        shown.transpose().map_or(Ok(()), |shown| self.show(shown))
    }

    /// The tables of the container, if it has any.
    fn configure(&mut self, specific: &[u8]) -> Result<(), String> {
        for set in &MJPEG.parse_config(specific)?.parameter_sets {
            self.feed(set)?;
        }
        Ok(())
    }

    /// Writes one frame, after checking that it has the layout of the first:
    /// one raw file holds one layout, so a stream that changes its picture size
    /// or sampling part way stops there.
    fn show(&mut self, shown: Result<Shown<Made>, String>) -> Result<(), String> {
        if self.output.full() {
            return Ok(());
        }
        let index = self.frames;
        self.frames += 1;
        let (made, damage) = match shown {
            Ok(shown) => shown,
            Err(error) if error.starts_with("unsupported") => return Err(error),
            Err(error) => {
                self.complain(format!("frame {index} is left out: {error}"));
                return Ok(());
            }
        };
        if let Some(damage) = damage {
            self.complain(format!("frame {index} is damaged: {damage}"));
        }
        let frame = match made {
            Made::Picture(picture) => return self.write_picture(index, &picture),
            Made::Frame(frame, converted) => {
                if let (Some(process), false, Some(_)) = (converted, self.told_converted, self.output.path()) {
                    self.told_converted = true;
                    eprintln!(
                        "ocmjpegdecode: frame {index} has a lossless process ({process}), but its colours are converted to \
                         YCbCr and rounded here; a .ppm output or --planes keeps the samples"
                    );
                }
                frame
            }
        };
        if let Some(first) = self.output.first() {
            if frame.info != *first {
                return Err(format!(
                    "frame {index} is {}x{} {:?}, but the first frame was {}x{} {:?}",
                    frame.info.width,
                    frame.info.height,
                    frame.info.chroma,
                    first.width,
                    first.height,
                    first.chroma
                ));
            }
        }
        self.output.write(&frame)
    }

    /// Writes the samples of a picture without going through a [`Frame`].
    fn write_picture(&mut self, index: usize, picture: &Picture) -> Result<(), String> {
        if self.format == Format::Planes {
            let planes: Vec<_> =
                picture.planes.iter().map(|plane| (plane.width(), plane.height(), plane.bits())).collect();
            if self.planes.is_empty() {
                let sizes: Vec<_> = planes.iter().map(|(width, height, _)| format!("{width}x{height}")).collect();
                println!("{} planes of {} bits: {}", planes.len(), picture.precision, sizes.join(" "));
                self.planes = planes;
            } else if self.planes != planes {
                return Err(format!("frame {index} does not have the planes of the first frame"));
            }
            return self.output.write_with(|out| {
                picture.planes.iter().for_each(|plane| out.extend(plane.to_packed()));
                Ok(())
            });
        }
        let grey = self.format == Format::Pgm;
        if grey && picture.colour != Colour::Grey {
            return Err(format!("frame {index} is not greyscale: a .pgm image cannot have it, but .ppm can"));
        }
        let (width, height) = picture
            .planes
            .iter()
            .fold((0, 0), |most, plane| (most.0.max(plane.width()), most.1.max(plane.height())));
        let wide = picture.precision > 8;
        self.output.write_with(|out| {
            let (kind, largest) = (if grey { "P5" } else { "P6" }, (1u32 << picture.precision) - 1);
            out.extend(format!("{kind}\n{width} {height}\n{largest}\n").bytes());
            rgb_lines(picture, |line| {
                for pixel in line {
                    for sample in &pixel[..if grey { 1 } else { 3 }] {
                        out.extend(&sample.to_be_bytes()[usize::from(!wide)..]);
                    }
                }
            })
        })
    }

    fn complain(&mut self, what: String) {
        self.problems += 1;
        if self.problems <= TOLD {
            eprintln!("ocmjpegdecode: {what}");
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        for shown in self.decoder.flush_shown() {
            self.show(shown)?;
        }
        if self.problems > TOLD {
            eprintln!("ocmjpegdecode: {} more like these", self.problems - TOLD);
        }
        self.output.finish()
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut files: Vec<String> = Vec::new();
    let mut limit = usize::MAX;
    let mut threads = oc_media::default_threads();
    let (mut stats, mut swap_fields, mut planes) = (false, false, false);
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
            "--swap-fields" => swap_fields = true,
            "--stats" => stats = true,
            "--planes" => planes = true,
            option if option.starts_with("--") => return usage(),
            file => files.push(file.to_string()),
        }
    }
    if files.is_empty() || files.len() > 2 {
        return usage();
    }
    let input = files.remove(0);
    if let Some(Err(error)) = files.first().map(|output| check_paths(&input, output)) {
        eprintln!("ocmjpegdecode: {input}: {error}");
        return ExitCode::FAILURE;
    }
    let format = match Format::of(files.first().map(String::as_str), planes) {
        Ok(format) => format,
        Err(error) => {
            eprintln!("ocmjpegdecode: {error}");
            return ExitCode::from(2);
        }
    };
    // Named directly: the registry would link every other codec too.
    let make = if format == Format::Yuv { make_frame } else { |picture| Ok(Made::Picture(picture)) };
    let mut decoder = MjpegDecoder::with(threads, make);
    decoder.tolerate_damage();
    let mut player = Player {
        decoder,
        format,
        planes: Vec::new(),
        told_converted: false,
        output: Output::new(files.pop(), limit),
        swap_fields,
        frames: 0,
        problems: 0,
    };
    player.set_container(Container::default());

    let start = Instant::now();
    if let Err(error) = play(&input, &mut player).and_then(|()| player.finish()) {
        eprintln!("ocmjpegdecode: {error}");
        return ExitCode::FAILURE;
    }
    let seconds = start.elapsed().as_secs_f64();

    let (frames, bytes) = (player.output.frames(), player.output.bytes());
    match player.output.path() {
        Some(path) => println!("wrote {frames} frames ({bytes} bytes) -> {path}"),
        None => println!("decoded {frames} frames"),
    }
    if stats {
        let rate = frames as f64 / seconds;
        println!("{seconds:.3} s, {rate:.1} frames per second, up to {threads} threads");
    }
    if player.problems > 0 {
        return ExitCode::from(3);
    }
    ExitCode::SUCCESS
}

fn play(input: &str, player: &mut Player) -> Result<(), String> {
    let mut file = File::open(input).map_err(|error| format!("{input}: {error}"))?;
    let mut head = Vec::new();
    (&mut file)
        .take(4096)
        .read_to_end(&mut head)
        .and_then(|_| file.seek(SeekFrom::Start(0)))
        .map_err(|error| format!("{input}: {error}"))?;

    // QuickTime files need not begin with the `ftyp` box.
    let first_box = head.get(4..8).unwrap_or_default();
    if [b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"].iter().any(|name| *name == first_box) {
        play_mp4(file, player)
    } else if oc_mkv::is_mkv(&head) {
        play_mkv(file, player)
    } else if oc_avi::is_avi(&head) {
        play_avi(input, player)
    } else if oc_mjpeg::starts_like_jpeg(&head) {
        play_stream(file, player)
    } else {
        Err(format!("{input} is neither an MP4, Matroska or AVI file nor a JPEG stream"))
    }
}

/// Feeds a container's sample. An empty one holds no frame and is not an
/// error: FFmpeg's AVI muxer writes them between the frames of a copied stream.
fn feed_sample(player: &mut Player, sample: &[u8]) -> Result<(), String> {
    match sample.is_empty() {
        true => Ok(()),
        false => player.feed(sample),
    }
}

fn play_mp4(mut file: File, player: &mut Player) -> Result<(), String> {
    let movie = oc_mp4::open_file(&mut file).map_err(|error| error.to_string())?;
    let track = movie.video_track().ok_or("no video track")?;
    let entry = track.sample_entry.as_ref().ok_or("video track has no sample entry")?;
    let table = track.sample_table();
    let mut read = |&(offset, size): &(u64, u32)| {
        oc_mp4::read_at(&mut file, offset, size as usize).map_err(|error| error.to_string())
    };
    // A `jpeg` entry is the codec's own; an `mp4v` entry holds Motion
    // JPEG when its object type says MPEG-JPEG (ISO/IEC 14496-1, 0x6c),
    // which is what FFmpeg's muxer writes for it.
    let config = entry.mpeg4_config();
    let object_type = config.map(|(object_type, _)| object_type);
    let mpeg_jpeg = entry.fourcc == *b"mp4v" && object_type == Some(MPEG_JPEG);
    if !mpeg_jpeg && !MJPEG.info().fourccs.contains(&oc_media::fourcc(&entry.fourcc)) {
        let first = table.iter().find(|(_, size)| *size != 0).map(&mut read).transpose()?;
        if !first.is_some_and(|sample| oc_mjpeg::starts_like_jpeg(&sample)) {
            let object_type = object_type.map_or_else(String::new, |kind| format!(" (object type {kind:#04x})"));
            return Err(format!("video track is {}{object_type}, not jpeg", entry.codec_name()));
        }
    }
    player.set_container(Container {
        height: Some(entry.height.into()).filter(|&height| height != 0),
        second_field_on_top: entry.is_bottom_field_first(),
    });
    if let Some((_, specific)) = config.filter(|_| mpeg_jpeg) {
        player.configure(specific)?;
    }
    for (index, place) in table.iter().enumerate() {
        if player.output.full() {
            break;
        }
        let sample = read(place).map_err(|error| format!("sample {index}: {error}"))?;
        feed_sample(player, &sample)?;
    }
    Ok(())
}

fn play_mkv(file: File, player: &mut Player) -> Result<(), String> {
    let mut movie = oc_mkv::IndexedMovie::open_file(file).map_err(|error| error.to_string())?;
    let track = movie.video_track().ok_or("no video track")?;
    let private = &track.codec_private[..];
    let specific = match track.codec_id.as_str() {
        "V_MJPEG" => private,
        // A BITMAPINFOHEADER, as in an AVI file.
        "V_MS/VFW/FOURCC" if private.len() >= 40
            && [b"MJPG", b"MJLS"].iter().any(|tag| private[16..20].eq_ignore_ascii_case(*tag)) =>
        {
            &private[40..]
        }
        other => return Err(format!("video track is {other}, not V_MJPEG")),
    };
    let height = Some(track.height as usize).filter(|&height| height != 0);
    let index = movie.track_index(track.number).ok_or("video track missing from track list")?;
    player.set_container(Container { height, ..Container::default() });
    player.configure(specific)?;
    if movie.is_damaged() {
        player.complain("a part of the file is damaged or missing and was left out".into());
    }
    for place in 0..movie.places().len() {
        if player.output.full() {
            break;
        }
        if movie.places()[place].track == index {
            let sample = movie.read(place).map_err(|error| format!("block {place}: {error}"))?;
            feed_sample(player, &sample)?;
        }
    }
    Ok(())
}

fn play_avi(input: &str, player: &mut Player) -> Result<(), String> {
    let movie = oc_avi::OwnedMovie::open_file(input).map_err(|error| error.to_string())?;
    let track = movie.video_track().ok_or("no video track")?;
    let index = movie.track_index(track.number).ok_or("video track missing from track list")?;
    let first = movie.track_samples(index).map(|sample| sample.data).find(|data| !data.is_empty());
    if track.codec != oc_avi::Codec::Mjpeg && !first.is_some_and(oc_mjpeg::starts_like_jpeg) {
        return Err(format!(
            "unsupported AVI video codec {} ({}), not MJPEG",
            track.codec_tag,
            track.codec.name()
        ));
    }
    let height = Some(track.height as usize).filter(|&height| height != 0);
    player.set_container(Container { height, ..Container::default() });
    player.configure(track.extradata)?;
    for sample in movie.track_samples(index) {
        if player.output.full() {
            break;
        }
        feed_sample(player, sample.data)?;
    }
    Ok(())
}

/// A still, or images one after the other. Only a few are in memory.
fn play_stream(mut file: File, player: &mut Player) -> Result<(), String> {
    let mut data = Vec::new();
    let mut started = false;
    while !player.output.full() {
        // More than is left from before, so that large images do not make this
        // look at the same bytes over and over.
        let wanted = CHUNK.max(data.len() as u64);
        let read = (&mut file).take(wanted).read_to_end(&mut data).map_err(|error| error.to_string())?;
        let ended = (read as u64) < wanted;
        let samples = oc_mjpeg::split_samples(&data);
        // Of the last image a part can be missing, and it can be the second
        // field of the one before.
        let whole = samples.len() - if ended { 0 } else { samples.len().min(2) };
        for sample in &samples[..whole] {
            player.feed(sample)?;
            // The images after it in the file are other views of a still.
            if !started && oc_mjpeg::probe(sample).is_ok_and(|info| info.multi_picture) {
                return Ok(());
            }
            started = true;
            if player.output.full() {
                break;
            }
        }
        if ended {
            break;
        }
        let kept: usize = samples[whole..].iter().map(|sample| sample.len()).sum();
        data.drain(..data.len() - kept);
    }
    Ok(())
}
