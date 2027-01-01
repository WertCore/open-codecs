//! ocprobe: dissects MP4, Matroska, AVI, HEIF, MPEG-TS, CAF and FLAC files, including
//! HEVC parameter sets and the NAL stream, and lists the frame headers of a
//! JPEG still or a Motion JPEG stream.

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::Read;

use oc_hevc::nal::{self, NalHeader};
use oc_hevc::param::{Pps, Sps, Vps};
use oc_mp4::bytes::fourcc;
use oc_mp4::{Movie, Track};

fn human(n: u64) -> String {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = n as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < units.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{} B", n)
    } else {
        format!("{:.2} {}", value, units[unit])
    }
}

fn field(label: &str, value: &str) {
    println!("  {:<28} {}", label, value);
}

fn chroma_name(idc: u32) -> &'static str {
    match idc {
        0 => "monochrome",
        1 => "4:2:0",
        2 => "4:2:2",
        3 => "4:4:4",
        _ => "unknown",
    }
}

fn primaries_name(v: u8) -> &'static str {
    match v {
        1 => "BT.709",
        2 => "unspecified",
        4 => "BT.470 System M",
        5 => "BT.470 System B/G",
        6 => "SMPTE 170M",
        7 => "SMPTE 240M",
        8 => "Film",
        9 => "BT.2020",
        10 => "SMPTE ST 428-1",
        11 => "SMPTE RP 431-2 (DCI-P3)",
        12 => "SMPTE EG 432-1 (P3 D65)",
        22 => "EBU Tech. 3213-E",
        _ => "reserved",
    }
}

fn transfer_name(v: u8) -> &'static str {
    match v {
        1 => "BT.709",
        6 => "SMPTE 170M",
        8 => "linear",
        13 => "sRGB",
        14 => "BT.2020 (10 bit)",
        16 => "PQ (SMPTE ST 2084)",
        17 => "SMPTE ST 428-1",
        18 => "HLG (BT.2100)",
        _ => "reserved/unspecified",
    }
}

fn matrix_name(v: u8) -> &'static str {
    match v {
        0 => "identity (GBR)",
        1 => "BT.709",
        5 => "BT.470 B/G",
        6 => "SMPTE 170M",
        9 => "BT.2020 non-constant",
        10 => "BT.2020 constant",
        _ => "reserved/unspecified",
    }
}

fn scan_samples(
    movie: &Movie,
    track: &Track,
    limit: usize,
) -> std::io::Result<(BTreeMap<u8, usize>, Vec<char>, Vec<(usize, u64)>, Vec<u32>)> {
    let mut file = File::open(&movie.path)?;
    let table = track.sample_table();
    let entry = match &track.sample_entry {
        Some(e) => e,
        None => return Ok((BTreeMap::new(), Vec::new(), Vec::new(), Vec::new())),
    };
    let mut histogram: BTreeMap<u8, usize> = BTreeMap::new();
    let mut types: Vec<char> = Vec::new();
    let mut sizes: Vec<(usize, u64)> = Vec::new();
    let mut sync_every: Vec<u32> = Vec::new();
    let count = table.len().min(limit.max(1));
    let mut last_sync: Option<usize> = None;
    for i in 0..count {
        let (off, size) = table[i];
        if size == 0 {
            break;
        }
        sizes.push((i, size as u64));
        let data = oc_mp4::read_at(&mut file, off, size as usize)?;
        if i == 0 || track.is_sync(i as u32) {
            if let Some(prev) = last_sync {
                sync_every.push((i - prev) as u32);
            }
            last_sync = Some(i);
        }
        let nals = oc_mp4::sample_nals(&data, entry);
        for nal in &nals {
            if let Some(h) = NalHeader::parse(nal) {
                *histogram.entry(h.nal_unit_type).or_insert(0) += 1;
                if nal::is_vcl(h.nal_unit_type) && nal::is_irap(h.nal_unit_type) {
                    if let Ok(p) = oc_hevc::slice::parse_slice_prefix(nal, false, 0) {
                        if let Some(t) = p.slice_type {
                            types.push(t.letter());
                        }
                    }
                }
            }
        }
    }
    Ok((histogram, types, sizes, sync_every))
}

fn probe_heif_sequence(path: &str) -> std::io::Result<()> {
    let data = std::fs::read(path)?;
    let tracks = oc_heif::sequence_tracks(&data)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(data.len() as u64), data.len()));
    println!();
    println!("=== HEIF SEQUENCE (msf1) ===");
    field("tracks", &tracks.len().to_string());
    for track in &tracks {
        println!();
        println!(
            "=== TRACK {} ({}) ===",
            track.id,
            fourcc(&track.handler)
        );
        field("handler", &fourcc(&track.handler));
        field("sample entry", &fourcc(&track.codec));
        field("resolution", &format!("{}x{}", track.width, track.height));
        field("frames", &track.frames.to_string());
        field("timescale", &track.timescale.to_string());
        let seconds = if track.timescale == 0 {
            0.0
        } else {
            track.duration as f64 / track.timescale as f64
        };
        field("duration", &format!("{seconds:.3} s"));
    }
    Ok(())
}

fn probe_mpeg_audio(path: &str) -> std::io::Result<()> {
    let data = std::fs::read(path)?;
    let mut position = oc_mp3::skip_id3v2(&data);
    let mut frames = 0usize;
    let mut first: Option<oc_mp3::header::FrameHeader> = None;
    let mut total_bytes = 0usize;
    while position + 4 <= data.len() {
        let Some(frame) = oc_mp3::next_frame(&data, position) else {
            break;
        };
        if first.is_none() {
            first = Some(frame.header);
        }
        frames += 1;
        total_bytes += frame.header.frame_len;
        position = frame.offset + frame.header.frame_len;
    }
    let Some(header) = first else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not an MP4, Matroska, AVI, MPEG-TS or MPEG audio file",
        ));
    };
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(data.len() as u64), data.len()));
    println!();
    println!("=== MPEG AUDIO ===");
    field("layer", &format!("Layer {}", header.layer.number()));
    field(
        "version",
        match header.version {
            oc_mp3::header::Version::Mpeg1 => "MPEG-1",
            oc_mp3::header::Version::Mpeg2 => "MPEG-2",
            oc_mp3::header::Version::Mpeg25 => "MPEG-2.5",
        },
    );
    field("bitrate", &format!("{} kbps", header.bitrate_kbps));
    field("sample rate", &format!("{} Hz", header.sample_rate));
    field("channels", &header.channels.to_string());
    field(
        "mode",
        match header.mode {
            oc_mp3::header::ChannelMode::Stereo => "stereo",
            oc_mp3::header::ChannelMode::JointStereo => "joint stereo",
            oc_mp3::header::ChannelMode::DualChannel => "dual channel",
            oc_mp3::header::ChannelMode::Mono => "mono",
        },
    );
    field("frames", &frames.to_string());
    field("samples per frame", &header.samples_per_frame.to_string());
    field(
        "duration",
        &format!(
            "{:.3} s",
            (frames * header.samples_per_frame) as f64 / header.sample_rate as f64
        ),
    );
    field("audio bytes", &format!("{} ({})", total_bytes, human(total_bytes as u64)));
    Ok(())
}

/// One line on a frame header: what `ocmjpegdecode` would make of it.
fn jpeg_layout(info: &oc_mjpeg::Info) -> String {
    let sampling: Vec<String> = info.sampling.iter().map(|(h, v)| format!("{h}x{v}")).collect();
    format!(
        "{}x{}, {}-bit, {} component(s) sampling {}",
        info.width,
        info.height,
        info.precision,
        info.sampling.len(),
        sampling.join(" ")
    )
}

/// Whether a sample of a Motion JPEG track holds fields.
fn jpeg_fields(sample: &[u8], container: &oc_mjpeg::Container) {
    if let Ok((info, fields)) = oc_mjpeg::probe_sample(sample, container) {
        let what = match fields {
            0 => return,
            1 => "one in each sample, for both".to_string(),
            _ => "two in each sample, interlaced".to_string(),
        };
        field("fields", &format!("{what}, of {}x{}", info.width, info.height));
    }
}

/// A JPEG still, or a stream of concatenated frames: what each frame
/// header says. The sample data is not decoded, so a damaged scan does not
/// change the listing; a frame this decoder refuses is listed with the
/// reason.
fn probe_jpeg(data: &[u8], path: &str) -> std::io::Result<()> {
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(data.len() as u64), data.len()));
    println!();
    println!("=== JPEG STREAM ===");
    let mut units = oc_mjpeg::split_samples(data);
    // The images after it are other views of a still.
    if oc_mjpeg::probe(units[0]).is_ok_and(|info| info.multi_picture) {
        units.truncate(1);
    }
    let mut tables_only = 0usize;
    let mut first: Option<oc_mjpeg::Info> = None;
    let mut previous: Option<String> = None;
    let mut notes: Vec<String> = Vec::new();
    for (index, frame) in units.iter().enumerate() {
        match oc_mjpeg::probe(frame) {
            Ok(info) => {
                let layout = jpeg_layout(&info);
                if first.is_none() {
                    first = Some(info);
                } else if previous.as_deref() != Some(&layout) {
                    notes.push(format!("frame {index}: {layout}"));
                }
                previous = Some(layout);
            }
            // A segment that states tables and no frame (T.81 B.2.5).
            Err(oc_mjpeg::Error::Malformed("data ends before a frame header")) => tables_only += 1,
            Err(error) => notes.push(format!("frame {index}: {error}")),
        }
    }
    field("frames", &(units.len() - tables_only).to_string());
    for unit in units.iter().filter(|unit| oc_mjpeg::probe(unit).is_ok()).take(1) {
        jpeg_fields(unit, &oc_mjpeg::Container::default());
    }
    if tables_only > 0 {
        field("table-only segments", &tables_only.to_string());
    }
        if let Some(info) = first {
            field(
                "process",
                match info.process {
                    oc_mjpeg::Process::Baseline => "baseline sequential DCT, Huffman coded (SOF0)",
                    oc_mjpeg::Process::ExtendedSequential => "extended sequential DCT, Huffman coded (SOF1)",
                },
            );
            field("resolution", &format!("{}x{}", info.width, info.height));
            field("precision", &format!("{} bits", info.precision));
            let sampling: Vec<String> = info.sampling.iter().map(|(h, v)| format!("{h}x{v}")).collect();
            field("components", &format!("{}, sampling {}", info.sampling.len(), sampling.join(" ")));
        if info.restart_interval == 0 {
            field("restart interval", "none");
        } else {
            field("restart interval", &format!("{} MCUs", info.restart_interval));
        }
        if let Some(jfif) = info.jfif {
            let units = match jfif.units {
                0 => "aspect ratio",
                1 => "dots per inch",
                _ => "dots per cm",
            };
            field("JFIF", &format!("{}.{}, {} {}x{}", jfif.version.0, jfif.version.1, units, jfif.x_density, jfif.y_density));
        }
        if let Some(avi1) = info.avi1 {
            let field_of = match avi1.field {
                oc_mjpeg::Field::Frame => "frame",
                oc_mjpeg::Field::Odd => "odd field",
                oc_mjpeg::Field::Even => "even field",
            };
            let mut text = field_of.to_string();
            if let Some((size, unpadded)) = avi1.field_size {
                text.push_str(&format!(", {size} bytes ({unpadded} without padding)"));
            }
            field("AVI1", &text);
        }
        if let Some(transform) = info.adobe_transform {
            let colour = match transform {
                0 => "RGB",
                1 => "YCbCr",
                2 => "YCCK",
                _ => "unknown",
            };
            field("Adobe", &format!("transform {transform} ({colour})"));
        }
    }
    for note in &notes {
        println!("  {note}");
    }
    Ok(())
}

/// What the magic cookie of an Apple Lossless track says.
fn alac_fields(cookie: &[u8]) {
    match oc_alac::Config::parse(cookie) {
        Ok(config) => {
            field(
                "audio",
                &format!(
                    "Apple Lossless (ALAC), {} bit, {} Hz, {} ch",
                    config.bit_depth, config.sample_rate, config.channels
                ),
            );
            field("samples per packet", &config.frame_length.to_string());
        }
        Err(error) => field("audio", &format!("Apple Lossless (ALAC), {error}")),
    }
}

fn print_fields(fields: &oc_cli::Fields) {
    for (label, value) in fields {
        field(label, value);
    }
}

/// A FLAC file, or nothing if it is none.
fn probe_flac(path: &str) -> std::io::Result<bool> {
    let source = File::open(path)?;
    let size = source.metadata()?.len();
    let Some(fields) = oc_cli::flac_fields::of_file(Box::new(source))? else {
        return Ok(false);
    };
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(size), size));
    println!();
    println!("=== FLAC ===");
    print_fields(&fields);
    Ok(true)
}

fn probe_caf(path: &str) -> std::io::Result<()> {
    let mut source = File::open(path)?;
    let size = source.metadata()?.len();
    let file = oc_caf::Index::open(&mut source)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(size), size));
    println!();
    println!("=== CAF ===");
    let description = &file.description;
    field("codec", &fourcc(&description.format));
    if &description.format == b"alac" {
        alac_fields(&file.cookie);
    } else if &description.format == b"opus" {
        let channels = description.channels as usize;
        print_fields(&oc_cli::opus_fields::of_head(oc_opus::Head::plain(channels)));
    } else if &description.format == b"flac" && !file.cookie.is_empty() {
        print_fields(&oc_cli::flac_fields::of_container(&file.cookie));
    } else {
        field(
            "audio",
            &format!(
                "{} Hz, {} ch, {} bit",
                description.sample_rate, description.channels, description.bits_per_channel
            ),
        );
    }
    if let Some(layout) = &file.layout {
        // Apple Lossless has its own order, whatever is said here.
        let (number, channels) = (layout.tag >> 16, layout.tag & 0xffff);
        let names = layout.names();
        field("channel layout", &format!("{names} (tag {number}, {channels} ch)"));
    }
    field("packets", &file.packets.len().to_string());
    if let Some(frames) = file.frames {
        field(
            "samples per channel",
            &format!(
                "{} (after {} priming, before {} padding)",
                frames.valid, frames.priming, frames.remainder
            ),
        );
        if description.sample_rate > 0.0 {
            let seconds = frames.valid as f64 / description.sample_rate;
            field("duration", &format!("{seconds:.3} s"));
        }
    }
    let length = file.data.1;
    field("audio bytes", &format!("{} ({})", length, human(length)));
    if file.cut || file.missing > 0 {
        let missing = file.missing;
        field("incomplete", &format!("the file was cut off, {missing} packets are missing"));
    }
    Ok(())
}

fn probe_ogg(path: &str) -> std::io::Result<()> {
    let data = std::fs::read(path)?;
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(data.len() as u64), data.len()));
    println!();
    println!("=== CONTAINER ===");
    field("format", "Ogg (RFC 3533)");
    let mut pages = Vec::new();
    let (mut at, mut skipped) = (0, 0);
    while at < data.len() {
        match oc_ogg::Page::parse(&data[at..]) {
            Ok((page, size)) => {
                pages.push(page);
                at += size;
            }
            Err(_) => {
                let rest = data[at + 1..].windows(4).position(|four| four == b"OggS");
                let next = rest.map_or(data.len(), |rest| at + 1 + rest);
                skipped += next - at;
                at = next;
            }
        }
    }
    field("pages", &pages.len().to_string());
    if skipped > 0 {
        field("damaged", &format!("{skipped} bytes are in no page"));
    }
    let mut serials: Vec<u32> = Vec::new();
    for page in &pages {
        if !serials.contains(&page.serial) {
            serials.push(page.serial);
        }
    }
    field("logical streams", &serials.len().to_string());
    let bos = pages.iter().filter(|p| p.bos).count();
    let eos = pages.iter().filter(|p| p.eos).count();
    field("BOS / EOS pages", &format!("{bos} / {eos}"));
    let continued = pages.iter().filter(|p| p.continued).count();
    field("continued pages", &continued.to_string());
    if pages.iter().map(|p| p.serial).collect::<std::collections::BTreeSet<_>>().len() > 1
        && pages.windows(2).any(|w| w[0].serial != w[1].serial && !w[0].eos)
    {
        field("note", "multiple serials interleaved before EOS (multiplexed or chained)");
    }
    println!();
    let others = oc_cli::ogg_fields::streams(&data[..])?;
    let has_vorbis = pages.iter().any(|p| p.data.starts_with(b"\x01vorbis"));
    for (index, stream) in others.iter().enumerate() {
        println!("=== {} STREAM {} ===", stream.codec, index + 1);
        field("logical stream serial", &format!("{:#010x}", stream.serial));
        print_fields(&stream.fields);
        println!();
    }
    if !others.is_empty() && !has_vorbis {
        return Ok(());
    }
    let logical = match oc_vorbis::ogg::logical_streams(&data) {
        Ok(streams) => streams,
        Err(error) => {
            println!("=== VORBIS STREAM ===");
            field("error", &error.to_string());
            return Ok(());
        }
    };
    // A new identification packet starts a new logical stream (a chained
    // file concatenates whole Vorbis streams).  Keep each logical stream's
    // serial so the granule position is looked up in the right page series.
    let mut streams: Vec<(u32, Vec<&[u8]>)> = Vec::new();
    for stream in &logical {
        for packet in &stream.packets {
            if packet.len() >= 7 && packet[0] == 1 && &packet[1..7] == b"vorbis" {
                streams.push((stream.serial, Vec::new()));
            }
            if let Some((_, packets)) = streams.last_mut() {
                packets.push(packet);
            }
        }
    }
    if streams.is_empty() {
        println!("=== VORBIS STREAM ===");
        field("codec", "not Vorbis (no identification header)");
        return Ok(());
    }
    for (index, (serial, stream)) in streams.iter().enumerate() {
        println!("=== VORBIS STREAM {} ===", index + 1);
        field("logical stream serial", &format!("{serial:#010x}"));
        let mut decoder = oc_vorbis::Decoder::new();
        let mut audio_packets = 0usize;
        let mut header_error: Option<String> = None;
        for (i, packet) in stream.iter().enumerate() {
            match decoder.decode_packet(packet) {
                Ok(samples) => {
                    if i >= 3 {
                        audio_packets += 1;
                    }
                    let _ = samples;
                }
                Err(error) => {
                    header_error = Some(error.to_string());
                    break;
                }
            }
        }
        if let Some(info) = decoder.info() {
            field("codec", "Vorbis I");
            field("channels", &info.channels.to_string());
            field("sample rate", &format!("{} Hz", info.sample_rate));
            field("blocksize 0 / 1", &format!("{} / {}", info.blocksize_0, info.blocksize_1));
            field(
                "bitrate (max/nominal/min)",
                &format!("{} / {} / {} bps", info.bitrate_maximum, info.bitrate_nominal, info.bitrate_minimum),
            );
            field("vendor", decoder.vendor());
            field("comments", &decoder.comments().len().to_string());
            for comment in decoder.comments().iter().take(8) {
                println!("    {comment}");
            }
            field("packets (headers + audio)", &format!("{} + {}", stream.len().min(3), audio_packets));
            field(
                "headers decoded",
                if decoder.is_ready() { "yes (identification, comment, setup)" } else { "partially" },
            );
            if let Some(error) = &header_error {
                field("decode error", error);
            }
            let granule = pages
                .iter()
                .filter(|p| p.serial == *serial)
                .rev()
                .find(|p| p.granulepos >= 0)
                .map(|p| p.granulepos);
            if let Some(g) = granule {
                field(
                    "final granule / duration",
                    &format!(
                        "{} samples ({:.3} s)",
                        g,
                        if info.sample_rate == 0 { 0.0 } else { g as f64 / info.sample_rate as f64 }
                    ),
                );
            }
        } else if let Some(error) = &header_error {
            field("codec", "Vorbis header rejected");
            field("error", error);
        } else {
            field("codec", "incomplete Vorbis headers");
        }
        println!();
    }
    Ok(())
}

fn probe(path: &str, scan_limit: usize) -> std::io::Result<()> {
    if File::open(path).is_ok_and(oc_heif::is_sequence) {
        return probe_heif_sequence(path);
    }
    {
        let mut head = [0u8; 4];
        if let Ok(mut f) = File::open(path) {
            if f.read_exact(&mut head).is_ok() && head == *b"OggS" {
                return probe_ogg(path);
            }
        }
    }
    {
        let mut head = [0u8; 4];
        if let Ok(mut f) = File::open(path) {
            if f.read_exact(&mut head).is_ok() && oc_mkv::is_mkv(&head) {
                return probe_mkv(path);
            }
            if oc_caf::is_caf(&head) {
                return probe_caf(path);
            }
        }
    }
    {
        let mut head = [0u8; 12];
        if let Ok(mut f) = File::open(path) {
            if f.read_exact(&mut head).is_ok() && oc_avi::is_avi(&head) {
                return probe_avi(path);
            }
        }
    }
    {
        let mut head = [0u8; 8];
        let read = File::open(path).and_then(|mut file| file.read_exact(&mut head));
        // FLAC frames in an MP4 file are not for this. What could be MPEG-TS has to
        // wait, as a few sync bytes can be there by chance.
        let mp4 = matches!(&head[4..], b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip");
        if read.is_ok() && !mp4 && probe_flac(path)? {
            return Ok(());
        }
    }
    {
        let mut head = [0u8; 8192];
        if let Ok(mut f) = File::open(path) {
            let n = f.read(&mut head).unwrap_or(0);
            if let Ok(Some(found)) = oc_cli::sound::probe_dts(Box::new(f)) {
                return probe_dts(path, found);
            }
            let found = File::open(path).map(|f| oc_cli::sound::probe_ac3(Box::new(f)));
            if let Ok(Ok(Some(found))) = found {
                return probe_ac3(path, found);
            }
            if oc_ts::is_ts(&head[..n]) {
                return probe_ts(path);
            }
        }
    }
    // A raw MPEG audio stream (Layer I, II or III) has no container: look
    // for a frame header before giving up on the MP4 reader. Neither has a
    // JPEG still or a Motion JPEG stream of concatenated frames.
    {
        let data = std::fs::read(path)?;
        let start = oc_mp3::skip_id3v2(&data);
        // Compressed audio in an MP4 file can look like a frame header, too.
        // A QuickTime file need not begin with `ftyp`.
        let first_box = data.get(4..8).unwrap_or_default();
        let boxes = [b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"];
        let mp4 = boxes.iter().any(|name| *name == first_box);
        // An application segment of a photo can have anything in it.
        if oc_mjpeg::is_jpeg(&data) && oc_mjpeg::starts_like_jpeg(&data) {
            return probe_jpeg(&data, path);
        }
        if !mp4 && oc_mp3::next_frame(&data, start).is_some() {
            return probe_mpeg_audio(path);
        }
        if !mp4 && oc_mjpeg::starts_like_jpeg(&data) {
            return probe_jpeg(&data, path);
        }
    }
    let movie = oc_mp4::open(path)?;
    println!("=== FILE ===");
    field("path", &movie.path);
    field("size", &format!("{} ({} bytes)", human(movie.file_size), movie.file_size));
    println!();

    println!("=== CONTAINER ===");
    field("major brand", &movie.major_brand);
    field("compatible brands", &movie.compatible_brands.join(" "));
    field("movie timescale", &movie.timescale.to_string());
    field("movie duration", &format!("{:.3} s", movie.duration_seconds()));
    let mdat_total: u64 = movie.mdat_ranges.iter().map(|(_, l)| *l).sum();
    field("mdat payload", &format!("{} in {} box(es)", human(mdat_total), movie.mdat_ranges.len()));
    let first_mdat = movie.mdat_ranges.first().map(|(o, _)| *o).unwrap_or(u64::MAX);
    field(
        "moov position",
        &format!(
            "offset {} ({})",
            movie.moov_offset,
            if movie.moov_offset < first_mdat {
                "before media data, faststart"
            } else {
                "after media data"
            }
        ),
    );
    field("tracks", &movie.tracks.len().to_string());
    println!("  top-level boxes:");
    for (name, off, size) in &movie.top_level {
        println!("    {:<6} offset {:>14}  size {:>14}  {}", name, off, size, human(*size));
    }
    println!();

    for track in &movie.tracks {
        println!("=== TRACK {} ({}) ===", track.id, track.handler_name());
        field("handler", &track.handler_name());
        field("enabled", &track.enabled.to_string());
        field("timescale", &track.timescale.to_string());
        field(
            "duration",
            &format!("{:.3} s ({} ticks)", track.duration_seconds(), track.duration),
        );
        // Of raw audio the table stops before the samples do.
        let samples = track.constant_samples.max(track.sample_count() as u64);
        field("samples", &samples.to_string());
        field("fps (from stts)", &format!("{:.3}", track.fps()));
        if let Some(entry) = &track.sample_entry {
            field("sample entry", &entry.codec_name());
            if let Some(cookie) = &entry.alac_cookie {
                alac_fields(cookie);
            } else if let Some(content) = &entry.opus_config {
                print_fields(&oc_cli::opus_fields::of_head(oc_opus::Head::parse_box(content)));
            } else if let Some(blocks) = &entry.flac_blocks {
                print_fields(&oc_cli::flac_fields::of_container(blocks));
            } else {
                field("resolution", &format!("{}x{}", track.width, track.height));
            }
            if let Some((br, mx, av)) = entry.btrt {
                field(
                    "btrt (bytes/s, avg)",
                    &format!("buffer {} max {} avg {}", br, mx, av),
                );
            }
            if &track.handler == b"vide" {
                let first = track.sample_table().into_iter().find(|(_, size)| *size != 0);
                let first = first.and_then(|(at, size)| {
                    oc_mp4::read_at(&mut File::open(path).ok()?, at, size as usize).ok()
                });
                if let Some(sample) = first.filter(|sample| oc_mjpeg::starts_like_jpeg(sample)) {
                    jpeg_fields(
                        &sample,
                        &oc_mjpeg::Container {
                            height: Some(entry.height.into()).filter(|&height| height != 0),
                            second_field_on_top: entry.is_bottom_field_first(),
                        },
                    );
                }
            }
            if entry.is_dts() {
                let mut file = File::open(path)?;
                let first = track.sample_table().into_iter().take(32);
                let first = first.map(|(at, size)| oc_mp4::read_at(&mut file, at, size as usize));
                let first = first.collect::<std::io::Result<Vec<_>>>()?;
                dts_fields(oc_cli::dts::describe(
                    first.iter().map(Vec::as_slice),
                    oc_dts::Options::default(),
                ));
            }
            if entry.is_ac3() {
                let mut file = File::open(path)?;
                let first = track.sample_table().into_iter().take(oc_cli::ac3::Describer::UNITS);
                let first = first.map(|(at, size)| oc_mp4::read_at(&mut file, at, size as usize));
                let first = first.collect::<std::io::Result<Vec<_>>>()?;
                ac3_fields(&oc_cli::ac3::describe(first.iter().map(Vec::as_slice)));
            }
            if let Some(colr) = &entry.colr {
                field("colr", &colr.to_string());
            }
            if let Some((hs, vs)) = entry.pasp {
                field("pasp", &format!("{}:{}", hs, vs));
            }
        }
        let bytes: u64 = track.stsz.iter().map(|s| *s as u64).sum();
        field("total sample bytes", &human(bytes));
        if track.duration_seconds() > 0.0 {
            field(
                "average bitrate",
                &format!("{:.2} Mbit/s", bytes as f64 * 8.0 / track.duration_seconds() / 1e6),
            );
        }
        if !track.stss.is_empty() {
            field("sync samples (stss)", &track.stss.len().to_string());
            let mut gap = 0u32;
            for pair in track.stss.windows(2) {
                gap = gap.max(pair[1] - pair[0]);
            }
            field("max sync interval", &format!("{} frames", gap));
        }
        println!();
    }

    let track = match movie.video_track() {
        Some(t) => t,
        None => {
            println!("no video track found");
            return Ok(());
        }
    };
    let entry = match &track.sample_entry {
        Some(e) => e,
        None => {
            println!("video track has no sample entry");
            return Ok(());
        }
    };
    let hvcc = match &entry.hvc_c {
        Some(h) => h.clone(),
        None => {
            println!("video track is not HEVC (sample entry {})", entry.codec_name());
            return Ok(());
        }
    };

    println!("=== HEVC DECODER CONFIGURATION (hvcC) ===");
    let entry_name = fourcc(&entry.fourcc);
    field("sample entry fourcc", &entry_name);
    let codec = hvcc.codec_string(&entry_name);
    field("RFC 6381 codec string", &codec);
    field(
        "profile",
        &format!(
            "{}{} (profile_idc {})",
            if hvcc.general_profile_space == 0 { "" } else { "space " },
            match hvcc.general_profile_idc {
                1 => "Main",
                2 => "Main 10",
                3 => "Main Still Picture",
                4 => "Range Extensions",
                _ => "unknown",
            },
            hvcc.general_profile_idc
        ),
    );
    field(
        "tier / level",
        &format!(
            "{} tier, level {:.1} (idc {})",
            if hvcc.general_tier_flag == 1 { "High" } else { "Main" },
            hvcc.general_level_idc as f32 / 30.0,
            hvcc.general_level_idc
        ),
    );
    field(
        "profile compatibility",
        &format!("0x{:08X}", hvcc.general_profile_compatibility_flags),
    );
    field(
        "constraint flags",
        &format!("0x{:012X}", hvcc.general_constraint_indicator_flags),
    );
    field(
        "chroma / bit depth",
        &format!(
            "{} / {}-bit luma, {}-bit chroma",
            chroma_name(hvcc.chroma_format as u32),
            hvcc.bit_depth_luma_minus8 + 8,
            hvcc.bit_depth_chroma_minus8 + 8
        ),
    );
    field("length size", &format!("{} bytes", hvcc.length_size()));
    field(
        "temporal layers",
        &format!("{} (nested {})", hvcc.num_temporal_layers, hvcc.temporal_id_nested),
    );
    field(
        "parallelism type",
        &format!(
            "{}",
            match hvcc.parallelism_type {
                0 => "none",
                1 => "slices",
                2 => "tiles",
                3 => "wavefront (WPP)",
                _ => "reserved",
            }
        ),
    );
    field("min spatial segmentation", &format!("{}", hvcc.min_spatial_segmentation_idc));
    field("avg frame rate", &format!("{} (0 = unspecified)", hvcc.avg_frame_rate));
    field(
        "parameter set arrays",
        &format!(
            "{} arrays, {} NAL units",
            hvcc.arrays.len(),
            hvcc.arrays.iter().map(|(_, _, v)| v.len()).sum::<usize>()
        ),
    );
    for (nal_type, complete, units) in &hvcc.arrays {
        println!(
            "    {:<12} {} unit(s), complete flag {}",
            nal::nal_type_name(*nal_type),
            units.len(),
            complete
        );
    }
    println!();

    println!("=== PARAMETER SETS ===");
    let sps_nals: Vec<Vec<u8>> = hvcc
        .nal_units(33)
        .into_iter()
        .map(|s| s.to_vec())
        .collect();
    let pps_nals: Vec<Vec<u8>> = hvcc
        .nal_units(34)
        .into_iter()
        .map(|s| s.to_vec())
        .collect();
    let vps_nals: Vec<Vec<u8>> = hvcc
        .nal_units(32)
        .into_iter()
        .map(|s| s.to_vec())
        .collect();
    let sps = sps_nals.first().and_then(|n| Sps::parse_nal(n).ok());
    let pps = pps_nals.first().and_then(|n| Pps::parse_nal(n).ok());
    let vps = vps_nals.first().and_then(|n| Vps::parse_nal(n).ok());
    field(
        "VPS / SPS / PPS in hvcC",
        &format!("{} / {} / {}", vps_nals.len(), sps_nals.len(), pps_nals.len()),
    );
    if let Some(vps) = &vps {
        field(
            "VPS id / sub-layers",
            &format!("{} / {}", vps.id, vps.max_sub_layers_minus1 + 1),
        );
    }
    if let Some(sps) = &sps {
        let (cw, ch) = sps.crop_window();
        field(
            "coded size",
            &format!("{}x{} ({}x{} CTB of {} px)", sps.width, sps.height, sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs(), sps.ctb_size()),
        );
        field(
            "cropped size",
            &format!("{}x{} ({} pixels)", cw, ch, cw as u64 * ch as u64),
        );
        field(
            "conformance window",
            &format!("{:?}", sps.conf_win),
        );
        field(
            "profile (from SPS PTL)",
            &format!(
                "{} / {} / level {:.1}",
                sps.profile_tier_level.profile_name(),
                sps.profile_tier_level.tier_name(),
                sps.profile_tier_level.level()
            ),
        );
        field(
            "chroma format",
            &format!(
                "{}{}",
                chroma_name(sps.chroma_format_idc),
                if sps.separate_colour_plane { " (separate planes)" } else { "" }
            ),
        );
        field(
            "bit depth",
            &format!("luma {} / chroma {}", sps.bit_depth_luma, sps.bit_depth_chroma),
        );
        field(
            "coding block sizes",
            &format!(
                "min CU {} px, CTB {} px, transform {}..{} px",
                sps.min_cb_size(),
                sps.ctb_size(),
                1 << sps.log2_min_tb,
                sps.max_tb_size()
            ),
        );
        field(
            "transform depth (intra/inter)",
            &format!(
                "{} / {}",
                sps.max_transform_hierarchy_depth_intra, sps.max_transform_hierarchy_depth_inter
            ),
        );
        field(
            "tools",
            &format!(
                "SAO={} AMP={} PCM={} temporal_mvp={} strong_intra_smoothing={} scaling_lists={}",
                sps.sao_enabled,
                sps.amp_enabled,
                sps.pcm_enabled,
                sps.temporal_mvp_enabled,
                sps.strong_intra_smoothing,
                sps.scaling_list_enabled
            ),
        );
        field(
            "short term RPS",
            &format!("{} set(s), max POC LSB bits {}", sps.num_short_term_ref_pic_sets, sps.log2_max_poc_lsb),
        );
        if std::env::var_os("OC_RPS").is_some() {
            for (i, set) in sps.st_rps.iter().enumerate() {
                eprintln!(
                    "rps[{}] neg {:?} used {:?} pos {:?} used {:?}",
                    i, set.delta_poc_s0, set.used_s0, set.delta_poc_s1, set.used_s1
                );
            }
        }
        field(
            "long term RPS",
            &format!(
                "enabled {} / {} SPS entr(ies)",
                sps.long_term_ref_pics_present, sps.num_long_term_ref_pics_sps
            ),
        );
        field(
            "DPB (max buffering / reorder)",
            &format!(
                "{:?} / {:?}",
                sps.max_dec_pic_buffering.iter().max().unwrap_or(&0),
                sps.max_num_reorder.iter().max().unwrap_or(&0)
            ),
        );
        if let Some(vui) = &sps.vui {
            let mut parts = Vec::new();
            if let Some((hs, vs)) = vui.sar {
                parts.push(format!("SAR {}:{}", hs, vs));
            }
            if let Some(p) = vui.colour_primaries {
                parts.push(format!("primaries {}", primaries_name(p)));
            }
            if let Some(t) = vui.transfer_characteristics {
                parts.push(format!("transfer {}", transfer_name(t)));
            }
            if let Some(m) = vui.matrix_coeffs {
                parts.push(format!("matrix {}", matrix_name(m)));
            }
            parts.push(format!("full_range {}", vui.video_full_range));
            if let Some((units, scale, _)) = vui.timing {
                if units > 0 {
                    parts.push(format!("timing {}/{}", scale, units));
                }
            }
            field("VUI", &parts.join(", "));
            if let Some(bsr) = &vui.bitstream_restriction {
                field(
                    "bitstream restriction",
                    &format!(
                        "tiles_fixed={} mv_over_boundaries={} max_mv_len {}x{}",
                        bsr.tiles_fixed_structure,
                        bsr.motion_vectors_over_pic_boundaries,
                        bsr.log2_max_mv_length_horizontal,
                        bsr.log2_max_mv_length_vertical
                    ),
                );
            }
        }
        if let Some(hvcc_chroma) = Some(hvcc.chroma_format) {
            if hvcc_chroma as u32 != sps.chroma_format_idc {
                field("WARNING", "hvcC chroma format disagrees with SPS");
            }
        }
        if hvcc.general_profile_idc != sps.profile_tier_level.profile_idc {
            field("WARNING", "hvcC profile disagrees with SPS profile");
        }
        if hdr_like(sps) {
            field(
                "HDR indicators",
                "PQ/HLG transfer or BT.2020 primaries present",
            );
        }
    }
    if let Some(pps) = &pps {
        field(
            "PPS id / SPS id",
            &format!("{} / {}", pps.id, pps.sps_id),
        );
        field(
            "tiles / WPP / deblocking",
            &format!(
                "tiles={} ({}x{}) wpp={} deblock={}",
                pps.tiles_enabled,
                pps.num_tile_columns,
                pps.num_tile_rows,
                pps.entropy_coding_sync_enabled,
                !pps.deblocking_filter_disabled
            ),
        );
        field(
            "init QP",
            &format!("26 + {} = {}", pps.init_qp_minus26, 26 + pps.init_qp_minus26),
        );
        field(
            "tools",
            &format!(
                "weighted_pred={} weighted_bipred={} sign_data_hiding={} transquant_bypass={}",
                pps.weighted_pred, pps.weighted_bipred, pps.sign_data_hiding, pps.transquant_bypass_enabled
            ),
        );
    }
    println!();

    println!("=== STREAM STRUCTURE (first {} samples) ===", scan_limit);
    let (histogram, slice_types, sizes, sync_every) = scan_samples(&movie, track, scan_limit)?;
    if !sizes.is_empty() {
        let total: u64 = sizes.iter().map(|(_, s)| *s).sum();
        let max = sizes.iter().map(|(_, s)| *s).max().unwrap_or(0);
        let min = sizes.iter().map(|(_, s)| *s).min().unwrap_or(0);
        field(
            "sample sizes",
            &format!("min {} / avg {} / max {}", human(min), human(total / sizes.len() as u64), human(max)),
        );
    }
    if !sync_every.is_empty() {
        field(
            "keyframe interval",
            &format!("{:?} frames", sync_every),
        );
    }
    let mut hist_parts = Vec::new();
    for (t, count) in &histogram {
        hist_parts.push(format!("{}({}):{}", nal::nal_type_name(*t), t, count));
    }
    field("NAL units", &hist_parts.join("  "));
    if !slice_types.is_empty() {
        field("IRAP slice types", &slice_types.iter().collect::<String>());
    }
    println!();

    println!("=== PLAYBACK VERDICT ===");
    let mut issues: Vec<String> = Vec::new();
    let bit_depth = hvcc.bit_depth_luma_minus8 + 8;
    if entry_name == "hev1" {
        issues.push(
            "sample entry is hev1: parameter sets are in-band. Windows Media Foundation expects hvc1 and will report a missing codec even when the HEVC extension is installed. Remux (ocremux) is the fix, not a re-encode.".to_string(),
        );
    }
    if bit_depth > 8 {
        issues.push(format!(
            "{}-bit HEVC requires the HEVC Video Extension with Main 10 support (Windows 10/11 HEVC Video Extensions, 0.99 USD in the Store).",
            bit_depth
        ));
    } else {
        issues.push(
            "8-bit HEVC still needs the HEVC Video Extensions package on Windows: the codec is not shipped with the OS, which is exactly the codec not found, hevc error.".to_string(),
        );
    }
    if hvcc.chroma_format != 1 {
        issues.push(format!(
            "chroma format {} is not 4:2:0; hardware decoders and the Store extension may reject it.",
            chroma_name(hvcc.chroma_format as u32)
        ));
    }
    for i in &issues {
        println!("  - {}", i);
    }
    Ok(())
}

fn hdr_like(sps: &Sps) -> bool {
    if let Some(vui) = &sps.vui {
        if let Some(t) = vui.transfer_characteristics {
            if t == 16 || t == 18 {
                return true;
            }
        }
        if let Some(p) = vui.colour_primaries {
            if p == 9 {
                return true;
            }
        }
    }
    false
}

fn print_usage() {
    println!("usage: ocprobe <file.mp4|file.mkv|file.avi|file.ts|file.heif|file.ogg|file.flac|file.mjpeg> [--scan N]");
}

fn probe_avi(path: &str) -> std::io::Result<()> {
    let movie = oc_avi::OwnedMovie::open_file(path)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    println!("=== FILE ===");
    field("path", path);
    if let Ok(meta) = std::fs::metadata(path) {
        field(
            "size",
            &format!("{} ({} bytes)", human(meta.len()), meta.len()),
        );
    }
    println!();
    println!("=== CONTAINER ===");
    field("format", "RIFF AVI");
    let header = movie.header();
    field(
        "frame rate",
        &format!(
            "{:.3} fps ({} us per frame)",
            header.fps(),
            header.micro_sec_per_frame
        ),
    );
    field("declared frames", &header.total_frames.to_string());
    field(
        "resolution",
        &format!("{}x{}", header.width, header.height),
    );
    field("header streams", &header.streams.to_string());
    field("header flags", &format!("0x{:08X}", header.flags));
    field("movi offset", &movie.movie().movi_offset.to_string());
    if let Some(frames) = movie.movie().open_dml_frames {
        field("OpenDML frames", &frames.to_string());
    }
    match movie.movie().index_offset {
        Some(offset) => field(
            "index (idx1)",
            &format!("{} entries at offset {} (base {})", movie.index().len(), offset, movie.movie().index_base),
        ),
        None => field("index (idx1)", "none"),
    }
    field("tracks", &movie.tracks().len().to_string());
    println!();
    for track in movie.tracks() {
        let kind = match track.kind {
            oc_avi::TrackKind::Video => "video",
            oc_avi::TrackKind::Audio => "audio",
            oc_avi::TrackKind::Other => "other",
        };
        println!("=== TRACK {} ({}) ===", track.number, kind);
        if track.codec.name() == "unknown" {
            field("codec", &track.codec_tag);
        } else {
            field("codec", &format!("{} ({})", track.codec.name(), track.codec_tag));
        }
        if !track.name.is_empty() {
            field("name", &track.name);
        }
        field("handler", &fourcc(&track.handler));
        field("enabled", &track.enabled.to_string());
        if track.kind == oc_avi::TrackKind::Video {
            field("resolution", &format!("{}x{}", track.width, track.height));
            if track.top_down {
                field("row order", "top-down");
            }
        }
        if track.kind == oc_avi::TrackKind::Audio {
            field(
                "audio",
                &format!(
                    "{} Hz, {} ch, {} bit, block align {}",
                    track.sample_rate,
                    track.channels,
                    track.bit_depth,
                    track.block_align
                ),
            );
        }
        field(
            "timebase",
            &format!("{}/{} s per sample ({:.3} fps)", track.scale, track.rate, track.fps()),
        );
        field("declared duration", &format!("{:.3} s", track.duration_ns() as f64 / 1e9));
        if !track.extradata.is_empty() {
            field("extradata", &format!("{} bytes", track.extradata.len()));
            if track.codec_tag.contains("FLAC") {
                print_fields(&oc_cli::flac_fields::of_container(track.extradata));
            }
        }
        let samples: Vec<&oc_avi::Sample<'_>> =
            movie.samples().iter().filter(|s| s.track == track.number as usize).collect();
        match track.inner_format_tag() {
            0x2000 => ac3_fields(&describe_ac3(samples.iter().map(|s| s.data))),
            0x2001 => {
                let start: Vec<&[u8]> = samples.iter().take(64).map(|s| s.data).collect();
                let start = start.concat();
                let units = oc_dts::stream::Units::new(&start);
                dts_fields(oc_cli::dts::describe(units, oc_dts::Options::default()));
            }
            _ => {}
        }
        field("samples", &samples.len().to_string());
        let bytes: usize = samples.iter().map(|s| s.data.len()).sum();
        field("total sample bytes", &human(bytes as u64));
        let keyframes = samples.iter().filter(|s| s.keyframe).count();
        field("keyframes", &keyframes.to_string());
        if let Some(first) = samples.first() {
            if oc_mjpeg::starts_like_jpeg(first.data) {
                let height = Some(track.height as usize).filter(|&height| height != 0);
                let container = oc_mjpeg::Container { height, ..Default::default() };
                jpeg_fields(first.data, &container);
            }
            field("first pts", &format!("{:.3} s", first.pts_ns as f64 / 1e9));
        }
        if let Some(last) = samples.last() {
            field("last pts", &format!("{:.3} s", last.pts_ns as f64 / 1e9));
        }
        println!();
    }
    Ok(())
}

/// What the first access units of a DTS track say.
fn dts_fields(info: Option<oc_cli::dts::Info>) {
    let Some(info) = info else {
        field("audio", "DTS, but no frame found");
        return;
    };
    field("audio", &info.to_string());
    if info.source_rate > info.sample_rate {
        let text = format!("{} Hz; what lies above the rate shown is not decoded", info.source_rate);
        field("source", &text);
    }
    if info.profile == oc_dts::Profile::MasterAudio {
        let state = if info.lossless {
            "yes"
        } else {
            "not certain for every frame"
        };
        field("decodes without loss", state);
    }
    if info.beyond {
        field("beyond the channel bed", "objects or height channels (DTS:X), not decoded");
    }
    if info.channel_mask != 0 {
        field("channel mask", &format!("0x{:x}", info.channel_mask));
    }
    if info.unit != 0 {
        field("samples per access unit", &info.unit.to_string());
    }
    let contents = &info.contents;
    if contents.assets.len() > 1 {
        for (number, asset) in contents.assets.iter().enumerate() {
            let name = oc_cli::dts::asset_name(asset.as_ref());
            field("programme", &format!("{number}: {name}"));
        }
    }
    if contents.presentations.len() > 1 || contents.assets.len() > 1 {
        for (number, assets) in contents.presentations.iter().enumerate() {
            let assets: Vec<String> = assets.iter().map(usize::to_string).collect();
            field("presentation", &format!("{number}: programme {}", assets.join(" + ")));
        }
    }
    if let Some(problem) = &info.problem {
        field("problem", &problem.to_string());
    }
}

fn probe_dts(path: &str, found: oc_cli::sound::DtsFile) -> std::io::Result<()> {
    let oc_cli::sound::DtsFile {
        container,
        info,
        units,
    } = found;
    let size = std::fs::metadata(path)?.len();
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(size), size));
    println!();
    println!("=== DTS in {container} ===");
    let time = info.as_ref().filter(|info| info.sample_rate > 0);
    let time = time.map(|info| info.unit as f64 / info.sample_rate as f64);
    dts_fields(info);
    field("access units", &units.to_string());
    if let Some(time) = time {
        field("duration", &format!("{:.3} s", units as f64 * time));
    }
    Ok(())
}

/// The same of a stream that the container cuts anywhere.
fn describe_ac3<'a>(pieces: impl Iterator<Item = &'a [u8]>) -> Result<oc_ac3::Description, String> {
    let start = pieces.take(64).collect::<Vec<_>>().concat();
    let mut at = 0;
    let units = std::iter::from_fn(|| {
        let oc_ac3::stream::Found::Unit(unit) = oc_ac3::stream::find_unit(&start[at..], true) else {
            return None;
        };
        let whole = start.get(at + unit.start..at + unit.end);
        at += unit.end;
        whole
    });
    oc_cli::ac3::describe(units.take(oc_cli::ac3::Describer::UNITS))
}

/// What the first access units of an AC-3 or E-AC-3 track say.
fn ac3_fields(unit: &Result<oc_ac3::Description, String>) {
    let unit = match unit {
        Ok(unit) => unit,
        Err(problem) => {
            field("audio", &format!("AC-3, but {problem}"));
            return;
        }
    };
    let header = &unit.header;
    let count = unit.speakers.len();
    let rate = header.sample_rate;
    field("audio", &format!("{}, {rate} Hz, {count} ch", oc_cli::ac3::name(unit)));
    field("speakers", &oc_cli::ac3::speaker_names(&unit.speakers));
    field("bitrate", &format!("{} kbit/s", unit.bit_rate / 1000));
    field("bitstream id", &header.version.to_string());
    field("samples per access unit", &unit.samples.to_string());
    field("speech level (dialnorm)", &format!("-{} dB", header.dialogue_level[0]));
    if unit.dependent > 0 {
        field("dependent substreams", &unit.dependent.to_string());
    }
    if unit.others > 0 {
        field("other programmes", &format!("{}, see ocaudio --programme", unit.others));
    }
    if header.objects {
        field("beyond the channel bed", "objects (Atmos), not decoded");
    }
}

fn probe_ac3(path: &str, found: oc_cli::sound::Ac3File) -> std::io::Result<()> {
    let size = std::fs::metadata(path)?.len();
    println!("=== FILE ===");
    field("path", path);
    field("size", &format!("{} ({} bytes)", human(size), size));
    println!();
    println!("=== AC-3 in {} ===", found.container);
    ac3_fields(&found.unit);
    field("access units", &found.units.to_string());
    if let Ok(unit) = &found.unit {
        let time = found.samples as f64 / f64::from(unit.header.sample_rate);
        field("duration", &format!("{time:.3} s"));
    }
    Ok(())
}

/// What `ocaudio` still plays of a file that is cut off or has lost packets.
fn probe_damaged_ts(path: &str, error: oc_ts::Error) -> std::io::Result<()> {
    let mut file = File::open(path)?;
    let tracks = oc_ts::find_tracks(&mut file)?;
    let is_read = |codec| matches!(codec, oc_ts::Codec::Ac3 | oc_ts::Codec::Eac3 | oc_ts::Codec::Dts);
    if !tracks.iter().any(|track| is_read(track.codec)) {
        let kind = std::io::ErrorKind::InvalidData;
        return Err(std::io::Error::new(kind, error.to_string()));
    }
    println!("=== FILE ===");
    field("path", path);
    field("format", "MPEG-2 transport stream");
    field("damaged", &error.to_string());
    println!();
    for (i, track) in tracks.iter().enumerate() {
        println!("=== TRACK {i} ===");
        field("pid", &format!("0x{:04x}", track.pid));
        field("codec", track.codec.name());
        if is_read(track.codec) {
            let stream = oc_ts::ElementaryStream::new(File::open(path)?, track.pid);
            let mut start = Vec::new();
            if let Ok(stream) = stream {
                stream.take(256 << 10).read_to_end(&mut start)?;
            }
            if track.codec == oc_ts::Codec::Dts {
                let units = oc_dts::stream::Units::new(&start);
                dts_fields(oc_cli::dts::describe(units, oc_dts::Options::default()));
            } else {
                ac3_fields(&describe_ac3(std::iter::once(&start[..])));
            }
        }
        println!();
    }
    Ok(())
}

fn probe_ts(path: &str) -> std::io::Result<()> {
    let movie = match oc_ts::OwnedMovie::open_file(path) {
        Ok(movie) => movie,
        Err(error) => return probe_damaged_ts(path, error),
    };
    println!("=== FILE ===");
    field("path", path);
    if let Ok(meta) = std::fs::metadata(path) {
        field(
            "size",
            &format!("{} ({} bytes)", human(meta.len()), meta.len()),
        );
    }
    println!();
    println!("=== CONTAINER ===");
    let mut head = Vec::new();
    File::open(path)?.take(8192).read_to_end(&mut head)?;
    let size = match oc_ts::sniff(&head).map(|found| found.format) {
        Some(oc_ts::PacketFormat::M2ts192) => 192,
        _ => 188,
    };
    field("format", &format!("MPEG-2 transport stream ({size}-byte packets)"));
    field("programs", &movie.programs().len().to_string());
    field("tracks", &movie.tracks().len().to_string());
    field("pcr entries", &movie.pcrs().len().to_string());
    if let Some(first) = movie.pcrs().first() {
        field(
            "first pcr",
            &format!(
                "{:.3} s on PID 0x{:04x}",
                first.pcr_ns as f64 / 1e9,
                first.pid
            ),
        );
    }
    if let Some(last) = movie.pcrs().last() {
        field(
            "last pcr",
            &format!(
                "{:.3} s on PID 0x{:04x}",
                last.pcr_ns as f64 / 1e9,
                last.pid
            ),
        );
    }
    println!();
    for program in movie.programs() {
        println!("=== PROGRAM {} ===", program.number);
        field("pmt pid", &format!("0x{:04x}", program.pmt_pid));
        field("pcr pid", &format!("0x{:04x}", program.pcr_pid));
        if !program.descriptors.is_empty() {
            field(
                "descriptors",
                &format!("{} bytes", program.descriptors.len()),
            );
        }
        println!();
    }
    for (i, track) in movie.tracks().iter().enumerate() {
        let kind = match track.kind {
            oc_ts::TrackKind::Video => "video",
            oc_ts::TrackKind::Audio => "audio",
            oc_ts::TrackKind::Other => "other",
        };
        println!("=== TRACK {} ({}) ===", i, kind);
        field("pid", &format!("0x{:04x}", track.pid));
        field("program", &track.program_number.to_string());
        field("stream type", &format!("0x{:02x}", track.stream_type));
        field("codec", track.codec.name());
        if track.codec == oc_ts::Codec::Opus {
            let head = oc_opus::Head::parse_descriptors(&track.descriptors);
            print_fields(&oc_cli::opus_fields::of_head(head));
        }
        if let Some(registration) = track.registration {
            field(
                "registration",
                &String::from_utf8_lossy(&registration).into_owned(),
            );
        }
        if !track.descriptors.is_empty() {
            field("descriptors", &format!("{} bytes", track.descriptors.len()));
        }
        let samples: Vec<&oc_ts::Sample> =
            movie.samples().iter().filter(|s| s.track == i).collect();
        if track.codec == oc_ts::Codec::Dts {
            let start: Vec<&[u8]> = samples.iter().take(64).map(|s| &s.data[..]).collect();
            let start = start.concat();
            let units = oc_dts::stream::Units::new(&start);
            dts_fields(oc_cli::dts::describe(units, oc_dts::Options::default()));
        }
        if matches!(track.codec, oc_ts::Codec::Ac3 | oc_ts::Codec::Eac3) {
            ac3_fields(&describe_ac3(samples.iter().map(|s| &s.data[..])));
        }
        field("samples", &samples.len().to_string());
        let bytes: usize = samples.iter().map(|s| s.data.len()).sum();
        field("total sample bytes", &human(bytes as u64));
        let keyframes = samples.iter().filter(|s| s.keyframe).count();
        field("keyframes", &keyframes.to_string());
        if let Some(first) = samples.first() {
            if let Some(pts) = first.pts_ns {
                field("first pts", &format!("{:.3} s", pts as f64 / 1e9));
            }
        }
        if let Some(last) = samples.last() {
            if let Some(pts) = last.pts_ns {
                field("last pts", &format!("{:.3} s", pts as f64 / 1e9));
            }
        }
        println!();
    }
    Ok(())
}

fn probe_mkv(path: &str) -> std::io::Result<()> {
    let movie = oc_mkv::OwnedMovie::open_file(path)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    println!("=== FILE ===");
    field("path", path);
    if let Ok(meta) = std::fs::metadata(path) {
        field("size", &format!("{} ({} bytes)", human(meta.len()), meta.len()));
    }
    println!();
    println!("=== CONTAINER ===");
    field("doctype", movie.doc_type());
    field("timestamp scale", &format!("{} ns", movie.timestamp_scale_ns()));
    match movie.duration_ns() {
        Some(d) => field("duration", &format!("{:.3} s", d / 1e9)),
        None => field("duration", "unknown"),
    }
    field("tracks", &movie.tracks().len().to_string());
    field("cues", &movie.cues().len().to_string());
    println!();
    for (i, track) in movie.tracks().iter().enumerate() {
        let kind = match track.kind {
            oc_mkv::TrackKind::Video => "video",
            oc_mkv::TrackKind::Audio => "audio",
            oc_mkv::TrackKind::Subtitle => "subtitle",
            oc_mkv::TrackKind::Other(n) => {
                println!("=== TRACK {} (type {}) ===", track.number, n);
                field("codec", &track.codec_id);
                continue;
            }
        };
        println!("=== TRACK {} ({}) ===", track.number, kind);
        field("codec", &track.codec_id);
        if !track.encodings.is_plain() {
            field("encodings of frames", &track.encodings.to_string());
        }
        field("uid", &track.uid.to_string());
        field("enabled", &track.enabled.to_string());
        field("default", &track.is_default.to_string());
        if track.kind == oc_mkv::TrackKind::Video {
            field("resolution", &format!("{}x{}", track.width, track.height));
        }
        if track.kind == oc_mkv::TrackKind::Audio {
            field(
                "audio",
                &format!(
                    "{} Hz, {} ch, {} bit",
                    track.sample_rate, track.channels, track.bit_depth
                ),
            );
            if track.codec_id == "A_ALAC" {
                alac_fields(&track.codec_private);
            }
            if track.codec_id == "A_OPUS" {
                let head = oc_opus::Head::parse(&track.codec_private);
                print_fields(&oc_cli::opus_fields::of_head(head));
            }
            if track.codec_id == "A_FLAC" {
                print_fields(&oc_cli::flac_fields::of_container(&track.codec_private));
            }
        }
        let samples: Vec<&oc_mkv::Sample<'_>> = movie
            .samples()
            .iter()
            .filter(|s| s.track == i)
            .collect();
        if oc_cli::dts::is_matroska_dts(&track.codec_id) {
            let invalid = |e: oc_mkv::Error| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
            };
            let mut unpack = movie.frame_decoder(i).map_err(invalid)?;
            let first = samples.iter().take(32);
            let first: Vec<_> = first.filter_map(|s| unpack.decode(s.stored).ok()).collect();
            dts_fields(oc_cli::dts::describe(
                first.iter().map(|frame| &frame[..]),
                oc_dts::Options::default(),
            ));
        }
        if oc_cli::ac3::is_matroska_ac3(&track.codec_id) {
            let invalid = |e: oc_mkv::Error| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
            };
            let mut unpack = movie.frame_decoder(i).map_err(invalid)?;
            let first = samples.iter().take(oc_cli::ac3::Describer::UNITS);
            let first: Vec<_> = first.filter_map(|s| unpack.decode(s.stored).ok()).collect();
            ac3_fields(&oc_cli::ac3::describe(first.iter().map(|frame| &frame[..])));
        }
        field("samples", &samples.len().to_string());
        let bytes: usize = samples.iter().map(|s| s.stored.len()).sum();
        field("total sample bytes", &human(bytes as u64));
        let keyframes = samples.iter().filter(|s| s.keyframe).count();
        field("keyframes", &keyframes.to_string());
        if let Some(first) = samples.first() {
            if oc_mjpeg::starts_like_jpeg(first.stored) {
                let height = Some(track.height as usize).filter(|&height| height != 0);
                let container = oc_mjpeg::Container { height, ..Default::default() };
                jpeg_fields(first.stored, &container);
            }
            field("first pts", &format!("{:.3} s", first.pts_ns as f64 / 1e9));
        }
        if track.default_duration_ns > 0 {
            field(
                "default duration",
                &format!("{:.3} ms", track.default_duration_ns as f64 / 1e6),
            );
        }
        println!();
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut path: Option<String> = None;
    let mut scan = 300usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--scan" => {
                i += 1;
                scan = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(300);
            }
            "-h" | "--help" => {
                print_usage();
                return;
            }
            other => path = Some(other.to_string()),
        }
        i += 1;
    }
    let path = match path {
        Some(p) => p,
        None => {
            print_usage();
            std::process::exit(2);
        }
    };
    if let Err(e) = probe(&path, scan) {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}
