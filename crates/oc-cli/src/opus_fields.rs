//! What `ocprobe` says about Opus.

use oc_opus::{Bandwidth, Head, Mode, Toc};

/// Labels and values, in the order to print.
pub type Fields = Vec<(&'static str, String)>;

/// The identification header, or why it is none.
pub fn of_head(head: Result<Head, oc_opus::Error>) -> Fields {
    let head = match head {
        Ok(head) => head,
        Err(error) => return vec![("audio", format!("Opus, {error}"))],
    };
    let family = match head.family {
        0 => "mono or stereo",
        1 => "surround, in the order of Vorbis",
        2 => "ambisonics",
        3 => "ambisonics with a matrix",
        _ => "channels without a meaning",
    };
    let streams = format!("{}, {} of them coupled", head.streams, head.coupled);
    vec![
        ("audio", format!("Opus, 48000 Hz, {} ch", head.channels)),
        (
            "channel mapping",
            format!("family {} ({family})", head.family),
        ),
        ("streams", streams),
        ("pre-skip", format!("{} samples", head.pre_skip)),
        ("input sample rate", format!("{} Hz", head.input_rate)),
        (
            "output gain",
            format!("{:.2} dB", f32::from(head.gain) / 256.0),
        ),
    ]
}

/// What a packet says of itself.
pub fn of_packet(packet: &[u8]) -> Fields {
    let Some(&first) = packet.first() else {
        return Vec::new();
    };
    let toc = Toc::parse(first);
    let mode = match toc.mode {
        Mode::Silk => "SILK",
        Mode::Hybrid => "hybrid",
        Mode::Celt => "CELT",
    };
    let bandwidth = match toc.bandwidth {
        Bandwidth::Narrow => "narrowband",
        Bandwidth::Medium => "mediumband",
        Bandwidth::Wide => "wideband",
        Bandwidth::SuperWide => "super-wideband",
        Bandwidth::Full => "fullband",
    };
    let duration = toc.frame_size as f32 / 48.0;
    let channels = if toc.stereo { "stereo" } else { "mono" };
    vec![(
        "first packet",
        format!("{mode}, {bandwidth}, {channels}, frames of {duration} ms"),
    )]
}

/// The Opus streams of an Ogg file, each with its serial number.
pub fn of_ogg(file: impl std::io::Read) -> std::io::Result<Vec<(u32, Fields)>> {
    struct Stream {
        fields: Fields,
        serial: u32,
        open: bool,
        packets: u64,
        pre_skip: i64,
        /// The position of the first sample, once it is known, and the last one.
        start: Option<i64>,
        page: i64,
        end: i64,
    }
    let mut streams: Vec<Stream> = Vec::new();
    let mut reader = oc_ogg::Reader::new(file);
    let mut packet = Vec::new();
    while let Some(found) = reader.next_packet(&mut packet)? {
        let current = streams
            .iter_mut()
            .find(|s| s.open && s.serial == found.serial);
        if found.first {
            if let Some(stream) = current {
                stream.open = false;
            }
            if oc_opus::is_head(&packet) {
                let head = Head::parse(&packet);
                streams.push(Stream {
                    pre_skip: head.as_ref().map_or(0, |head| head.pre_skip.into()),
                    fields: of_head(head),
                    serial: found.serial,
                    open: true,
                    packets: 0,
                    start: None,
                    page: 0,
                    end: 0,
                });
            }
            continue;
        }
        let Some(stream) = current else { continue };
        stream.packets += 1;
        stream.open = !found.last;
        // The first one has the comments.
        if stream.packets > 1 {
            if stream.packets == 2 {
                stream.fields.extend(of_packet(&packet));
            }
            stream.page += oc_opus::samples(&packet).unwrap_or(0) as i64;
            if let Some(end) = found.granule {
                stream.end = end;
                let start = if found.last { 0 } else { end - stream.page };
                stream.start.get_or_insert(start);
                stream.page = 0;
            }
        }
    }
    let describe = |mut stream: Stream| {
        let count = stream.packets.saturating_sub(1);
        stream.fields.push(("packets", count.to_string()));
        let length = stream.end - stream.start.unwrap_or(0) - stream.pre_skip;
        let length = length.max(0);
        let seconds = length as f64 / 48_000.0;
        let value = format!("{length} samples ({seconds:.3} s)");
        stream.fields.push(("duration", value));
        (stream.serial, stream.fields)
    };
    Ok(streams.into_iter().map(describe).collect())
}
