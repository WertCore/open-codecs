//! What `ocprobe` says about Opus.

use oc_opus::{Bandwidth, Head, Mode, Toc};

use crate::Fields;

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
