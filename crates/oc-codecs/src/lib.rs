//! The codecs this distribution ships.
//!
//! Each module is a thin adapter from a pure codec crate onto [`oc_media`].
//! Nothing here knows about any operating system: the platform integrations
//! (`oc-dshow` today, a Media Foundation transform later, any other sink) ask
//! this registry what exists, and the installers ask the same question through
//! the `occodecs` tool.
//!
//! Adding a codec is therefore a local change:
//!
//! 1. write (or pull in) the pure decoder crate, with no platform dependencies;
//! 2. add an adapter module implementing [`oc_media::Codec`] for it;
//! 3. give it a cargo feature and append it to [`ALL`].
//!
//! The DirectShow filter, its registry classes, the filter mapper entries and
//! the installer pick the new codec up without being edited.
//!
//! Every codec has a feature of its name, and all are on by default. [`ALL`]
//! refers to each codec it lists, so whatever uses the registry links every
//! enabled codec. A program for one codec should name it instead, as in
//! `oc_codecs::hevc::HEVC.create()`, or turn the other features off.

#[cfg(feature = "av1")]
pub mod av1;
#[cfg(feature = "avc")]
pub mod avc;
#[cfg(feature = "hevc")]
pub mod hevc;
#[cfg(feature = "mjpeg")]
pub mod mjpeg;
#[cfg(feature = "vp8")]
pub mod vp8;
#[cfg(feature = "vp9")]
pub mod vp9;
#[cfg(feature = "vvc")]
pub mod vvc;

#[cfg(feature = "av1")]
pub use av1::AV1;
#[cfg(feature = "avc")]
pub use avc::AVC;
#[cfg(feature = "hevc")]
pub use hevc::HEVC;
#[cfg(feature = "mjpeg")]
pub use mjpeg::MJPEG;
#[cfg(feature = "vp8")]
pub use vp8::VP8;
#[cfg(feature = "vp9")]
pub use vp9::VP9;
#[cfg(feature = "vvc")]
pub use vvc::VVC;

use oc_media::Codec;

/// Every codec the build ships, in registration order.
pub static ALL: &[&'static dyn Codec] = &[
    #[cfg(feature = "hevc")]
    &hevc::HEVC,
    #[cfg(feature = "av1")]
    &av1::AV1,
    #[cfg(feature = "vp9")]
    &vp9::VP9,
    #[cfg(feature = "avc")]
    &avc::AVC,
    #[cfg(feature = "vp8")]
    &vp8::VP8,
    #[cfg(feature = "vvc")]
    &vvc::VVC,
    #[cfg(feature = "mjpeg")]
    &mjpeg::MJPEG,
];

/// Every codec the build ships, in registration order.
pub fn all() -> &'static [&'static dyn Codec] {
    ALL
}

/// The codec with this stable id, such as `"hevc"`.
pub fn find(id: &str) -> Option<&'static dyn Codec> {
    ALL.iter().copied().find(|codec| codec.info().id == id)
}

/// The codecs named in a comma separated list of ids, such as `"hevc,av1"`, in
/// registration order. `"all"` stands for every codec.
pub fn select(list: &str) -> Result<Vec<&'static dyn Codec>, String> {
    let ids: Vec<&str> = list.split(',').map(str::trim).filter(|id| !id.is_empty()).collect();
    if ids.is_empty() {
        return Err("no codec named".to_string());
    }
    if let Some(id) = ids.iter().find(|&&id| id != "all" && find(id).is_none()) {
        return Err(format!("unknown codec {id}"));
    }
    let chosen = |id| ids.contains(&"all") || ids.contains(&id);
    Ok(ALL.iter().copied().filter(|codec| chosen(codec.info().id)).collect())
}

/// The codec that owns a compressed media subtype FOURCC.
pub fn find_by_fourcc(fourcc: u32) -> Option<&'static dyn Codec> {
    ALL.iter()
        .copied()
        .find(|codec| codec.info().fourccs.contains(&fourcc))
}

/// The shipped video codec for an MPEG-TS elementary stream, selected from
/// the PMT `stream_type` and, for private-data streams (0x06), the
/// registration descriptor format identifier.  Audio and unsupported stream
/// types return `None`; codecs disabled by cargo features are absent from
/// [`ALL`] and therefore return `None` too.
pub fn for_mpegts(stream_type: u8, registration: Option<[u8; 4]>) -> Option<&'static dyn Codec> {
    let id = match stream_type {
        0x1B => "avc",
        0x24 => "hevc",
        0x06 => match registration.as_ref() {
            Some(r) if r == b"HEVC" => "hevc",
            Some(r) if r == b"AVC1" || r == b"AVC3" => "avc",
            Some(r) if r == b"VP09" => "vp9",
            Some(r) if r == b"AV01" => "av1",
            _ => return None,
        },
        _ => return None,
    };
    find(id)
}

/// The shipped codec for a demuxed MPEG-TS video track.  Unlike
/// [`for_mpegts`], this also resolves private-data tracks whose codec was
/// classified from the elementary stream bytes.
pub fn for_mpegts_track(track: &oc_ts::Track) -> Option<&'static dyn Codec> {
    if track.kind != oc_ts::TrackKind::Video {
        return None;
    }
    find(track.codec.registry_id()?)
}

/// The shipped video codec for an AVI stream's codec tag.  Audio and
/// unknown codecs return `None`; codecs disabled by cargo features are absent
/// from [`ALL`] and therefore return `None` too.
pub fn for_avi_codec(codec: oc_avi::Codec) -> Option<&'static dyn Codec> {
    find(codec.registry_id()?)
}

/// The shipped codec for a demuxed AVI video track.
pub fn for_avi_track(track: &oc_avi::Track) -> Option<&'static dyn Codec> {
    if track.kind != oc_avi::TrackKind::Video {
        return None;
    }
    for_avi_codec(track.codec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_media::fourcc;

    #[test]
    fn registry_entries_are_well_formed_and_unique() {
        let mut ids: Vec<&str> = Vec::new();
        let mut uids: Vec<[u8; 16]> = Vec::new();
        let mut fourccs: Vec<u32> = Vec::new();
        for codec in all() {
            let info = codec.info();
            assert!(!info.id.is_empty(), "codec with an empty id");
            assert!(!info.name.is_empty(), "{}: empty name", info.id);
            assert!(info.id.is_ascii() && !info.id.contains('.'), "{}: id", info.id);
            assert!(!ids.contains(&info.id), "duplicate id {}", info.id);
            assert!(!uids.contains(&info.uid), "{}: duplicate uid", info.id);
            assert!(!info.fourccs.is_empty(), "{}: no fourccs", info.id);
            assert!(!info.extensions.is_empty(), "{}: no extensions", info.id);
            for &value in info.fourccs {
                let bytes = value.to_le_bytes();
                assert!(
                    !fourccs.contains(&value),
                    "fourcc {} is claimed twice",
                    String::from_utf8_lossy(&bytes)
                );
                fourccs.push(value);
            }
            for ext in info.extensions {
                assert!(ext.starts_with('.') && ext.len() > 1, "{}: extension {ext}", info.id);
                assert_eq!(*ext, ext.to_ascii_lowercase(), "{}: extension {ext}", info.id);
            }
            ids.push(info.id);
            uids.push(info.uid);
        }
    }

    #[test]
    fn a_list_of_ids_selects_codecs() {
        let ids = |list: &str| -> Result<Vec<&str>, String> {
            Ok(select(list)?.iter().map(|codec| codec.info().id).collect())
        };
        let every: Vec<&str> = all().iter().map(|codec| codec.info().id).collect();
        for id in &every {
            assert_eq!(ids(id).unwrap(), [*id]);
        }
        if !every.is_empty() {
            assert_eq!(ids("all").unwrap(), every);
            // The order and repetition of the ids do not matter.
            let mut backwards = every.clone();
            backwards.reverse();
            backwards.push(every[0]);
            assert_eq!(ids(&backwards.join(" , ")).unwrap(), every);
            assert!(ids(&format!("{},mpeg7", every[0])).is_err());
        }
        assert!(ids("").is_err());
        assert!(ids(" ,").is_err());
    }

    #[test]
    fn lookups_find_exactly_the_enabled_codecs() {
        // MP4 sample entries are lowercase; the modern Media Player looks
        // the registered input subtype up by these exact values.
        let expected: [(&str, bool, bool, &[&[u8; 4]]); 7] = [
            ("hevc", cfg!(feature = "hevc"), true, &[b"HEVC", b"hvc1", b"hev1", b"HVC1"]),
            ("av1", cfg!(feature = "av1"), true, &[b"AV01"]),
            ("vp9", cfg!(feature = "vp9"), true, &[b"VP90", b"vp09"]),
            ("vp8", cfg!(feature = "vp8"), true, &[]),
            ("avc", cfg!(feature = "avc"), false, &[b"H264"]),
            ("vvc", cfg!(feature = "vvc"), false, &[b"vvc1"]),
            ("mjpeg", cfg!(feature = "mjpeg"), true, &[b"MJPG", b"jpeg", b"mjpa", b"mjpb", b"MJLS"]),
        ];
        for (id, enabled, preferred, fourccs) in expected {
            let found = find(id).map(|codec| codec.info());
            assert_eq!(found.map(|info| info.id), enabled.then_some(id));
            // Only complete decoders are marked preferred.
            assert_eq!(found.map(|info| info.preferred), enabled.then_some(preferred), "{id}");
            for code in fourccs {
                let owner = find_by_fourcc(fourcc(code)).map(|codec| codec.info().id);
                assert_eq!(owner, enabled.then_some(id), "{}", code.escape_ascii());
            }
        }
        assert_eq!(all().len(), expected.iter().filter(|entry| entry.1).count());
        assert!(find("not-a-codec").is_none());
    }

    #[test]
    fn mpegts_stream_types_map_to_registered_codecs() {
        let cases: [(u8, Option<[u8; 4]>, Option<&str>); 11] = [
            (0x24, None, Some("hevc")),
            (0x1B, None, Some("avc")),
            (0x06, Some(*b"HEVC"), Some("hevc")),
            (0x06, Some(*b"AVC1"), Some("avc")),
            (0x06, Some(*b"AVC3"), Some("avc")),
            (0x06, Some(*b"VP09"), Some("vp9")),
            (0x06, Some(*b"AV01"), Some("av1")),
            (0x06, None, None),
            (0x0F, None, None),
            (0x03, None, None),
            (0x1F, None, None),
        ];
        for (stream_type, registration, id) in cases {
            let got = for_mpegts(stream_type, registration);
            assert_eq!(
                got.map(|codec| codec.info().id),
                id.and_then(find).map(|codec| codec.info().id),
                "stream_type {stream_type:#04x}"
            );
        }

        let track = oc_ts::Track {
            pid: 0x100,
            program_number: 1,
            stream_type: 0x06,
            registration: None,
            kind: oc_ts::TrackKind::Video,
            codec: oc_ts::Codec::Vp9,
            descriptors: Vec::new(),
        };
        assert_eq!(
            for_mpegts_track(&track).map(|codec| codec.info().id),
            find("vp9").map(|codec| codec.info().id)
        );
        let audio = oc_ts::Track {
            kind: oc_ts::TrackKind::Audio,
            codec: oc_ts::Codec::AacAdts,
            ..track
        };
        assert!(for_mpegts_track(&audio).is_none());
    }

    #[test]
    fn avi_video_tags_map_to_registered_codecs() {
        let cases: [(&[u8; 4], Option<&str>); 10] = [
            (b"H264", Some("avc")),
            (b"hvc1", Some("hevc")),
            (b"HEVC", Some("hevc")),
            (b"VP80", Some("vp8")),
            (b"VP90", Some("vp9")),
            (b"AV01", Some("av1")),
            (b"MJPG", Some("mjpeg")),
            (b"DIB ", None),
            (b"XVID", None),
            (b"ZZZZ", None),
        ];
        for (tag, id) in cases {
            let codec = oc_avi::Codec::from_video_fourcc(*tag);
            assert_eq!(
                for_avi_codec(codec).map(|codec| codec.info().id),
                id.and_then(find).map(|codec| codec.info().id),
                "tag {}",
                String::from_utf8_lossy(tag)
            );
        }
        let make = |kind: oc_avi::TrackKind, codec: oc_avi::Codec| oc_avi::Track {
            number: 0,
            kind,
            codec,
            codec_tag: String::new(),
            codec_id: String::new(),
            name: String::new(),
            handler: [0; 4],
            enabled: true,
            flags: 0,
            width: 0,
            height: 0,
            top_down: false,
            sample_rate: 0.0,
            channels: 0,
            bit_depth: 0,
            block_align: 0,
            format_tag: 0,
            fourcc: [0; 4],
            scale: 0,
            rate: 0,
            start: 0,
            length: 0,
            sample_size: 0,
            extradata: &[],
            format: &[],
        };
        let video = make(oc_avi::TrackKind::Video, oc_avi::Codec::Hevc);
        assert_eq!(
            for_avi_track(&video).map(|codec| codec.info().id),
            find("hevc").map(|codec| codec.info().id)
        );
        let audio = make(oc_avi::TrackKind::Audio, oc_avi::Codec::Aac);
        assert!(for_avi_track(&audio).is_none());
    }
}
