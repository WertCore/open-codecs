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
//! 3. append it to [`ALL`].
//!
//! The DirectShow filter, its registry classes, the filter mapper entries and
//! the installer pick the new codec up without being edited.

pub mod av1;
pub mod avc;
pub mod hevc;
pub mod vp8;
pub mod vp9;
pub mod vvc;

pub use av1::AV1;
pub use avc::AVC;
pub use hevc::HEVC;
pub use vp8::VP8;
pub use vp9::VP9;
pub use vvc::VVC;

use oc_media::Codec;

/// Every codec the build ships, in registration order.
pub static ALL: &[&'static dyn Codec] = &[&hevc::HEVC, &av1::AV1, &vp9::VP9, &avc::AVC, &vp8::VP8, &vvc::VVC];

/// Every codec the build ships, in registration order.
pub fn all() -> &'static [&'static dyn Codec] {
    ALL
}

/// The codec with this stable id, such as `"hevc"`.
pub fn find(id: &str) -> Option<&'static dyn Codec> {
    ALL.iter().copied().find(|codec| codec.info().id == id)
}

/// The codec that owns a compressed media subtype FOURCC.
pub fn find_by_fourcc(fourcc: u32) -> Option<&'static dyn Codec> {
    ALL.iter()
        .copied()
        .find(|codec| codec.info().fourccs.contains(&fourcc))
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
    fn lookups_go_through_the_registry() {
        assert_eq!(find("hevc").map(|codec| codec.info().id), Some("hevc"));
        assert_eq!(
            find_by_fourcc(fourcc(b"HEVC")).map(|codec| codec.info().id),
            Some("hevc")
        );
        // MP4 sample entries are lowercase; the modern Media Player looks
        // the registered input subtype up by these exact values.
        assert_eq!(
            find_by_fourcc(fourcc(b"hvc1")).map(|codec| codec.info().id),
            Some("hevc")
        );
        assert_eq!(
            find_by_fourcc(fourcc(b"hev1")).map(|codec| codec.info().id),
            Some("hevc")
        );
        assert_eq!(
            find_by_fourcc(fourcc(b"HVC1")).map(|codec| codec.info().id),
            Some("hevc")
        );
        assert!(find("not-a-codec").is_none());
        assert_eq!(find("av1").map(|codec| codec.info().id), Some("av1"));
        assert_eq!(
            find_by_fourcc(fourcc(b"AV01")).map(|codec| codec.info().id),
            Some("av1")
        );
        assert_eq!(find("vp9").map(|codec| codec.info().id), Some("vp9"));
        assert_eq!(
            find_by_fourcc(fourcc(b"VP90")).map(|codec| codec.info().id),
            Some("vp9")
        );
        assert_eq!(find("avc").map(|codec| codec.info().id), Some("avc"));
        assert_eq!(
            find_by_fourcc(fourcc(b"H264")).map(|codec| codec.info().id),
            Some("avc")
        );
        assert_eq!(
            find_by_fourcc(fourcc(b"vp09")).map(|codec| codec.info().id),
            Some("vp9")
        );
    }

    #[test]
    fn only_complete_decoders_are_marked_preferred() {
        assert!(find("hevc").unwrap().info().preferred);
        assert!(find("av1").unwrap().info().preferred);
        assert!(find("vp9").unwrap().info().preferred);
        assert!(find("vp8").unwrap().info().preferred);
        assert!(!find("avc").unwrap().info().preferred);
        assert!(!find("vvc").unwrap().info().preferred);
    }
}
