//! Shared helpers for the oc-cli command line tools.

pub mod ac3;
pub mod avi;
pub mod dts;
pub mod flac_fields;
pub mod ogg_fields;
pub mod opus_fields;
pub mod output;
pub mod picture_hash;
pub mod sound;

/// What `ocprobe` prints: a label and a value in each line.
pub type Fields = Vec<(&'static str, String)>;
