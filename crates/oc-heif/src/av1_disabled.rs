//! Stands in for `av1.rs` in a build without the `av1` feature: AV1 items
//! are rejected by name and `oc-av1` is not linked.

use crate::{err, Color, Image, Result};

const DISABLED: &str = "AV1 image, but this build has no AV1 decoder (the `av1` feature is off)";

pub(crate) fn decode_image(_: &[u8], _: Option<&[u8]>, _: &Color) -> Result<Image> {
    err(DISABLED)
}

pub(crate) fn decode_luma(_: &[u8], _: Option<&[u8]>) -> Result<(usize, usize, Vec<u8>)> {
    err(DISABLED)
}
