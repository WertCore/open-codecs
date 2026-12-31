//! AV1 image items, decoded with `oc-av1`.

use crate::{err, planes_to_image, Color, Error, Image, Result};

/// Decodes an AV1 item or sample to RGB.
pub(crate) fn decode_image(
    payload: &[u8],
    config: Option<&[u8]>,
    color: &Color,
    max_pixels: usize,
) -> Result<Image> {
    let (decoded, seq) = decode_picture(payload, config, max_pixels)?;
    to_image(decoded, &seq, color)
}

/// Decodes an AV1 item to its size and its luma scaled to 8 bits, which is
/// what an auxiliary alpha image holds.
pub(crate) fn decode_luma(
    payload: &[u8],
    config: Option<&[u8]>,
    max_pixels: usize,
) -> Result<(usize, usize, Vec<u8>)> {
    let (decoded, seq) = decode_picture(payload, config, max_pixels)?;
    let max = ((1u32 << seq.color.bit_depth.min(16)) - 1) as f32;
    let luma = decoded.planes[0]
        .iter()
        .map(|&s| (s as f32 / max * 255.0).round() as u8)
        .collect();
    Ok((decoded.width, decoded.height, luma))
}

/// Decodes the (single) picture of an AV1 image item: configuration
/// OBUs from the av1C property seed the sequence header, then the item
/// payload's OBUs (framed or leb128-length-prefixed) are decoded with
/// the oc-av1 still-picture flow.  Returns the first shown frame, or
/// the last decoded frame when none is marked shown.  A frame of more than
/// `max_pixels` is an error before it is decoded.
fn decode_picture(
    payload: &[u8],
    config: Option<&[u8]>,
    max_pixels: usize,
) -> Result<(oc_av1::Decoded, oc_av1::SequenceHeader)> {
    let mut seq: Option<oc_av1::SequenceHeader> = None;
    let mut state = oc_av1::DecoderState::new();
    let mut shown: Option<(oc_av1::Decoded, oc_av1::SequenceHeader)> = None;
    let mut hidden: Option<(oc_av1::Decoded, oc_av1::SequenceHeader)> = None;

    fn process(
        obu: &oc_av1::Obu<'_>,
        seq: &mut Option<oc_av1::SequenceHeader>,
        state: &mut oc_av1::DecoderState,
        shown: &mut Option<(oc_av1::Decoded, oc_av1::SequenceHeader)>,
        hidden: &mut Option<(oc_av1::Decoded, oc_av1::SequenceHeader)>,
        max_pixels: usize,
    ) -> Result<()> {
        match obu.obu_type {
            oc_av1::ObuType::SequenceHeader => {
                *seq = Some(
                    oc_av1::sequence::parse_sequence_header(obu.payload)
                        .map_err(|e| Error(format!("AV1 sequence header: {e}")))?,
                );
                Ok(())
            }
            oc_av1::ObuType::Frame | oc_av1::ObuType::FrameHeader => {
                let seq_ref = seq
                    .as_ref()
                    .ok_or_else(|| Error("AV1 frame before the sequence header".into()))?;
                if let Some(slot) = oc_av1::frame::peek_show_existing(seq_ref, obu.payload) {
                    let img = state
                        .display_frame(slot)
                        .ok_or_else(|| Error("show_existing_frame with no stored frame".into()))?;
                    *shown = Some((img, seq_ref.clone()));
                    return Ok(());
                }
                let ctx = state.ref_context();
                let hdr = oc_av1::frame::parse_uncompressed_header_with_refs(
                    seq_ref,
                    obu.payload,
                    obu.temporal_id,
                    obu.spatial_id,
                    &ctx,
                )
                .map_err(|e| Error(format!("AV1 frame header: {e}")))?;
                if hdr.upscaled_width as u64 * hdr.frame_height as u64 > max_pixels as u64 {
                    return Err(Error("AV1 picture is larger than its place".into()));
                }
                let show = hdr.show_frame;
                let img = oc_av1::decode_frame_with_state(seq_ref, &hdr, obu.payload, state)
                    .map_err(|e| Error(format!("AV1 frame: {e}")))?;
                if show {
                    *shown = Some((img, seq_ref.clone()));
                } else {
                    *hidden = Some((img, seq_ref.clone()));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    if let Some(cfg) = config {
        for start in [4usize, 0] {
            if cfg.len() > start {
                if let Ok(obus) = oc_av1::obu::parse_obus(&cfg[start..]) {
                    for obu in &obus {
                        process(obu, &mut seq, &mut state, &mut shown, &mut hidden, max_pixels)?;
                    }
                    break;
                }
            }
        }
    }
    let units = walk_framed_obus(payload)
        .or_else(|| walk_leb128_obus(payload))
        .ok_or_else(|| Error("unrecognised AV1 item framing".into()))?;
    for unit in units {
        let obus = oc_av1::obu::parse_obus(unit)
            .map_err(|e| Error(format!("AV1 item OBU: {e}")))?;
        for obu in &obus {
            process(obu, &mut seq, &mut state, &mut shown, &mut hidden, max_pixels)?;
        }
        if shown.is_some() {
            break;
        }
    }
    shown.or(hidden).ok_or_else(|| Error("AV1 item produced no picture".into()))
}

fn walk_framed_obus(sample: &[u8]) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < sample.len() {
        let start = index;
        let header = sample[index];
        index += 1;
        if header & 0x81 != 0 || (header >> 3) & 0x0f == 0 {
            return None;
        }
        if header & 0x04 != 0 {
            index += 1;
            if index > sample.len() {
                return None;
            }
        }
        if header & 0x02 != 0 {
            let (size, used) = read_leb128(&sample[index..])?;
            index += used;
            index += size;
        } else {
            index = sample.len();
        }
        if index > sample.len() {
            return None;
        }
        out.push(&sample[start..index]);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn walk_leb128_obus(sample: &[u8]) -> Option<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < sample.len() {
        let (size, used) = read_leb128(&sample[index..])?;
        index += used;
        if size == 0 || index + size > sample.len() {
            return None;
        }
        let header = sample[index];
        if header & 0x81 != 0 || (header >> 3) & 0x0f == 0 {
            return None;
        }
        out.push(&sample[index..index + size]);
        index += size;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn read_leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0usize;
    let mut shift = 0u32;
    for (i, byte) in data.iter().enumerate() {
        if i == 8 {
            return None;
        }
        value |= ((byte & 0x7f) as usize) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

/// Converts a decoded AV1 frame to RGB.  Planes are tight at the
/// display size (oc-av1's Decoded contract); the HEIF colr property
/// wins over the bitstream colour description.
fn to_image(
    decoded: oc_av1::Decoded,
    seq: &oc_av1::SequenceHeader,
    heif_color: &Color,
) -> Result<Image> {
    let (w, h) = (decoded.width, decoded.height);
    if w == 0 || h == 0 {
        return err("decoded AV1 picture is empty");
    }
    let color = if heif_color.matrix != 0 {
        heif_color.clone()
    } else if seq.color.matrix_coefficients != 2 {
        Color {
            primaries: seq.color.color_primaries as u16,
            transfer: seq.color.transfer_characteristics as u16,
            matrix: seq.color.matrix_coefficients as u16,
            full_range: seq.color.color_range,
            has_colr: true,
        }
    } else {
        heif_color.clone()
    };
    let bit_depth = seq.color.bit_depth as u32;
    let to_plane = |data: Vec<u16>, pw: usize, ph: usize| -> oc_hevc::picture::Plane {
        oc_hevc::picture::Plane {
            width: pw,
            height: ph,
            data,
        }
    };
    let (subx, suby) = if seq.color.mono_chrome {
        (1usize, 1usize)
    } else if seq.color.subsampling_x && seq.color.subsampling_y {
        (2, 2)
    } else if seq.color.subsampling_x {
        (2, 1)
    } else {
        (1, 1)
    };
    let pw_c = (w + subx - 1) / subx;
    let ph_c = (h + suby - 1) / suby;
    let y_plane = to_plane(decoded.planes[0].clone(), w, h);
    let u_plane = to_plane(decoded.planes[1].clone(), pw_c, ph_c);
    let v_plane = to_plane(decoded.planes[2].clone(), pw_c, ph_c);
    planes_to_image(
        &y_plane,
        &u_plane,
        &v_plane,
        w,
        h,
        subx,
        suby,
        bit_depth,
        &color,
        seq.color.mono_chrome,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A colr property is not bound to the bitstream it describes, and may
    /// say identity for a picture without a B and R sample for every pixel.
    #[test]
    fn identity_matrix_on_subsampled_planes_falls_back() {
        let (_, seq) = decode_picture(TINY_420, None, usize::MAX).unwrap();
        assert!(seq.color.subsampling_x && seq.color.subsampling_y);
        let color = |matrix| Color { primaries: 1, transfer: 1, matrix, full_range: true, has_colr: true };
        let rgb = |matrix| decode_image(TINY_420, None, &color(matrix), usize::MAX).unwrap().rgb;
        // 2 is "unspecified", which selects the default matrix.
        assert_eq!(rgb(0), rgb(2));
    }

    /// One 64x64 picture, 4:2:0, from SVT-AV1.
    const TINY_420: &[u8] = include_bytes!("../tests/data/tiny_420.obu");
}
