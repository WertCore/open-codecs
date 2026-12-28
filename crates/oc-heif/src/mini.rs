//! Reader for the compact "mini" image box (ISO/IEC 23008-12 Annex O).
//!
//! A `mini` box replaces the whole `meta`/`mdat` structure with a single
//! bit-packed box: flags, geometry, optional HDR / gain-map signalling,
//! metadata chunk sizes, codec configuration records and coded image data.
//! This module expands it into the normal item/property structures so the
//! rest of the crate does not need to know the difference.

/// A secondary coded image carried inside a `mini` box (alpha or gain map).
#[allow(dead_code)] // Full Annex O description; not all fields are exposed by the public API.
#[derive(Clone, Debug)]
pub struct MiniAuxImage {
    pub width: usize,
    pub height: usize,
    pub full_range: bool,
    pub colour_primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    pub codec_config: Vec<u8>,
    pub data_offset: u64,
    pub data_size: usize,
}

/// HDR static metadata and gain-map description carried by a `mini` box.
#[derive(Clone, Debug)]
pub struct MiniGainMap {
    pub aux: MiniAuxImage,
    /// Raw `colr`/metadata bytes associated with the tone-mapped image.
    pub tmap_icc: Option<Vec<u8>>,
    pub tmap_primaries: u16,
    pub tmap_transfer: u16,
    pub tmap_matrix: u16,
    pub tmap_full_range: bool,
    /// Raw ISO/IEC 23008-12 gain-map metadata (`ColrBox` payload), if present.
    pub metadata: Vec<u8>,
    /// HDR static metadata properties associated with the tone-mapped image.
    pub tmap_hdr_props: Vec<([u8; 4], Vec<u8>)>,
}

/// The expanded contents of a `mini` box.
#[derive(Clone, Debug)]
pub struct MiniImage {
    pub item_type: [u8; 4],
    pub width: usize,
    pub height: usize,
    pub full_range: bool,
    pub colour_primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
    /// EXIF orientation (1..8), converted into `irot`/`imir` by the caller.
    pub orientation: u8,
    /// Embedded main-image ICC profile, if `icc_flag` was set.
    pub icc: Option<Vec<u8>>,
    /// Alpha auxiliary image, if present.
    pub alpha: Option<MiniAuxImage>,
    /// HDR gain-map auxiliary image, if `hdr_flag && gainmap_flag`.
    pub gain_map: Option<MiniGainMap>,
    /// HDR static metadata property boxes (fourcc, payload) associated with
    /// the main item: `clli`, `mdcv`, `cclv`, `amve`, `reve`, `ndwt`.
    pub hdr_props: Vec<([u8; 4], Vec<u8>)>,
    /// The codec configuration record (an `hvcC` payload for HEVC).
    pub codec_config: Vec<u8>,
    /// Absolute file offset of the coded image data.
    pub data_offset: u64,
    pub data_size: usize,
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits { data, pos: 0 }
    }

    fn bit(&mut self) -> Result<u32, String> {
        if self.pos >= self.data.len() * 8 {
            return Err("mini box is truncated".into());
        }
        let b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Ok(b as u32)
    }

    fn bits(&mut self, n: u32) -> Result<u32, String> {
        if n > 32 {
            return Err("mini box field is too wide".into());
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Ok(v)
    }

    fn flag(&mut self) -> Result<bool, String> {
        Ok(self.bit()? != 0)
    }

    fn skip(&mut self, n: u32) -> Result<(), String> {
        for _ in 0..n {
            let _ = self.bit()?;
        }
        Ok(())
    }

    fn align(&mut self) {
        let rem = self.pos & 7;
        if rem != 0 {
            self.pos += 8 - rem;
        }
    }

    fn byte_pos(&self) -> usize {
        self.pos / 8
    }

    fn remaining_bytes(&self) -> usize {
        self.data.len().saturating_sub(self.byte_pos())
    }

    fn skip_bytes(&mut self, n: usize) -> Result<(), String> {
        self.align();
        let start = self.byte_pos();
        let end = start.checked_add(n).ok_or("mini chunk size overflows")?;
        if end > self.data.len() {
            return Err("mini chunk extends past the box".into());
        }
        self.pos = end * 8;
        Ok(())
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        self.align();
        let start = self.byte_pos();
        let end = start.checked_add(n).ok_or("mini chunk size overflows")?;
        if end > self.data.len() {
            return Err("mini chunk extends past the box".into());
        }
        self.pos = end * 8;
        Ok(&self.data[start..end])
    }
}

fn fourcc(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// Parse one HDR metadata property into a HEIF property box payload.
fn parse_hdr_metadata(b: &mut Bits<'_>, kind: [u8; 4]) -> Result<Vec<u8>, String> {
    match &kind {
        b"clli" => {
            let max_content = b.bits(16)? as u16;
            let max_avg = b.bits(16)? as u16;
            let mut out = Vec::with_capacity(4);
            out.extend_from_slice(&max_content.to_be_bytes());
            out.extend_from_slice(&max_avg.to_be_bytes());
            Ok(out)
        }
        b"mdcv" => {
            let mut out = Vec::with_capacity(24);
            for _ in 0..3 {
                out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
                out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            }
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            Ok(out)
        }
        b"cclv" => {
            b.skip(2)?; // ccv_cancel_flag, ccv_persistence_flag
            let p = b.flag()?;
            let min = b.flag()?;
            let max = b.flag()?;
            let avg = b.flag()?;
            b.skip(2)?; // reserved
            let flags = (u8::from(p) << 5)
                | (u8::from(min) << 4)
                | (u8::from(max) << 3)
                | (u8::from(avg) << 2);
            let mut out = vec![flags];
            if p {
                for _ in 0..6 {
                    out.extend_from_slice(&b.bits(32)?.to_be_bytes());
                }
            }
            if min {
                out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            }
            if max {
                out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            }
            if avg {
                out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            }
            Ok(out)
        }
        b"amve" => {
            let mut out = Vec::with_capacity(8);
            out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            Ok(out)
        }
        b"reve" => {
            let mut out = Vec::with_capacity(16);
            out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            out.extend_from_slice(&b.bits(32)?.to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            out.extend_from_slice(&(b.bits(16)? as u16).to_be_bytes());
            Ok(out)
        }
        b"ndwt" => Ok(b.bits(32)?.to_be_bytes().to_vec()),
        _ => Err("unknown mini HDR metadata box".into()),
    }
}

/// Parse a `mini` box payload.  `payload_start` is the absolute file offset of
/// the payload, used to resolve the image data offsets.
pub fn parse(payload: &[u8], payload_start: u64, minor_version: u32) -> Result<MiniImage, String> {
    let mut b = Bits::new(payload);

    let _version = b.bits(2)?;
    let explicit_codec_types = b.flag()?;
    let float_flag = b.flag()?;
    let full_range = b.flag()?;
    let alpha_flag = b.flag()?;
    let explicit_cicp = b.flag()?;
    let hdr_flag = b.flag()?;
    let icc_flag = b.flag()?;
    let exif_flag = b.flag()?;
    let xmp_flag = b.flag()?;
    let chroma_subsampling = b.bits(2)? as u8;
    let orientation = (b.bits(3)? + 1) as u8;

    let large_dimensions = b.flag()?;
    let dim_bits = if large_dimensions { 15 } else { 7 };
    let width = 1 + b.bits(dim_bits)? as usize;
    let height = 1 + b.bits(dim_bits)? as usize;

    if chroma_subsampling == 1 || chroma_subsampling == 2 {
        let _ = b.flag()?; // chroma_is_horizontally_centered
    }
    if chroma_subsampling == 1 {
        let _ = b.flag()?; // chroma_is_vertically_centered
    }

    // Consume the bit depth fields to keep the bit position aligned.
    let _bit_depth = if float_flag {
        let log2 = b.bits(2)? + 4;
        if log2 > 6 {
            return Err("reserved float bit depth in mini box".into());
        }
        1u32 << log2
    } else if b.flag()? {
        9 + b.bits(3)?
    } else {
        8
    };

    let alpha_premultiplied = if alpha_flag { b.flag()? } else { false };
    let _ = alpha_premultiplied;

    let (colour_primaries, transfer, matrix) = if explicit_cicp {
        (b.bits(8)? as u16, b.bits(8)? as u16, b.bits(8)? as u16)
    } else if icc_flag {
        (2, 2, if chroma_subsampling == 0 { 2 } else { 6 })
    } else {
        (1, 13, if chroma_subsampling == 0 { 2 } else { 6 })
    };

    let explicit_type = if explicit_codec_types {
        let infe_type = fourcc(b.bits(32)?);
        let config_type = fourcc(b.bits(32)?);
        let expected_config: [u8; 4] = match &infe_type {
            b"hvc1" | b"hev1" => *b"hvcC",
            b"av01" => *b"av1C",
            _ => {
                return Err(format!(
                    "unsupported mini explicit_codec_types infe_type '{}'",
                    String::from_utf8_lossy(&infe_type)
                ))
            }
        };
        if config_type != expected_config {
            return Err(format!(
                "mini explicit_codec_types infe_type '{}' requires config_type '{}', found '{}'",
                String::from_utf8_lossy(&infe_type),
                String::from_utf8_lossy(&expected_config),
                String::from_utf8_lossy(&config_type)
            ));
        }
        Some(infe_type)
    } else {
        None
    };

    // ISO/IEC 23008-12 Annex O: HDR signalling, optional gain map and
    // HDR static metadata properties.
    let mut gainmap_flag = false;
    let mut gm_width = width;
    let mut gm_height = height;
    let mut gm_full_range = true;
    let gm_primaries = 1u16;
    let gm_transfer = 13u16;
    let mut gm_matrix = 6u16;
    let mut tmap_icc_flag = false;
    let mut tmap_full_range = true;
    let mut tmap_primaries = 1u16;
    let mut tmap_transfer = 13u16;
    let mut tmap_matrix = 6u16;
    let mut hdr_props: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut tmap_hdr_props: Vec<([u8; 4], Vec<u8>)> = Vec::new();

    if hdr_flag {
        gainmap_flag = b.flag()?;
        if gainmap_flag {
            let same_dimensions = b.flag()?;
            if !same_dimensions {
                gm_width = 1 + b.bits(dim_bits)? as usize;
                gm_height = 1 + b.bits(dim_bits)? as usize;
            }
            gm_matrix = b.bits(8)? as u16;
            gm_full_range = b.flag()?;
            let gm_chroma = b.bits(2)? as u8;
            if gm_chroma == 1 || gm_chroma == 2 {
                let _ = b.flag()?;
            }
            if gm_chroma == 1 {
                let _ = b.flag()?;
            }
            let gm_float = b.flag()?;
            if gm_float {
                let log2 = b.bits(2)? + 4;
                if log2 > 6 {
                    return Err("reserved float gain-map bit depth in mini box".into());
                }
            } else if b.flag()? {
                let _ = b.bits(3)?; // 9 + bits, gain map bit depth
            }
            tmap_icc_flag = b.flag()?;
            let tmap_explicit_cicp = b.flag()?;
            if tmap_explicit_cicp {
                tmap_primaries = b.bits(8)? as u16;
                tmap_transfer = b.bits(8)? as u16;
                tmap_matrix = b.bits(8)? as u16;
                tmap_full_range = b.flag()?;
            }
        }
        let kinds: [[u8; 4]; 6] = [*b"clli", *b"mdcv", *b"cclv", *b"amve", *b"reve", *b"ndwt"];
        let present: Vec<bool> = (0..kinds.len()).map(|_| b.flag()).collect::<Result<_, _>>()?;
        for (kind, flag) in kinds.iter().zip(present) {
            if flag {
                hdr_props.push((*kind, parse_hdr_metadata(&mut b, *kind)?));
            }
        }
        if gainmap_flag {
            let present: Vec<bool> = (0..kinds.len()).map(|_| b.flag()).collect::<Result<_, _>>()?;
            for (kind, flag) in kinds.iter().zip(present) {
                if flag {
                    tmap_hdr_props.push((*kind, parse_hdr_metadata(&mut b, *kind)?));
                }
            }
        }
    }

    // Chunk size fields.
    let large_metadata = if icc_flag || exif_flag || xmp_flag || (gainmap_flag) {
        b.flag()?
    } else {
        false
    };
    let large_codec_config = b.flag()?;
    let large_item_data = b.flag()?;
    let meta_bits = if large_metadata { 20 } else { 10 };
    let config_bits = if large_codec_config { 12 } else { 3 };
    let data_bits = if large_item_data { 28 } else { 15 };

    let icc_size = if icc_flag { b.bits(meta_bits)? as usize + 1 } else { 0 };
    let tmap_icc_size = if gainmap_flag && tmap_icc_flag {
        b.bits(meta_bits)? as usize + 1
    } else {
        0
    };
    let gainmap_metadata_size = if gainmap_flag { b.bits(meta_bits)? as usize } else { 0 };
    let gainmap_data_size = if gainmap_flag { b.bits(data_bits)? as usize } else { 0 };
    let gainmap_config_size = if gainmap_flag && gainmap_data_size > 0 {
        b.bits(config_bits)? as usize
    } else {
        0
    };
    let main_config_size = b.bits(config_bits)? as usize;
    let main_data_size = b.bits(data_bits)? as usize + 1;

    let alpha_data_size = if alpha_flag { b.bits(data_bits)? as usize } else { 0 };
    let alpha_config_size = if alpha_flag && alpha_data_size > 0 {
        b.bits(config_bits)? as usize
    } else {
        0
    };

    let exif_xmp_compressed = if exif_flag || xmp_flag { Some(b.flag()?) } else { None };
    let _ = exif_xmp_compressed;
    let exif_size = if exif_flag { b.bits(meta_bits)? as usize + 1 } else { 0 };
    let xmp_size = if xmp_flag { b.bits(meta_bits)? as usize + 1 } else { 0 };

    b.align();

    let chunks = main_config_size
        .saturating_add(alpha_config_size)
        .saturating_add(gainmap_config_size)
        .saturating_add(icc_size)
        .saturating_add(tmap_icc_size)
        .saturating_add(gainmap_metadata_size)
        .saturating_add(alpha_data_size)
        .saturating_add(gainmap_data_size)
        .saturating_add(main_data_size)
        .saturating_add(exif_size)
        .saturating_add(xmp_size);
    if chunks > b.remaining_bytes() {
        return Err(format!(
            "mini declared chunk sizes exceed available payload (chunks={chunks}, remaining={}, \
             hdr={hdr_flag}, gm={gainmap_flag}, icc={icc_size}, tmap_icc={tmap_icc_size}, \
             gm_meta={gainmap_metadata_size}, gm_data={gainmap_data_size}, gm_cfg={gainmap_config_size}, \
             main_cfg={main_config_size}, main_data={main_data_size}, alpha_data={alpha_data_size}, \
             alpha_cfg={alpha_config_size}, exif={exif_size}, xmp={xmp_size})",
            b.remaining_bytes()
        )
        .into());
    }

    // Chunk order per ISO/IEC 23008-12 Annex O.
    let main_codec_config = b.read_bytes(main_config_size)?.to_vec();
    let alpha_codec_config = if alpha_flag && alpha_data_size > 0 {
        if alpha_config_size > 0 {
            b.read_bytes(alpha_config_size)?.to_vec()
        } else {
            main_codec_config.clone()
        }
    } else {
        Vec::new()
    };
    let gainmap_codec_config = if gainmap_flag && gainmap_data_size > 0 {
        if gainmap_config_size > 0 {
            b.read_bytes(gainmap_config_size)?.to_vec()
        } else {
            main_codec_config.clone()
        }
    } else {
        Vec::new()
    };
    let icc = if icc_flag { Some(b.read_bytes(icc_size)?.to_vec()) } else { None };
    let tmap_icc = if gainmap_flag && tmap_icc_flag {
        Some(b.read_bytes(tmap_icc_size)?.to_vec())
    } else {
        None
    };
    let gainmap_metadata = if gainmap_flag {
        b.read_bytes(gainmap_metadata_size)?.to_vec()
    } else {
        Vec::new()
    };

    let alpha = if alpha_flag && alpha_data_size > 0 {
        let data_offset = payload_start + b.byte_pos() as u64;
        b.skip_bytes(alpha_data_size)?;
        Some(MiniAuxImage {
            width,
            height,
            full_range,
            colour_primaries,
            transfer,
            matrix,
            codec_config: alpha_codec_config,
            data_offset,
            data_size: alpha_data_size,
        })
    } else {
        None
    };

    let gain_map = if gainmap_flag && gainmap_data_size > 0 {
        let data_offset = payload_start + b.byte_pos() as u64;
        b.skip_bytes(gainmap_data_size)?;
        Some(MiniGainMap {
            aux: MiniAuxImage {
                width: gm_width,
                height: gm_height,
                full_range: gm_full_range,
                colour_primaries: gm_primaries,
                transfer: gm_transfer,
                matrix: gm_matrix,
                codec_config: gainmap_codec_config,
                data_offset,
                data_size: gainmap_data_size,
            },
            tmap_icc,
            tmap_primaries,
            tmap_transfer,
            tmap_matrix,
            tmap_full_range,
            metadata: gainmap_metadata,
            tmap_hdr_props,
        })
    } else {
        None
    };

    let data_offset = payload_start + b.byte_pos() as u64;
    b.skip_bytes(main_data_size)?;
    if exif_flag {
        b.skip_bytes(exif_size)?;
    }
    if xmp_flag {
        b.skip_bytes(xmp_size)?;
    }

    // `explicit_codec_types` overrides the ftyp minor version, but must not
    // disagree with a codec brand that is already known.
    let minor_type = match fourcc(minor_version) {
        [b'h', b'e', b'i', b'c'] | [b'h', b'e', b'v', b'1'] => Some(*b"hvc1"),
        [b'a', b'v', b'0', b'1'] => Some(*b"av01"),
        _ => None,
    };
    let item_type = match (explicit_type, minor_type) {
        (Some(e), Some(m)) if e != m && !(e == *b"hev1" && m == *b"hvc1") => {
            return Err(format!(
                "conflicting mini codec types: explicit '{}' vs brand '{}'",
                String::from_utf8_lossy(&e),
                String::from_utf8_lossy(&m)
            ))
        }
        (Some(e), _) => e,
        (None, Some(m)) => m,
        (None, None) => {
            return Err(format!(
                "unsupported mini codec brand '{}'",
                String::from_utf8_lossy(&fourcc(minor_version))
            ))
        }
    };

    Ok(MiniImage {
        item_type,
        width,
        height,
        full_range,
        colour_primaries,
        transfer,
        matrix,
        orientation,
        icc,
        alpha,
        gain_map,
        hdr_props,
        codec_config: main_codec_config,
        data_offset,
        data_size: main_data_size,
    })
}
