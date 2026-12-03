//! Reader for the compact "mini" image box (ISO/IEC 23008-12 Annex O).
//!
//! A `mini` box replaces the whole `meta`/`mdat` structure with a single
//! bit-packed box: a few flags, the image geometry, the codec configuration
//! record and the coded image data.  This module expands it into the same
//! fields the regular HEIF reader uses, so the rest of the crate does not
//! need to know the difference.
//!
//! Only the non-HDR (no gain map) form is handled; `hdr_flag` is rejected by
//! name rather than decoded incorrectly.

/// The expanded contents of a `mini` box.
pub struct MiniImage {
    pub item_type: [u8; 4],
    pub width: usize,
    pub height: usize,
    pub full_range: bool,
    pub colour_primaries: u16,
    pub transfer: u16,
    pub matrix: u16,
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
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Ok(v)
    }

    fn flag(&mut self) -> Result<bool, String> {
        Ok(self.bit()? != 0)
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

/// Parse a `mini` box payload.  `payload_start` is the absolute file offset of
/// the payload, used to resolve the image data offset.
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
    let _orientation = b.bits(3)? + 1;

    let large_dimensions = b.flag()?;
    let dim_bits = if large_dimensions { 15 } else { 7 };
    let width = 1 + b.bits(dim_bits)?;
    let height = 1 + b.bits(dim_bits)?;

    if chroma_subsampling == 1 || chroma_subsampling == 2 {
        let _ = b.flag()?; // chroma_is_horizontally_centered
    }
    if chroma_subsampling == 1 {
        let _ = b.flag()?; // chroma_is_vertically_centered
    }

    // The bit depth is not needed (the HEVC SPS carries it), but the fields
    // must still be consumed to keep the bit position correct.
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

    if alpha_flag {
        let _ = b.flag()?; // alpha_is_premultiplied
    }

    let (colour_primaries, transfer, matrix) = if explicit_cicp {
        (b.bits(8)? as u16, b.bits(8)? as u16, b.bits(8)? as u16)
    } else if icc_flag {
        (2, 2, if chroma_subsampling == 0 { 2 } else { 6 })
    } else {
        (1, 13, if chroma_subsampling == 0 { 2 } else { 6 })
    };

    if explicit_codec_types {
        let _infe_type = b.bits(32)?;
        let _config_type = b.bits(32)?;
    }

    if hdr_flag {
        return Err("mini box with HDR/gain map is not supported".into());
    }

    let mut large_metadata = false;
    if icc_flag || exif_flag || xmp_flag {
        large_metadata = b.flag()?;
    }
    let large_codec_config = b.flag()?;
    let large_item_data = b.flag()?;

    let meta_bits = if large_metadata { 20 } else { 10 };
    let config_bits = if large_codec_config { 12 } else { 3 };
    let data_bits = if large_item_data { 28 } else { 15 };

    if icc_flag {
        let _ = b.bits(meta_bits)? + 1;
    }

    let main_config_size = b.bits(config_bits)? as usize;
    let main_data_size = b.bits(data_bits)? as usize + 1;

    let mut alpha_data_size = 0usize;
    if alpha_flag {
        alpha_data_size = b.bits(data_bits)? as usize;
    }
    let mut alpha_config_size = 0usize;
    if alpha_flag && alpha_data_size > 0 {
        alpha_config_size = b.bits(config_bits)? as usize;
    }

    if exif_flag || xmp_flag {
        let _ = b.flag()?; // exif/xmp compressed
    }
    if exif_flag {
        let _ = b.bits(meta_bits)? + 1;
    }
    if xmp_flag {
        let _ = b.bits(meta_bits)? + 1;
    }

    b.align();

    let codec_config = b.read_bytes(main_config_size)?.to_vec();
    if alpha_config_size > 0 {
        b.read_bytes(alpha_config_size)?;
    }
    if alpha_data_size > 0 {
        b.skip_bytes(alpha_data_size)?;
    }

    let data_offset = payload_start + b.byte_pos() as u64;

    // The codec brand in the ftyp minor version selects the item type.
    let item_type = match fourcc(minor_version) {
        [b'h', b'e', b'i', b'c'] | [b'h', b'e', b'v', b'1'] => *b"hvc1",
        [b'a', b'v', b'0', b'1'] => *b"av01",
        other => return Err(format!("unsupported mini codec brand '{}'", String::from_utf8_lossy(&other))),
    };

    Ok(MiniImage {
        item_type,
        width: width as usize,
        height: height as usize,
        full_range,
        colour_primaries,
        transfer,
        matrix,
        codec_config,
        data_offset,
        data_size: main_data_size,
    })
}