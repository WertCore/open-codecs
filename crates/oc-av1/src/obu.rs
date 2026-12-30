//! OBU framing: the low-overhead bitstream format of AV1 section 5.3.

use crate::bitreader::leb128;
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObuType {
    SequenceHeader,
    TemporalDelimiter,
    FrameHeader,
    TileGroup,
    Metadata,
    Frame,
    RedundantFrameHeader,
    TileList,
    Padding,
    Reserved(u8),
}

impl ObuType {
    pub fn from_code(code: u8) -> ObuType {
        match code {
            1 => ObuType::SequenceHeader,
            2 => ObuType::TemporalDelimiter,
            3 => ObuType::FrameHeader,
            4 => ObuType::TileGroup,
            5 => ObuType::Metadata,
            6 => ObuType::Frame,
            7 => ObuType::RedundantFrameHeader,
            8 => ObuType::TileList,
            15 => ObuType::Padding,
            other => ObuType::Reserved(other),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ObuType::SequenceHeader => "sequence header",
            ObuType::TemporalDelimiter => "temporal delimiter",
            ObuType::FrameHeader => "frame header",
            ObuType::TileGroup => "tile group",
            ObuType::Metadata => "metadata",
            ObuType::Frame => "frame",
            ObuType::RedundantFrameHeader => "redundant frame header",
            ObuType::TileList => "tile list",
            ObuType::Padding => "padding",
            ObuType::Reserved(_) => "reserved",
        }
    }
}

/// One parsed OBU, borrowing its payload from the input buffer.
#[derive(Clone, Debug)]
pub struct Obu<'a> {
    pub obu_type: ObuType,
    pub temporal_id: u8,
    pub spatial_id: u8,
    /// Whether the header had the extension that carries the two ids.
    pub has_extension: bool,
    pub payload: &'a [u8],
    /// Offset of the payload in the original buffer.
    pub offset: usize,
}

/// Parse every OBU in a low-overhead bitstream buffer.
pub fn parse_obus(data: &[u8]) -> Result<Vec<Obu<'_>>> {
    let mut obus = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let header = data[pos];
        pos += 1;
        if header & 0x80 != 0 {
            return Err(Error::Invalid("OBU forbidden bit is set"));
        }
        let obu_type = ObuType::from_code((header >> 3) & 0x0f);
        let extension_flag = (header >> 2) & 1 != 0;
        let has_size_field = (header >> 1) & 1 != 0;
        if header & 1 != 0 {
            return Err(Error::Invalid("OBU reserved bit is set"));
        }
        if matches!(obu_type, ObuType::Reserved(_)) {
            return Err(Error::Decode(format!(
                "reserved OBU type {}",
                (header >> 3) & 0x0f
            )));
        }

        let mut temporal_id = 0u8;
        let mut spatial_id = 0u8;
        if extension_flag {
            let ext = *data.get(pos).ok_or(Error::UnexpectedEof)?;
            pos += 1;
            temporal_id = (ext >> 5) & 0x07;
            spatial_id = (ext >> 3) & 0x03;
        }

        let (size, offset) = if has_size_field {
            let (size, used) = leb128(data, pos)?;
            let offset = pos + used;
            (size as usize, offset)
        } else {
            // Only the final OBU of a buffer may omit its size.
            (data.len() - pos, pos)
        };

        let end = offset
            .checked_add(size)
            .ok_or(Error::Invalid("OBU size overflows"))?;
        if end > data.len() {
            return Err(Error::Invalid("OBU extends past the buffer"));
        }
        obus.push(Obu {
            obu_type,
            temporal_id,
            spatial_id,
            has_extension: extension_flag,
            payload: &data[offset..end],
            offset,
        });
        pos = end;
        if !has_size_field {
            break;
        }
    }
    Ok(obus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_temporal_delimiter_and_sequence_header() {
        // TD (type 2, size 0) then sequence header (type 1, size 1, payload 0).
        let data = [0x12, 0x00, 0x0a, 0x01, 0x00];
        let obus = parse_obus(&data).unwrap();
        assert_eq!(obus.len(), 2);
        assert_eq!(obus[0].obu_type, ObuType::TemporalDelimiter);
        assert!(obus[0].payload.is_empty());
        assert_eq!(obus[1].obu_type, ObuType::SequenceHeader);
        assert_eq!(obus[1].payload, &[0x00]);
    }

    #[test]
    fn rejects_forbidden_bit() {
        assert!(matches!(parse_obus(&[0x92, 0x00]), Err(Error::Invalid(_))));
    }

    #[test]
    fn rejects_truncated_payload() {
        // Sequence header claiming 10 bytes with only one present.
        assert!(matches!(
            parse_obus(&[0x0a, 0x0a, 0x00]),
            Err(Error::Invalid(_))
        ));
    }
}
