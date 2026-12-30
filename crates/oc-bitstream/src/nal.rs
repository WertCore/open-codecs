//! NAL unit framing: Annex B byte streams and length-prefixed samples.
//!
//! H.264, H.265 and H.266 share both framings (Annex B of each standard, and
//! the ISO/IEC 14496-15 sample format). They differ only in the NAL header,
//! which callers check through a predicate.

/// True when `data` begins with a three or four byte start code.
pub fn starts_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// Index of the first `00 00 01` at or after `from`.
fn find_start_code(data: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 2 < data.len() {
        // The third byte decides how far the pattern can be moved: above 1
        // it is in no start code, so none can begin at i, i + 1 or i + 2.
        match data[i + 2] {
            0 => i += 1,
            1 if data[i] == 0 && data[i + 1] == 0 => return Some(i),
            _ => i += 3,
        }
    }
    None
}

/// Splits an Annex B byte stream into NAL units, start codes stripped.
///
/// Zero bytes before the next start code, or at the end of the stream, are
/// `zero_byte` and `trailing_zero_8bits` (B.1), not NAL unit data: the last
/// byte of a NAL unit is never zero (7.4.1).
pub fn split_annex_b(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut next = find_start_code(data, 0);
    while let Some(code) = next {
        let start = code + 3;
        next = find_start_code(data, start);
        let mut end = next.unwrap_or(data.len());
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if end > start {
            out.push(&data[start..end]);
        }
    }
    out
}

/// The big-endian length of `width` bytes at `pos`, and the unit it frames.
/// `None` when the length is zero or runs past the end.
fn unit_at(data: &[u8], pos: usize, width: usize) -> Option<&[u8]> {
    let start = pos.checked_add(width)?;
    let prefix = data.get(pos..start)?;
    let length = prefix.iter().fold(0usize, |n, &b| (n << 8) | b as usize);
    if length == 0 {
        return None;
    }
    data.get(start..start.checked_add(length)?)
}

/// Splits a length-prefixed sample into NAL units, keeping what parses and
/// stopping at the first length that is zero or runs past the end.
///
/// `length_size` is `lengthSizeMinusOne + 1`, so 1 to 4; any other width
/// frames nothing.
pub fn split_length_prefixed(data: &[u8], length_size: usize) -> Vec<&[u8]> {
    let mut out = Vec::new();
    if !(1..=4).contains(&length_size) {
        return out;
    }
    let mut pos = 0;
    while let Some(unit) = unit_at(data, pos, length_size) {
        out.push(unit);
        pos += length_size + unit.len();
    }
    out
}

/// Every NAL unit of `data`, or `None` unless `width` frames all of it into
/// units that `is_nal` accepts.
fn split_exact<'a>(
    data: &'a [u8],
    width: usize,
    is_nal: &impl Fn(&[u8]) -> bool,
) -> Option<Vec<&'a [u8]>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let unit = unit_at(data, pos, width).filter(|unit| is_nal(unit))?;
        out.push(unit);
        pos += width + unit.len();
    }
    (!out.is_empty()).then_some(out)
}

/// Splits a sample whose framing is not known for certain.
///
/// A sample may be length prefixed or Annex B, and a four byte length such
/// as `00 00 01 89` looks exactly like a start code, so the length widths
/// are tried first, `length_size` before the others, and Annex B only when
/// none of them frames the whole sample. `is_nal` rejects units whose header
/// is impossible for the codec, which is what exposes a wrong width.
pub fn split_sample<'a>(
    sample: &'a [u8],
    length_size: usize,
    is_nal: impl Fn(&[u8]) -> bool,
) -> Option<Vec<&'a [u8]>> {
    let mut tried = [false; 5];
    for width in [length_size, 4, 2, 1] {
        if width == 0 || width > 4 || tried[width] {
            continue;
        }
        tried[width] = true;
        if let Some(units) = split_exact(sample, width, &is_nal) {
            return Some(units);
        }
    }
    if starts_annex_b(sample) {
        let units = split_annex_b(sample);
        if !units.is_empty() {
            return Some(units);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Start codes found one byte at a time, straight from the definition.
    fn reference_split(data: &[u8]) -> Vec<&[u8]> {
        let codes: Vec<usize> = (0..data.len().saturating_sub(2))
            .filter(|&i| data[i..i + 3] == [0, 0, 1])
            .collect();
        let mut out = Vec::new();
        for (k, &code) in codes.iter().enumerate() {
            let end = codes.get(k + 1).copied().unwrap_or(data.len());
            let unit = &data[code + 3..end];
            let kept = unit.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1);
            if kept > 0 {
                out.push(&unit[..kept]);
            }
        }
        out
    }

    #[test]
    fn annex_b_matches_the_definition_on_every_short_string() {
        // Every string over the bytes that matter to the scan, so each
        // alignment of the skip against a start code is covered.
        for len in 0..=9u32 {
            for code in 0..4u32.pow(len) {
                let data: Vec<u8> = (0..len).map(|k| (code >> (2 * k) & 3) as u8).collect();
                assert_eq!(split_annex_b(&data), reference_split(&data), "{data:?}");
            }
        }
    }

    #[test]
    fn annex_b_drops_zero_bytes_around_units() {
        let data = [0, 0, 0, 1, 0x40, 1, 0, 0, 0, 1, 0x42, 2, 0, 0, 0];
        assert_eq!(split_annex_b(&data), vec![&[0x40, 1][..], &[0x42, 2][..]]);
        assert!(starts_annex_b(&data));
        assert!(!starts_annex_b(&[0, 0, 2]));
    }

    #[test]
    fn length_prefixed_keeps_units_before_a_bad_length() {
        let data = [0, 2, 0xaa, 0xbb, 0, 1, 0xcc, 0, 9, 0xdd];
        assert_eq!(
            split_length_prefixed(&data, 2),
            vec![&[0xaa, 0xbb][..], &[0xcc][..]]
        );
        for width in [0, 5, usize::MAX] {
            assert!(split_length_prefixed(&data, width).is_empty());
        }
    }

    #[test]
    fn sample_framing_prefers_lengths_over_start_codes() {
        // 0x00000189 is both "00 00 01 89" and a four byte length.
        let mut sample = 0x189u32.to_be_bytes().to_vec();
        sample.extend_from_slice(&[1; 0x189]);
        let units = split_sample(&sample, 4, |_| true).unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].len(), 0x189);
    }

    #[test]
    fn sample_framing_falls_back_when_units_are_rejected() {
        // No width frames this one, so its start code is believed.
        let sample = [0, 0, 1, 0x41, 7];
        assert_eq!(
            split_sample(&sample, 4, |_| true).unwrap(),
            vec![&[0x41, 7][..]]
        );
        // Width 2 frames this one, but only into an impossible header.
        let two = [0, 2, 0x81, 6];
        assert!(split_sample(&two, 2, |unit| unit[0] & 0x80 == 0).is_none());
        assert!(split_sample(&[], 4, |_| true).is_none());
    }
}
