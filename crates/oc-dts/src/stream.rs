//! Access units in raw DTS streams and `.dtshd` files.
//!
//! An access unit is one core frame, the extension substreams that follow it
//! on 32-bit boundaries (clause 7.5.1), or both.

use std::ops::Range;

use oc_bitstream::BitReader;

use crate::header::{CoreHeader, WordForm, SYNC_SUBSTREAM};
use crate::Error;

/// The stream inside a `.dtshd` file, or `data` itself.
///
/// These files are a list of chunks with an eight-letter name and a 64-bit
/// size, starting with `DTSHDHDR`; `STRMDATA` holds the stream.
pub fn payload(data: &[u8]) -> &[u8] {
    if !data.starts_with(b"DTSHDHDR") {
        return data;
    }
    let mut rest = data;
    while let Some((head, tail)) = rest.get(..16).map(|head| (head, &rest[16..])) {
        let size = u64::from_be_bytes(head[8..].try_into().expect("eight bytes"));
        let size = usize::try_from(size).unwrap_or(usize::MAX).min(tail.len());
        if &head[..8] == b"STRMDATA" {
            return &tail[..size];
        }
        rest = &tail[size..];
    }
    &[]
}

/// Header and stored size of the core frame that starts `data`.
pub fn core_frame(data: &[u8]) -> Result<(WordForm, CoreHeader, usize), Error> {
    let form = WordForm::detect(data).ok_or(Error::NoFrames)?;
    let start = form.unpack(&data[..data.len().min(32)]);
    let header = CoreHeader::read(&mut BitReader::new(&start))?;
    Ok((form, header, form.stored_len(header.frame_size)))
}

/// Index and size of the extension substream that starts `data`.
fn substream_size(data: &[u8]) -> Option<(u32, usize)> {
    let mut r = BitReader::new(data);
    if r.u(32).ok()? != SYNC_SUBSTREAM {
        return None;
    }
    r.skip(8).ok()?;
    let index = r.u(2).ok()?;
    let (header, size) = if r.flag().ok()? { (12, 20) } else { (8, 16) };
    let header = r.u(header).ok()? as usize + 1;
    let size = r.u(size).ok()? as usize + 1;
    (header >= 10 && header <= size).then_some((index, size))
}

/// Byte ranges of the substreams in the access unit that starts `data`: the
/// core frame, if any, and the extension substreams. `None` when nothing
/// starts there. The last range may end past the data.
pub fn substreams(data: &[u8]) -> Option<(Option<Range<usize>>, Vec<Range<usize>>)> {
    let core = core_frame(data).ok().map(|(_, _, size)| 0..size);
    let mut end = core.as_ref().map_or(0, |range| range.end);
    let mut list = Vec::new();
    let mut next_index = 0;
    loop {
        // Encoders differ on whether the padding is stored.
        let aligned = (end + 3) & !3;
        let found = [aligned, end].into_iter().find_map(|at| {
            let (index, size) = substream_size(data.get(at..)?)?;
            (index >= next_index).then_some((at, index, size))
        });
        let Some((at, index, size)) = found else {
            break;
        };
        list.push(at..at + size);
        end = at + size;
        next_index = index + 1;
    }
    (core.is_some() || !list.is_empty()).then_some((core, list))
}

/// Whether a stream starts within the first `within` bytes of `data`: a
/// `.dtshd` file, or an access unit with either another one close behind it or
/// nothing else in the file.
pub fn is_dts(data: &[u8], within: usize) -> bool {
    // Room for frames that a player for PCM gets padded with silence.
    const GAP: usize = 1 << 14;
    if data.starts_with(b"DTSHDHDR") {
        return true;
    }
    let longest = 2 * GAP + within;
    let mut units = Units::new(&data[..data.len().min(longest)]);
    let Some(first) = units.next() else {
        return false;
    };
    let end = units.position;
    if end - first.len() > within {
        return false;
    }
    match units.next() {
        Some(second) => {
            let form = |unit: &[u8]| {
                core_frame(unit)
                    .ok()
                    .map(|(form, h, _)| (form, h.sample_rate))
            };
            units.position - second.len() - end <= GAP && form(first) == form(second)
        }
        // The second one of a stream with long units may be out of sight.
        None => end == data.len() || (end >= GAP && data.len() > longest),
    }
}

/// Iterator over the access units of a raw stream.
///
/// Bytes that belong to no unit (padding, damage) are skipped. A unit cut
/// short by the end of the data is returned as far as it goes.
pub struct Units<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> Units<'a> {
    /// `data` is a raw stream or a `.dtshd` file.
    pub fn new(data: &'a [u8]) -> Self {
        Units {
            data: payload(data),
            position: 0,
        }
    }
}

impl<'a> Iterator for Units<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        while self.position + 10 <= self.data.len() {
            let rest = &self.data[self.position..];
            // Every sync word starts with one of these.
            if !matches!(rest[0], 0x7f | 0xfe | 0x1f | 0xff | 0x64) {
                self.position += 1;
                continue;
            }
            let Some((core, list)) = substreams(rest) else {
                self.position += 1;
                continue;
            };
            let end = list.last().or(core.as_ref()).map_or(0, |range| range.end);
            let end = end.min(rest.len());
            self.position += end;
            return Some(&rest[..end]);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_header_is_skipped() {
        let mut file = b"DTSHDHDR".to_vec();
        file.extend(4u64.to_be_bytes());
        file.extend([9; 4]);
        file.extend(b"STRMDATA");
        file.extend(3u64.to_be_bytes());
        file.extend([1, 2, 3, 4, 5]);
        assert_eq!(payload(&file), [1, 2, 3]);
        // A size larger than the file is cut, and a missing chunk is empty.
        file[20 + 8] = 0xff;
        assert_eq!(payload(&file), [1, 2, 3, 4, 5]);
        assert_eq!(payload(&file[..20]), []);
        assert_eq!(payload(&[1, 2]), [1, 2]);
    }

    #[test]
    fn a_stream_needs_a_second_unit() {
        // An extension substream of 16 bytes, header 10.
        let mut unit = [0; 16];
        unit[..4].copy_from_slice(&SYNC_SUBSTREAM.to_be_bytes());
        unit[5..9].copy_from_slice(&(9u32 << 21 | 15 << 5).to_be_bytes());
        assert_eq!(Units::new(&unit).count(), 1);
        assert!(is_dts(&unit, 0));
        assert!(is_dts(&unit.repeat(2), 0));
        let late = [&[0; 7][..], &unit.repeat(3)].concat();
        assert!(is_dts(&late, 7) && !is_dts(&late, 6));
        assert!(!is_dts(&[&unit[..], &[0; 40]].concat(), 0));
        assert!(is_dts(b"DTSHDHDR", 0) && !is_dts(&[], 0));
    }

    #[test]
    fn noise_has_no_units() {
        let data: Vec<u8> = (0..4000u32).map(|k| ((k * k) >> 3) as u8).collect();
        assert_eq!(Units::new(&data).count(), 0);
        assert_eq!(Units::new(&[]).count(), 0);
    }
}
