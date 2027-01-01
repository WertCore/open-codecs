//! Access units in raw streams, and in the bursts of S/PDIF (IEC 61937), which have
//! the bytes of each word the other way round.

use std::borrow::Cow;
use std::ops::Range;

use crate::header::{frame_size, is_intact, starts_unit, PREFIX};

/// What [`find_unit`] sees at the start of some data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found {
    /// An access unit. At the end of a stream it can go on after the data.
    Unit(Range<usize>),
    /// Not enough to tell; there is no unit in this many bytes at the start.
    More(usize),
}

/// Eight programmes, each with eight frames of more channels.
const MOST_FRAMES: usize = 72;

/// The bytes in the order of the specification.
pub(crate) fn in_order(data: &[u8]) -> Cow<'_, [u8]> {
    if !data.starts_with(&[0x77, 0x0b]) {
        return Cow::Borrowed(data);
    }
    let words = data.chunks_exact(2).flat_map(|word| [word[1], word[0]]);
    Cow::Owned(words.collect())
}

/// What the first bytes of a frame say, in either order.
fn prefix(data: &[u8]) -> Option<([u8; PREFIX], bool)> {
    let mut first: [u8; PREFIX] = data.get(..PREFIX)?.try_into().ok()?;
    let is_swapped = first[..2] == [0x77, 0x0b];
    if is_swapped {
        first.chunks_exact_mut(2).for_each(|word| word.swap(0, 1));
    }
    Some((first, is_swapped))
}

fn size_at(data: &[u8]) -> Option<usize> {
    frame_size(&prefix(data)?.0)
}

/// The first access unit in `data`, which is a part of a raw stream. `last` says
/// that nothing comes after it. A sync word counts if the frame is intact, or if
/// another one is where the frame ends.
pub fn find_unit(data: &[u8], last: bool) -> Found {
    let mut position = 0;
    while let Some((first, is_swapped)) = prefix(&data[position..]) {
        let rest = &data[position..];
        let Some(size) = frame_size(&first) else {
            position += 1;
            continue;
        };
        if rest.len() < size + PREFIX && !last {
            break;
        }
        let is_followed = match rest.get(size..) {
            Some([]) => last,
            Some(next) => size_at(next).is_some(),
            // Cut off, which nobody can tell from a few bytes that look like it.
            None => size_at(rest).is_some() && position == 0,
        };
        let is_frame = is_followed
            || rest.get(..size).is_some_and(|frame| {
                let enhanced = first[5] >> 3 > 10;
                is_intact(&in_order(frame), enhanced)
            });
        if !is_frame {
            position += 1;
            continue;
        }
        // More channels and other programmes belong to it.
        let mut end = size;
        for _ in 1..MOST_FRAMES {
            match rest.get(end..).and_then(prefix) {
                Some((next, swapped)) if swapped == is_swapped && !starts_unit(&next) => {
                    match frame_size(&next) {
                        Some(size) => end += size,
                        None => break,
                    }
                }
                Some(_) => break,
                None if last => break,
                None => return Found::More(position),
            }
        }
        return Found::Unit(position..position + end);
    }
    Found::More(position)
}

/// Whether a stream starts within the first `within` bytes of `data`: an access unit
/// with either another one close behind it or nothing else in the file.
pub fn is_ac3(data: &[u8], within: usize) -> bool {
    // A burst of IEC 61937 is as long as the sound in it: 1536 samples of four bytes,
    // and four times that for E-AC-3.
    const BURST: usize = 4 * 1536 * 4;
    let Found::Unit(first) = find_unit(data, true) else {
        return false;
    };
    if first.start > within || first.end > data.len() {
        return false;
    }
    let rest = &data[first.end..];
    match find_unit(&rest[..rest.len().min(2 * BURST)], true) {
        Found::Unit(second) => second.start <= BURST,
        Found::More(_) => rest.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of 64 words at 48 kHz with right check sums: nothing else.
    fn frame() -> Vec<u8> {
        include_bytes!("../tests/data/version_10.ac3").to_vec()
    }

    fn units(data: &[u8]) -> Vec<Range<usize>> {
        let (mut at, mut units) = (0, Vec::new());
        while let Found::Unit(unit) = find_unit(&data[at..], true) {
            units.push(at + unit.start..at + unit.end);
            at += unit.end;
        }
        units
    }

    #[test]
    fn finds_frames_in_either_order_and_after_damage() {
        let stream = frame();
        let whole = units(&stream);
        assert_eq!(whole.len(), 3);
        assert_eq!((whole[0].start, whole[2].end), (0, stream.len()));
        let swapped: Vec<u8> = stream.chunks(2).flat_map(|w| [w[1], w[0]]).collect();
        assert_eq!(units(&swapped), whole);
        assert_eq!(*in_order(&swapped), stream[..]);
        // Half of the first frame, and bytes that look like a start.
        let cut = [&[0x0b, 0x77, 0, 0, 0, 0x40, 9][..], &stream[200..]].concat();
        let found = units(&cut);
        assert_eq!(found.len(), 2);
        assert_eq!(cut[found[0].clone()], stream[whole[1].clone()]);
        // A changed byte leaves the frame where it is.
        let mut damaged = stream.clone();
        damaged[300] ^= 1;
        assert_eq!(units(&damaged), whole);
    }

    #[test]
    fn a_unit_in_a_part_of_a_stream_waits_for_its_end() {
        let stream = frame();
        let first = units(&stream)[0].clone();
        for end in 0..stream.len() {
            match find_unit(&stream[..end], false) {
                Found::Unit(unit) => assert!(unit == first && end >= first.end + PREFIX),
                Found::More(skipped) => assert!(skipped == 0 && end < first.end + PREFIX),
            }
        }
    }

    #[test]
    fn a_stream_needs_a_second_unit_or_nothing_more() {
        let stream = frame();
        let first = units(&stream)[0].clone();
        assert!(is_ac3(&stream, 0) && is_ac3(&stream[first.clone()], 0));
        assert!(!is_ac3(&[&stream[first], &[1; 5000]].concat(), 0));
        let late = [&[0; 7][..], &stream].concat();
        assert!(is_ac3(&late, 7) && !is_ac3(&late, 6));
        assert!(!is_ac3(&[], 0) && !is_ac3(&[0x0b, 0x77], 0));
    }
}
