//! Where an image begins and ends in a stream of several.
//!
//! An application segment or a comment can hold a whole image, as the
//! thumbnail in the Exif segment of a photo, so these are left out by their
//! length. That a length is right shows in what follows it; a damaged one
//! must not cost the images after it. Elsewhere no start of image marker can
//! hide: every `FF` in entropy-coded data is followed by a zero or a restart
//! marker (T.81 B.1.1.5), and no table has one but the mapping tables of
//! JPEG-LS.

use crate::error::{Error, Result};
use crate::marker::{code, Field};
use crate::{probe, Info};

/// True when `data` begins with a start of image marker.
pub fn is_jpeg(data: &[u8]) -> bool {
    data.starts_with(&[0xFF, code::SOI])
}

/// True when this looks like a JPEG image or a stream of them, and not like
/// another file that has the two bytes of a start of image marker somewhere:
/// the marker comes early, and another one right after it.
pub fn starts_like_jpeg(data: &[u8]) -> bool {
    frame_start(&data[..data.len().min(4096)]).is_some_and(|at| data.get(at + 2) == Some(&0xFF))
}

/// The offset of the first start of image marker in `data`, which a
/// container sample may have padding before.
pub fn frame_start(data: &[u8]) -> Option<usize> {
    find_soi(data).ok()
}

/// The offset of the first start of image marker in `data`.
pub(crate) fn find_soi(data: &[u8]) -> Result<usize> {
    let mut at = 0;
    while let Some((found, marker)) = next_marker(data, at) {
        if marker == code::SOI {
            return Ok(found);
        }
        at = found + 2;
    }
    Err(Error::NotJpeg)
}

/// The next `FF` from `at` on that a zero or another `FF` does not follow,
/// with the byte that does.
fn next_marker(data: &[u8], mut at: usize) -> Option<(usize, u8)> {
    loop {
        at += data.get(at..)?.iter().position(|&byte| byte == 0xFF)?;
        match *data.get(at + 1)? {
            0xFF => at += 1,
            0x00 => at += 2,
            marker => return Some((at, marker)),
        }
    }
}

/// Where the entropy-coded data from `at` on ends, in JPEG-LS those with
/// `bit_stuffing`.
pub(crate) fn end_of_scan(data: &[u8], mut at: usize, bit_stuffing: bool) -> usize {
    while let Some((found, marker)) = next_marker(data, at) {
        if !(0xD0..=0xD7).contains(&marker) && !(bit_stuffing && marker < 0x80) {
            return found;
        }
        at = found + 2;
    }
    data.len()
}

/// Splits a stream of concatenated images (a `.mjpeg` file, what a camera
/// sends) into them, each from its start of image marker to just before the
/// next. What precedes the first marker is left out; what follows an end of
/// image marker stays with its image.
pub fn split_frames(data: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut rest = find_soi(data).map_or(&[][..], |start| &data[start..]);
    while !rest.is_empty() {
        let (frame, after) = rest.split_at(frame_length(rest));
        frames.push(frame);
        rest = after;
    }
    frames
}

/// Like [`split_frames`], but the two fields of a frame stay together, as in
/// a sample of an AVI file. Their AVI1 segments tell.
pub fn split_samples(data: &[u8]) -> Vec<&[u8]> {
    let mut samples: Vec<&[u8]> = Vec::new();
    let mut before = Field::Frame;
    let mut end = 0;
    for frame in split_frames(data) {
        // Images are next to each other in `data`.
        let start = if end == 0 { find_soi(data).unwrap_or(0) } else { end };
        end = start + frame.len();
        let field = match probe(frame) {
            Ok(Info { avi1: Some(avi1), .. }) => avi1.field,
            _ => Field::Frame,
        };
        match samples.last_mut() {
            Some(last) if matches!((before, field), (Field::Odd, Field::Even) | (Field::Even, Field::Odd)) => {
                *last = &data[end - last.len() - frame.len()..end];
                before = Field::Frame;
            }
            _ => {
                samples.push(frame);
                before = field;
            }
        }
    }
    samples
}

/// The length of the image at the start of `data`, with what comes after it
/// before the next one.
fn frame_length(data: &[u8]) -> usize {
    let mut at = 2;
    let mut ended = false;
    while let Some((found, marker)) = next_marker(data, at) {
        at = found + 2;
        match marker {
            // What follows an image need not be one, and has the two bytes by
            // chance sooner or later. Right after it they are no chance.
            code::SOI if !ended || data.get(at) == Some(&0xFF) || is_padding(&data[..found]) => return found,
            code::EOI => ended = true,
            0xE0..=0xEF | code::COM | code::LSE if !ended => {
                let length = data.get(at..at + 2).map_or(0, |b| usize::from(u16::from_be_bytes([b[0], b[1]])));
                if length >= 2 && data.get(at + length) == Some(&0xFF) {
                    at += length;
                }
            }
            _ => {}
        }
    }
    data.len()
}

/// Whether nothing but zeros and fill bytes comes after the last end of image
/// marker in `data`.
fn is_padding(data: &[u8]) -> bool {
    let kept = data.iter().rposition(|&byte| byte != 0 && byte != 0xFF);
    kept.is_some_and(|at| at > 0 && data[at - 1..=at] == [0xFF, code::EOI])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_splits_at_every_start_of_image() {
        let data = [0xEE, 0xFF, 0xD8, 0x11, 0xFF, 0xD9, 0x00, 0xFF, 0xD8, 0x22, 0xFF, 0xD9, 0xFF];
        let frames = split_frames(&data);
        assert_eq!(frames, [&data[1..7], &data[7..13]]);
        assert!(split_frames(&[0xFF, 0x00, 0xD8]).is_empty());
        assert!(split_frames(&[]).is_empty());
        // One frame, no end of image marker.
        assert_eq!(split_frames(&[0xFF, 0xD8, 0x01]), [&[0xFF, 0xD8, 0x01][..]]);
    }

    #[test]
    fn the_start_of_image_is_found_after_padding() {
        assert_eq!(find_soi(&[0x00, 0x00, 0xFF, 0xD8]), Ok(2));
        assert_eq!(find_soi(&[0xFF, 0x00, 0xFF, 0xFF, 0xD8]), Ok(3));
        assert_eq!(find_soi(&[0xFF, 0xE0, 0x00]), Err(Error::NotJpeg));
        assert_eq!(find_soi(&[0xFF]), Err(Error::NotJpeg));
    }

    /// A start of image marker, the segments, and an end of image marker.
    fn image(segments: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        for (marker, payload) in segments {
            out.extend([0xFF, *marker]);
            out.extend((payload.len() as u16 + 2).to_be_bytes());
            out.extend(*payload);
        }
        out.extend([0xFF, 0xD9]);
        out
    }

    #[test]
    fn an_image_in_a_segment_is_no_frame() {
        let thumbnail = image(&[(0xDB, &[1, 2, 3])]);
        for marker in [0xE0, 0xE1, 0xED, 0xFE] {
            let photo = image(&[(marker, &thumbnail), (0xDB, &[4])]);
            let stream = [&photo[..], &thumbnail, &photo].concat();
            assert_eq!(split_frames(&stream), [&photo[..], &thumbnail, &photo], "{marker:x}");
        }
        // Not in a table, where a length can only be damaged.
        let odd = image(&[(0xDB, &thumbnail)]);
        assert_eq!(split_frames(&odd).len(), 2);
    }

    #[test]
    fn a_damaged_length_costs_no_other_frame() {
        let frame = image(&[(0xE0, b"JFIF"), (0xDB, &[1; 65])]);
        for length in [0u16, 1, 3, 90, 200, 0xFFFF] {
            let mut damaged = frame.clone();
            damaged[4..6].copy_from_slice(&length.to_be_bytes());
            let stream = [&damaged[..], &frame, &frame].concat();
            assert_eq!(split_frames(&stream), [&damaged[..], &frame, &frame], "{length}");
        }
    }

    #[test]
    fn what_follows_an_image_is_searched_with_more_care() {
        let frame = image(&[(0xDB, &[1])]);
        let noise = [1, 0xFF, 0xD8, 2, 0xFF, 0xE1, 0xFF, 0xFF, 3];
        let stream = [&frame[..], &noise, &frame].concat();
        assert_eq!(split_frames(&stream), [&stream[..frame.len() + noise.len()], &frame]);
    }

    #[test]
    fn only_what_begins_with_an_image_looks_like_one() {
        let frame = image(&[]);
        assert!(starts_like_jpeg(&frame) && starts_like_jpeg(&[&[0; 100][..], &frame].concat()));
        assert!(!starts_like_jpeg(&[&[0; 5000][..], &frame].concat()));
        assert!(!starts_like_jpeg(&[0, 0, 0, 8, b'w', b'i', b'd', b'e', 0xFF, 0xD8, 7]));
        assert!(!starts_like_jpeg(&[]));
    }
}
