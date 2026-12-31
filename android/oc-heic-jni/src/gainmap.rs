//! Gain maps in JPEG files: pictures after the end of the photo that say how much
//! brighter its parts get on an HDR screen.
//!
//! The photo names them in a directory in its XMP packet (Ultra HDR image format
//! 1.1) or in its Multi-Picture Format index (CIPA DC-007). How to apply them is
//! in the map: as in ISO 21496-1, as XMP properties, or as iPhones do it.

use oc_media::hdr::{apple_headroom, from_apple, GainInfo, GainMap};

use crate::motion::Xmp;

const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ISO: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const INDEX: &[u8] = b"MPF\0";
/// More than a gain map ever has; what claims to be larger is not decoded.
const MAX_PIXELS: usize = 1 << 26;

/// The parts of the segments before the coded picture that matter here.
#[derive(Default)]
struct Segments<'a> {
    xmp: Option<&'a [u8]>,
    iso: Option<&'a [u8]>,
    /// The index, and where its offsets count from.
    index: Option<(&'a [u8], usize)>,
}

impl<'a> Segments<'a> {
    fn of(jpeg: &'a [u8]) -> Option<Segments<'a>> {
        let mut out = Segments::default();
        let mut at = jpeg.starts_with(&[0xFF, 0xD8]).then_some(2)?;
        while let Some(&[0xFF, marker, high, low]) = jpeg.get(at..at + 4) {
            if marker == 0xFF {
                at += 1;
                continue;
            }
            let size = u16::from_be_bytes([high, low]) as usize;
            if matches!(marker, 0xDA | 0xD9) || size < 2 {
                break;
            }
            let Some(data) = jpeg.get(at + 4..at + 2 + size) else { break };
            match marker {
                0xE1 if data.starts_with(XMP) => out.xmp = out.xmp.or(Some(&data[XMP.len()..])),
                0xE2 if data.starts_with(ISO) => out.iso = Some(&data[ISO.len()..]),
                0xE2 if data.starts_with(INDEX) => out.index = Some((&data[4..], at + 8)),
                _ => {}
            }
            at += 2 + size;
        }
        Some(out)
    }
}

/// The gain map of a JPEG photo, if it has one that this can read.
pub fn of_jpeg(jpeg: &[u8]) -> Option<GainMap> {
    let photo = Segments::of(jpeg)?;
    let mut places = Vec::new();
    if let Some(xmp) = photo.xmp {
        let text = String::from_utf8_lossy(xmp);
        // The parts are in the order of the file, and the last ends with it.
        let mut end = jpeg.len() as u64;
        for part in Xmp::parse(&text).container().iter().skip(1).rev() {
            let Some(start) = end.checked_sub(part.padding).and_then(|end| end.checked_sub(part.length)) else { break };
            if part.semantic == "GainMap" {
                places.push((start as usize, part.length as usize));
            }
            end = start;
        }
    }
    if let Some((index, base)) = photo.index {
        places.extend(pictures(index).into_iter().filter_map(|(at, len)| Some((base.checked_add(at)?, len))));
    }
    places.iter().find_map(|&(at, len)| read(jpeg.get(at..at.checked_add(len)?)?, jpeg))
}

/// Offset and length of the pictures after the first in a Multi-Picture index.
fn pictures(index: &[u8]) -> Vec<(usize, usize)> {
    let little = index.starts_with(b"II");
    let number = |at: usize, len: usize| {
        let bytes = index.get(at..at.checked_add(len)?)?;
        let add = |sum: usize, &b: &u8| sum << 8 | b as usize;
        Some(if little { bytes.iter().rev().fold(0, add) } else { bytes.iter().fold(0, add) })
    };
    let entries = || {
        let directory = number(4, 4)?;
        let fields = (0..number(directory, 2)?).map(|i| directory + 2 + i * 12);
        let list = fields.take(32).find(|&at| number(at, 2) == Some(0xB002))?;
        Some((number(list + 8, 4)?, number(list + 4, 4)? / 16))
    };
    let Some((list, count)) = entries() else { return Vec::new() };
    (1..count.min(16)).filter_map(|i| Some((number(list + i * 16 + 8, 4)?, number(list + i * 16 + 4, 4)?))).collect()
}

/// `map` as a gain map of `photo`.
fn read(map: &[u8], photo: &[u8]) -> Option<GainMap> {
    let segments = Segments::of(map)?;
    let text = String::from_utf8_lossy(segments.xmp.unwrap_or_default());
    let xmp = Xmp::parse(&text);
    let info = segments.iso.and_then(GainInfo::parse_iso).or_else(|| from_xmp(&xmp));
    if info.is_none() && xmp.value("HDRGainMapVersion").is_none() {
        return None;
    }
    let (width, height) = oc_image::image_size(map).ok()?;
    if width.checked_mul(height)? > MAX_PIXELS {
        return None;
    }
    let image = oc_image::decode(map).ok()?;
    let pixels = image.rgba.chunks_exact(4);
    match info {
        Some(info) => {
            let rgb = pixels.flat_map(|px| [px[0], px[1], px[2]]).collect();
            Some(GainMap { width: image.width, height: image.height, rgb, info })
        }
        None => {
            let grey: Vec<u8> = pixels.map(|px| px[1]).collect();
            let head = &photo[..photo.len().min(1 << 18)];
            from_apple(image.width, image.height, &grey, apple_headroom(head)?)
        }
    }
}

fn from_xmp(xmp: &Xmp) -> Option<GainInfo> {
    if xmp.value("BaseRenditionIsHDR").is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1") {
        return None;
    }
    let numbers = |name: &str, default: Option<f32>| match xmp.numbers(name)[..] {
        [all] => Some([all; 3]),
        [r, g, b] => Some([r, g, b]),
        _ => default.map(|v| [v; 3]),
    };
    GainInfo {
        min: numbers("GainMapMin", Some(0.0))?,
        max: numbers("GainMapMax", None)?,
        gamma: numbers("Gamma", Some(1.0))?,
        offset_sdr: numbers("OffsetSDR", Some(1.0 / 64.0))?,
        offset_hdr: numbers("OffsetHDR", Some(1.0 / 64.0))?,
        // Apple writes the names of ISO 21496-1 into this packet.
        capacity_min: numbers("HDRCapacityMin", None).or(numbers("BaseHeadroom", Some(0.0)))?[0],
        capacity_max: numbers("HDRCapacityMax", None).or(numbers("AlternateHeadroom", None))?[0],
    }
    .checked()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(marker: u8, parts: &[&[u8]]) -> Vec<u8> {
        let data = parts.concat();
        [&[0xFF, marker][..], &(data.len() as u16 + 2).to_be_bytes(), &data].concat()
    }

    /// A JPEG file with more segments at its start.
    fn jpeg(size: usize, value: u8, segments: &[Vec<u8>]) -> Vec<u8> {
        let rgba = [value, value, value, 255].repeat(size * size);
        let file = oc_image::encode_jpeg_rgba(size, size, &rgba, 100);
        [&file[..2], &segments.concat(), &file[2..]].concat()
    }

    fn directory(map: usize) -> Vec<u8> {
        let xmp = format!(
            "<rdf:Description hdrgm:Version='1.0'><Container:Directory><rdf:Seq>\
             <rdf:li><Container:Item Item:Semantic='Primary' Item:Mime='image/jpeg'/></rdf:li>\
             <rdf:li><Container:Item Item:Semantic='GainMap' Item:Mime='image/jpeg' Item:Length='{map}'/></rdf:li>\
             </rdf:Seq></Container:Directory></rdf:Description>"
        );
        segment(0xE1, &[XMP, xmp.as_bytes()])
    }

    const PROPERTIES: &[u8] = b"<rdf:Description hdrgm:Version='1.0' hdrgm:GainMapMax='2' hdrgm:HDRCapacityMax='2'/>";

    #[test]
    fn a_map_in_the_directory() {
        let map = jpeg(8, 128, &[segment(0xE1, &[XMP, PROPERTIES])]);
        let mut photo = jpeg(32, 200, &[directory(map.len())]);
        assert_eq!(of_jpeg(&photo), None);
        photo.extend(&map);
        let found = of_jpeg(&photo).unwrap();
        assert_eq!((found.width, found.height), (8, 8));
        assert!(found.rgb.iter().all(|v| v.abs_diff(128) <= 1));
        assert_eq!((found.info.max, found.info.offset_sdr), ([2.0; 3], [1.0 / 64.0; 3]));
    }

    #[test]
    fn a_map_in_the_index() {
        let pair = |n: u32, d: u32| [n.to_be_bytes(), d.to_be_bytes()].concat();
        let iso = [vec![0; 5], pair(0, 1), pair(3, 1), pair(0, 1), pair(3, 1), pair(1, 1), pair(0, 1), pair(0, 1)].concat();
        let map = jpeg(8, 60, &[segment(0xE2, &[ISO, &iso])]);
        let index = |offset: u32| {
            let mut index = b"MPF\0II*\0\x08\0\0\0\x01\0\x02\xB0\x07\0\x20\0\0\0\x1A\0\0\0\0\0\0\0".to_vec();
            index.extend([0; 16]);
            index.extend([0; 4]);
            index.extend((map.len() as u32).to_le_bytes());
            index.extend(offset.to_le_bytes());
            index.extend([0; 4]);
            vec![segment(0xE2, &[&index])]
        };
        let size = jpeg(32, 200, &index(0)).len();
        // Offsets count from after the four letters.
        let mut photo = jpeg(32, 200, &index(size as u32 - 10));
        photo.extend(&map);
        let found = of_jpeg(&photo).unwrap();
        assert_eq!((found.width, found.info.max), (8, [3.0; 3]));
    }

    #[test]
    fn damaged_files_have_no_map_or_a_valid_one() {
        let map = jpeg(8, 128, &[segment(0xE1, &[XMP, PROPERTIES])]);
        let mut photo = jpeg(32, 200, &[directory(map.len())]);
        photo.extend(&map);
        let mut state = 1u64;
        let mut random = move |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        for _ in 0..3000 {
            let mut file = photo.clone();
            for _ in 0..1 + random(4) {
                let at = random(file.len());
                file[at] = random(256) as u8;
            }
            file.truncate(photo.len() - random(3) * random(photo.len()) / 2);
            if let Some(found) = of_jpeg(&file) {
                assert_eq!(found.rgb.len(), found.width * found.height * 3);
                assert_eq!(found.info.checked(), Some(found.info));
            }
        }
    }
}
