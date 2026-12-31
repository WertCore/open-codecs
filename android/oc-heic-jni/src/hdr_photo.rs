//! Keeps an edited photo HDR: the gain map of the original is made anew for the
//! edited picture and saved with it as an Ultra HDR JPEG file.
//!
//! The light that the original has on an HDR screen gets the same adjustments as
//! its SDR picture, with room above white (see [`crate::grade`]); the new gains are
//! what is between the two. Light and values have a gamma of 2.2 between them there,
//! so an adjustment that only multiplies values leaves the gains as they are. The picture itself is the one that the editor made, and
//! programs that do not know gain maps show just that.

use oc_media::hdr::{GainInfo, GainMap};

use crate::grade::{look, Tone};
use crate::video_edit::RenderConfig;
use crate::{gainmap, DecodedImage};

const JPEG: &[u8] = &[0xFF, 0xD8];
/// Bytes after the render configuration in [`Edits::parse`].
const PLACE_LEN: usize = 25;
const MAP_QUALITY: u8 = 90;
const GAMMA: f32 = 2.2;
/// Values below this do not get much of a gain, as they could be black after an edit.
const DARK: f32 = 0.01;

/// What the photo editor did to a picture.
pub struct Edits {
    pub look: RenderConfig,
    /// Where a place in the edited picture was in the upright original, both from 0
    /// to 1: x = `[0]` u + `[1]` v + `[2]`, and y with the other three.
    pub place: [f32; 6],
    /// How the pixels of the file are turned, as EXIF has it (1 to 8).
    pub orientation: u8,
}

impl Edits {
    /// A render configuration, then the place as six numbers (f32, big-endian) and
    /// the orientation.
    pub fn parse(bytes: &[u8]) -> Result<Edits, String> {
        let at = bytes.len().checked_sub(PLACE_LEN).ok_or("IMAGE_INVALID: no place in the edits")?;
        let look = RenderConfig::parse(&bytes[..at])?;
        let mut place = [0f32; 6];
        for (v, bytes) in place.iter_mut().zip(bytes[at..].chunks_exact(4)) {
            *v = f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        if !place.iter().all(|v| v.abs() < 100.0) {
            return Err("IMAGE_INVALID: no such place in a picture".to_string());
        }
        Ok(Edits { look, place, orientation: bytes[at + 24] })
    }
}

/// The edited picture as a JPEG file, with a gain map if the original has one that
/// still does something.
pub fn encode(original: &[u8], edits: &Edits, width: i32, height: i32, rgba: &[u8], quality: i32) -> Result<Vec<u8>, String> {
    // Without the map of a damaged file the picture is still worth saving.
    let map = edited_map(original, edits, width as u32, height as u32);
    let photo = crate::image::encode_jpeg_rgba(width, height, rgba, quality)?;
    Ok(match map {
        Some(map) => ultra_hdr(&photo, &map),
        None => photo,
    })
}

/// The original with its gain map, not much larger than that.
fn decode(original: &[u8]) -> Option<DecodedImage> {
    const MAX_DIM: u32 = crate::GAIN_MAP_MAX_DIM;
    if original.starts_with(JPEG) {
        let gain_map = gainmap::of_jpeg(original).map(crate::smaller_gain_map)?;
        let mut image = crate::image::decode_image_capped(original, MAX_DIM).ok()?;
        image.gain_map = Some(gain_map);
        return Some(image);
    }
    crate::decode_heif_hdr(original, MAX_DIM).ok()
}

/// Three numbers for each pixel, read at any place.
struct Field<'a> {
    width: usize,
    height: usize,
    data: &'a dyn Fn(usize) -> [f32; 3],
}

impl Field<'_> {
    /// Between the four pixels around a place from 0 to 1.
    fn at(&self, u: f32, v: f32) -> [f32; 3] {
        let axis = |v: f32, size: usize| {
            let v = (v * size as f32 - 0.5).max(0.0).min(size as f32 - 1.0);
            let first = v as usize;
            (first, (first + 1).min(size - 1), v - first as f32)
        };
        let ((x0, x1, fx), (y0, y1, fy)) = (axis(u, self.width), axis(v, self.height));
        let [a, b, c, d] = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| (self.data)(y * self.width + x));
        std::array::from_fn(|i| {
            let (top, bottom) = (a[i] + (b[i] - a[i]) * fx, c[i] + (d[i] - c[i]) * fx);
            top + (bottom - top) * fy
        })
    }
}

fn edited_map(original: &[u8], edits: &Edits, width: u32, height: u32) -> Option<GainMap> {
    let photo = decode(original)?;
    let map = photo.gain_map.as_ref().filter(|map| map.width > 0 && map.height > 0)?;
    let info = &map.info;
    let turned = |[u, v]: [f32; 2]| match edits.orientation {
        2 => [1.0 - u, v],
        3 => [1.0 - u, 1.0 - v],
        4 => [u, 1.0 - v],
        5 => [v, u],
        6 => [v, 1.0 - u],
        7 => [1.0 - v, 1.0 - u],
        8 => [1.0 - v, u],
        _ => [u, v],
    };
    let upright = if edits.orientation >= 5 { (map.height, map.width) } else { (map.width, map.height) };

    // First as large as the old map and the same way up as the original, as a
    // vignette has its place there.
    let bytes = |data: &[u8], at: usize| [data[at] as f32, data[at + 1] as f32, data[at + 2] as f32];
    let colours = |at: usize| bytes(&photo.rgba, at * 4).map(|v| v / 255.0);
    let (photo_size, map_size) = ((photo.width as usize, photo.height as usize), (map.width, map.height));
    let colours = Field { width: photo_size.0, height: photo_size.1, data: &colours };
    let values = |at: usize| bytes(&map.rgb, at * 3);
    let values = Field { width: map_size.0, height: map_size.1, data: &values };
    let (w, h) = upright;
    // What a screen with all of the light that the map can use would show.
    let peak = (info.capacity_max / GAMMA).exp2();
    let sdr = Tone::SDR;
    let hdr = Tone { peak, luma: sdr.luma };
    let mut gains = vec![[0f32; 3]; w * h];
    let mut rows: [[Vec<f32>; 3]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| vec![0f32; w]));
    for (y, gains) in gains.chunks_exact_mut(w).enumerate() {
        for x in 0..w {
            let [u, v] = turned([(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32]);
            let (colour, value) = (colours.at(u, v), values.at(u, v));
            for c in 0..3 {
                let share = (value[c] / 255.0).powf(1.0 / info.gamma[c]);
                gains[x][c] = info.min[c] + (info.max[c] - info.min[c]) * share;
                rows[0][c][x] = colour[c];
                rows[1][c][x] = (colour[c] * (gains[x][c] / GAMMA).exp2()).min(peak);
            }
        }
        if !edits.look.look_active() {
            continue;
        }
        for (rows, tone) in rows.iter_mut().zip([&sdr, &hdr]) {
            let [r, g, b] = rows;
            look([r, g, b], y, h, &edits.look, tone);
        }
        for (x, gain) in gains.iter_mut().enumerate() {
            *gain = std::array::from_fn(|c| GAMMA * ((rows[1][c][x] + DARK) / (rows[0][c][x] + DARK)).log2());
        }
    }

    // Then where the edited picture has it, with pixels of about the same size.
    let [a, b, c, d, e, f] = edits.place;
    let size = |x: f32, y: f32, most: u32| ((x * w as f32).hypot(y * h as f32).round() as u32).clamp(1, most.clamp(1, 4096));
    let (new_width, new_height) = (size(a, d, width), size(b, e, height));
    let data = |at: usize| gains[at];
    let gains = Field { width: w, height: h, data: &data };
    let mut placed = Vec::with_capacity(new_width as usize * new_height as usize);
    for y in 0..new_height {
        for x in 0..new_width {
            let (u, v) = ((x as f32 + 0.5) / new_width as f32, (y as f32 + 0.5) / new_height as f32);
            placed.push(gains.at(a * u + b * v + c, d * u + e * v + f));
        }
    }
    let (min, max) = placed.iter().flatten().fold((0f32, 0f32), |(min, max), &v| (min.min(v), max.max(v)));
    // Less than this is not seen.
    if !(max > 0.02 && max < 16.0 && min > -16.0) {
        return None;
    }
    let step = 255.0 / (max - min);
    let info = GainInfo {
        min: [min; 3],
        max: [max; 3],
        gamma: [1.0; 3],
        // The file has room for one channel.
        offset_sdr: [info.offset_sdr[1]; 3],
        offset_hdr: [info.offset_hdr[1]; 3],
        ..*info
    };
    let rgb = placed.iter().flatten().map(|v| ((v - min) * step + 0.5) as u8).collect();
    Some(GainMap { width: new_width as usize, height: new_height as usize, rgb, info: info.checked()? })
}

// ---------------------------------------------------------------- Ultra HDR

const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ISO: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";

fn segment(marker: u8, name: &[u8], data: &[u8]) -> Vec<u8> {
    let size = (name.len() + data.len() + 2) as u16;
    [&[0xFF, marker][..], &size.to_be_bytes(), name, data].concat()
}

fn xmp(attributes: &str, inside: &str) -> Vec<u8> {
    let packet = format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
         <rdf:Description rdf:about=\"\" xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\" hdrgm:Version=\"1.0\"{attributes}>\
         {inside}</rdf:Description></rdf:RDF></x:xmpmeta>"
    );
    segment(0xE1, XMP, packet.as_bytes())
}

/// Two JPEG files after each other: the photo names the other one in a directory
/// (Ultra HDR 1.1) and in a Multi-Picture index (CIPA DC-007), and that has the
/// numbers for its gains both as Ultra HDR and as ISO 21496-1 want them.
fn ultra_hdr(photo: &[u8], map: &GainMap) -> Vec<u8> {
    let info = &map.info;
    let numbers = format!(
        " hdrgm:GainMapMin=\"{}\" hdrgm:GainMapMax=\"{}\" hdrgm:Gamma=\"1\" hdrgm:OffsetSDR=\"{}\" \
         hdrgm:OffsetHDR=\"{}\" hdrgm:HDRCapacityMin=\"{}\" hdrgm:HDRCapacityMax=\"{}\" hdrgm:BaseRenditionIsHDR=\"False\"",
        info.min[0], info.max[0], info.offset_sdr[0], info.offset_hdr[0], info.capacity_min, info.capacity_max,
    );
    // One channel, in the colour space of the photo.
    let mut iso = vec![0, 0, 0, 0, 0x40];
    for v in [info.capacity_min, info.capacity_max, info.min[0], info.max[0], 1.0, info.offset_sdr[0], info.offset_hdr[0]] {
        const ONE: f32 = (1 << 20) as f32;
        iso.extend(((v * ONE).round() as i32).to_be_bytes());
        iso.extend((ONE as u32).to_be_bytes());
    }
    let rgba: Vec<u8> = map.rgb.chunks_exact(3).flat_map(|px| [px[0], px[1], px[2], 255]).collect();
    let coded = oc_image::encode_jpeg_rgba(map.width, map.height, &rgba, MAP_QUALITY);
    let coded = [JPEG, &xmp(&numbers, ""), &segment(0xE2, ISO, &iso), &coded[2..]].concat();

    let directory = xmp(
        " xmlns:Container=\"http://ns.google.com/photos/1.0/container/\" xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\"",
        &format!(
            "<Container:Directory><rdf:Seq>\
             <rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"Primary\" Item:Mime=\"image/jpeg\"/></rdf:li>\
             <rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"{}\"/></rdf:li>\
             </rdf:Seq></Container:Directory>",
            coded.len()
        ),
    );
    let head = [JPEG, &directory, &segment(0xE2, ISO, &[0; 4])].concat();
    let index = |photo_size: usize, distance: usize| {
        let mut index = b"MM\0*\0\0\0\x08\0\x03".to_vec();
        // Version, number of pictures, and the list of them after this directory.
        index.extend(b"\xB0\0\0\x07\0\0\0\x040100");
        index.extend(b"\xB0\x01\0\x04\0\0\0\x01\0\0\0\x02");
        index.extend(b"\xB0\x02\0\x07\0\0\0\x20\0\0\0\x32\0\0\0\0");
        for (kind, size, at) in [(0x0003_0000u32, photo_size, 0), (0, coded.len(), distance)] {
            index.extend(kind.to_be_bytes());
            index.extend((size as u32).to_be_bytes());
            index.extend((at as u32).to_be_bytes());
            index.extend([0; 4]);
        }
        segment(0xE2, b"MPF\0", &index)
    };
    let photo_size = head.len() + index(0, 0).len() + photo.len() - 2;
    // Counted from the byte order mark, so that more segments before do not matter.
    let index = index(photo_size, photo_size - head.len() - 8);
    [&head, &index[..], &photo[2..], &coded].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFSET: f32 = 1.0 / 64.0;
    const SAME: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    fn edits(look: RenderConfig, place: [f32; 6]) -> Edits {
        Edits { look, place, orientation: 1 }
    }

    /// 64 x 32 pixels, brighter to the right, of which the right half is up to four
    /// times as bright on an HDR screen.
    fn original() -> Vec<u8> {
        let rgba: Vec<u8> = (0..64 * 32).flat_map(|i| [(i % 64 * 4) as u8, (i % 64 * 3) as u8, 60, 255]).collect();
        let photo = oc_image::encode_jpeg_rgba(64, 32, &rgba, 95);
        let rgb = (0..64 * 32).flat_map(|i| [if i % 64 < 32 { 0 } else { 255u8 }; 3]).collect();
        let info = GainInfo { offset_sdr: [OFFSET; 3], offset_hdr: [OFFSET; 3], ..GainInfo::uniform(2.0) };
        ultra_hdr(&photo, &GainMap { width: 64, height: 32, rgb, info })
    }

    fn gain(map: &GainMap, x: usize, y: usize) -> f32 {
        map.info.gain(1, map.rgb[(y * map.width + x) * 3 + 1])
    }

    #[test]
    fn a_photo_and_its_map_come_back() {
        let file = original();
        let map = gainmap::of_jpeg(&file).unwrap();
        assert_eq!((map.width, map.height, map.info.capacity_max), (64, 32, 2.0));
        assert!((gain(&map, 5, 5) - 1.0).abs() < 0.03 && (gain(&map, 60, 5) - 4.0).abs() < 0.1);
        // By each of the two lists alone, and with something new at the start.
        let without = |name: &[u8]| {
            let mut file = file.clone();
            let at = file.windows(name.len()).position(|w| w == name).unwrap();
            file[at] = b'?';
            file.splice(2..2, segment(0xE1, b"Exif\0\0", &[0; 300]));
            gainmap::of_jpeg(&file).unwrap()
        };
        assert_eq!(without(b"MPF\0"), map);
        assert_eq!(without(b"http://ns.adobe.com/xap"), map);
        assert_eq!(oc_image::jpeg::decode(&file).unwrap().width, 64);
    }

    #[test]
    fn cuts_and_turns_move_the_map_with_the_picture() {
        let file = original();
        let map = |place, w, h| edited_map(&file, &edits(RenderConfig::default(), place), w, h);
        let whole = map(SAME, 64, 32).unwrap();
        assert_eq!((whole.width, whole.height), (64, 32));
        assert!((gain(&whole, 10, 9) - 1.0).abs() < 0.05 && (gain(&whole, 50, 9) - 4.0).abs() < 0.2);
        // The bright half is below after a turn to the right.
        let turned = map([0.0, 1.0, 0.0, -1.0, 0.0, 1.0], 32, 64).unwrap();
        assert_eq!((turned.width, turned.height), (32, 64));
        assert!((gain(&turned, 9, 10) - 1.0).abs() < 0.05 && (gain(&turned, 9, 50) - 4.0).abs() < 0.2);
        let mirrored = map([-1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 64, 32).unwrap();
        assert!((gain(&mirrored, 10, 9) - 4.0).abs() < 0.2);
        // Of the dark half there is nothing to say.
        assert_eq!(map([0.45, 0.0, 0.0, 0.0, 1.0, 0.0], 28, 32), None);
        let bright = map([0.5, 0.0, 0.5, 0.0, 0.5, 0.25], 32, 16).unwrap();
        assert_eq!((bright.width, bright.height), (32, 16));
        assert!((gain(&bright, 12, 9) - 4.0).abs() < 0.2);
    }

    #[test]
    fn pixels_that_are_not_upright_are_turned_first() {
        let file = original();
        // Where the bright half is in the upright picture.
        for (orientation, size, [x, y]) in [(3, (64, 32), [10, 9]), (6, (32, 64), [9, 50]), (8, (32, 64), [9, 10]), (5, (32, 64), [9, 50])] {
            let edits = Edits { orientation, ..edits(RenderConfig::default(), SAME) };
            let map = edited_map(&file, &edits, size.0, size.1).unwrap();
            assert_eq!((map.width, map.height), (size.0 as usize, size.1 as usize), "{orientation}");
            assert!((gain(&map, x, y) - 4.0).abs() < 0.2, "{orientation}");
        }
    }

    #[test]
    fn adjustments_are_for_the_light_above_white_too() {
        let file = original();
        let with = |change: &dyn Fn(&mut RenderConfig)| {
            let mut look = RenderConfig::default();
            change(&mut look);
            edited_map(&file, &edits(look, SAME), 64, 32)
        };
        // Half of the light: the picture and what is above it get darker alike.
        let darker = with(&|look| look.adjustments[0] = -0.5).unwrap();
        assert!((gain(&darker, 60, 9) - 4.0).abs() < 0.2, "{}", gain(&darker, 60, 9));
        // More light than SDR can show goes to HDR, and the peak stays.
        let brighter = with(&|look| look.adjustments[0] = 2.0).unwrap();
        assert!(brighter.info.capacity_max == 2.0 && brighter.info.max[0] < 2.1, "{:?}", brighter.info);
        assert!((1.6..2.0).contains(&gain(&brighter, 28, 9)), "{}", gain(&brighter, 28, 9));
        // Grey stays grey in HDR.
        let grey = with(&|look| look.filter = 4).unwrap();
        assert!(grey.rgb.chunks_exact(3).all(|px| px.iter().all(|&v| v.abs_diff(px[0]) <= 1)));
        // A vignette has its place in the original.
        let vignette = with(&|look| look.adjustments[12] = 1.0).unwrap();
        assert!(gain(&vignette, 60, 16) > 3.0);
    }

    #[test]
    fn a_whole_edit() {
        let file = original();
        let rgba = [200u8, 100, 50, 255].repeat(32 * 32);
        let mut config = vec![0u8; crate::video_edit::CONFIG_LEN];
        config[0] = 1;
        config[96..].copy_from_slice(&1f32.to_be_bytes());
        for v in [0.5f32, 0.0, 0.5, 0.0, 1.0, 0.0] {
            config.extend(v.to_be_bytes());
        }
        config.push(1);
        let parsed = Edits::parse(&config).unwrap();
        let saved = encode(&file, &parsed, 32, 32, &rgba, 95).unwrap();
        let map = gainmap::of_jpeg(&saved).unwrap();
        assert_eq!((map.width, map.height), (32, 32));
        let decoded = crate::decode_image_hdr(&saved, 0).unwrap();
        assert!(decoded.rgba[0].abs_diff(200) < 4 && decoded.gain_map.is_some());
        // An SDR original gives an SDR photo.
        let plain = encode(&oc_image::encode_jpeg_rgba(32, 32, &rgba, 90), &parsed, 32, 32, &rgba, 95).unwrap();
        assert_eq!(plain, oc_image::encode_jpeg_rgba(32, 32, &rgba, 95));
        assert!(Edits::parse(&config[..100]).is_err());
        config[100..104].copy_from_slice(&f32::NAN.to_be_bytes());
        assert!(Edits::parse(&config).is_err());
    }

    #[test]
    fn damaged_originals_give_a_photo_all_the_same() {
        let file = original();
        let rgba = [200u8, 100, 50, 255].repeat(16);
        let mut state = 1u64;
        let mut random = move |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        for _ in 0..1500 {
            let mut bad = file.clone();
            for _ in 0..1 + random(6) {
                let at = random(bad.len());
                bad[at] = random(256) as u8;
            }
            bad.truncate(file.len() - random(3) * random(file.len()) / 2);
            let place = std::array::from_fn(|_| random(400) as f32 / 100.0 - 2.0);
            let edits = Edits { orientation: random(10) as u8, ..edits(RenderConfig { filter: random(10) as u32, ..Default::default() }, place) };
            let saved = encode(&bad, &edits, 4, 4, &rgba, 95).unwrap();
            assert!(oc_image::jpeg::decode(&saved).is_ok());
        }
    }
}
