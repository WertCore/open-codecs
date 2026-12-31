//! Finds the short video that belongs to a motion photo.
//!
//! - A JPEG has it after its end. The XMP packet says where: with a directory of
//!   the parts of the file (`Container:Directory`, Motion Photo format 1.0) or
//!   with the distance from the end (`MicroVideoOffset`, before that).
//! - A HEIC or AVIF file has it in a box of its own at the top level (`mpvd`).
//! - Some phones append a trailer instead, with a directory at its end (`SEFT`).
//!
//! All numbers come from the file and may be wrong, as when an editor kept the
//! XMP packet and dropped the video. What they point to must look like a video.

use std::io::{self, Read, Seek, SeekFrom};

/// Where the video is in the file of the photo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MotionVideo {
    pub offset: u64,
    pub len: u64,
    /// Time of the photo in the video in microseconds, if the file says so.
    pub still_us: Option<i64>,
}

/// More is not searched for the XMP packet; it is among the first segments.
const MAX_HEAD: u64 = 1 << 20;
/// Entries of directories and boxes that are looked at.
const MAX_ENTRIES: usize = 64;

/// The video in a photo, or `None` for a photo without one.
pub fn find(file: &mut (impl Read + Seek)) -> io::Result<Option<MotionVideo>> {
    let len = file.seek(SeekFrom::End(0))?;
    let head = read_up_to(file, 0, 12)?;
    if head.starts_with(&[0xFF, 0xD8]) {
        let xmp = jpeg_xmp(file, len)?.unwrap_or_default();
        if let Some(video) = from_xmp(file, len, &xmp)? {
            return Ok(Some(video));
        }
    } else if head.get(4..8) == Some(b"ftyp") {
        if let Some((offset, size)) = top_level_box(file, len, b"mpvd")? {
            if let Some(len) = video_len(file, offset, offset + size)? {
                return Ok(Some(MotionVideo { offset, len, still_us: None }));
            }
        }
    } else {
        return Ok(None);
    }
    from_trailer(file, len)
}

fn read_up_to(file: &mut (impl Read + Seek), offset: u64, len: u64) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::new();
    file.take(len).read_to_end(&mut out)?;
    Ok(out)
}

/// The size and the header size of the box at `offset`, which must end by `end`.
fn box_at(file: &mut (impl Read + Seek), offset: u64, end: u64) -> io::Result<Option<([u8; 4], u64, u64)>> {
    if offset >= end {
        return Ok(None);
    }
    let head = read_up_to(file, offset, 16)?;
    if head.len() < 8 {
        return Ok(None);
    }
    let kind = [head[4], head[5], head[6], head[7]];
    let (size, header) = match u32::from_be_bytes([head[0], head[1], head[2], head[3]]) {
        0 => (end - offset, 8),
        1 if head.len() == 16 => (u64::from_be_bytes(head[8..16].try_into().unwrap()), 16),
        size => (size as u64, 8),
    };
    let fits = size >= header && size <= end - offset;
    Ok(fits.then_some((kind, size, header)))
}

fn top_level_box(file: &mut (impl Read + Seek), end: u64, wanted: &[u8; 4]) -> io::Result<Option<(u64, u64)>> {
    let mut at = 0;
    for _ in 0..MAX_ENTRIES {
        match box_at(file, at, end)? {
            Some((kind, size, header)) if &kind == wanted => return Ok(Some((at + header, size - header))),
            Some((_, size, _)) => at += size,
            None => break,
        }
    }
    Ok(None)
}

/// The length of the MP4 or QuickTime file at `offset`, up to `end`: whole boxes
/// with an index among them.
fn video_len(file: &mut (impl Read + Seek), offset: u64, end: u64) -> io::Result<Option<u64>> {
    let (mut at, mut index) = (offset, false);
    for number in 0..MAX_ENTRIES {
        let Some((kind, size, _)) = box_at(file, at, end)? else { break };
        if number == 0 && &kind != b"ftyp" || !kind.iter().all(|b| (0x20..0x7F).contains(b)) {
            break;
        }
        index |= &kind == b"moov";
        at += size;
    }
    Ok(index.then_some(at - offset))
}

/// The XMP packet of a JPEG file.
pub(crate) fn jpeg_xmp(file: &mut (impl Read + Seek), len: u64) -> io::Result<Option<Vec<u8>>> {
    const SIGNATURE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
    let mut at = 2;
    while at + 4 <= len.min(MAX_HEAD) {
        let head = read_up_to(file, at, 4)?;
        let [0xFF, marker, high, low] = head[..] else { break };
        let size = u16::from_be_bytes([high, low]) as u64;
        match marker {
            0xFF => {
                at += 1;
                continue;
            }
            // The coded picture follows.
            0xDA | 0xD9 => break,
            0xE1 if size as usize > SIGNATURE.len() + 2 => {
                let data = read_up_to(file, at + 4, size - 2)?;
                if data.starts_with(SIGNATURE) {
                    return Ok(Some(data[SIGNATURE.len()..].to_vec()));
                }
            }
            _ => {}
        }
        if size < 2 {
            break;
        }
        at += 2 + size;
    }
    Ok(None)
}

fn from_xmp(file: &mut (impl Read + Seek), len: u64, xmp: &[u8]) -> io::Result<Option<MotionVideo>> {
    let xmp = String::from_utf8_lossy(xmp);
    let packet = Xmp::parse(&xmp);
    let number = |name: &str| packet.value(name).and_then(|v| v.trim().parse::<i64>().ok());
    if number("MotionPhoto") == Some(1) {
        // The parts are in the order of the file, and the last ends with it.
        let parts = packet.container();
        let mut end = len;
        for part in parts.iter().skip(1).rev() {
            let Some(part_end) = end.checked_sub(part.padding) else { break };
            let Some(start) = part_end.checked_sub(part.length) else { break };
            if part.semantic == "MotionPhoto" || part.mime.starts_with("video/") {
                if let Some(len) = video_len(file, start, part_end)? {
                    let still_us = number("MotionPhotoPresentationTimestampUs").filter(|&us| us >= 0);
                    return Ok(Some(MotionVideo { offset: start, len, still_us }));
                }
            }
            end = start;
        }
    }
    if number("MicroVideo") == Some(1) {
        let start = number("MicroVideoOffset").and_then(|v| u64::try_from(v).ok()).and_then(|v| len.checked_sub(v));
        if let Some(start) = start {
            if let Some(len) = video_len(file, start, len)? {
                let still_us = number("MicroVideoPresentationTimestampUs").filter(|&us| us >= 0);
                return Ok(Some(MotionVideo { offset: start, len, still_us }));
            }
        }
    }
    Ok(None)
}

/// `[data..] "SEFH" version count {pad:16 kind:16 back:32 size:32}* length "SEFT"`,
/// little-endian; `back` is the distance from `SEFH` to the data of an entry.
fn from_trailer(file: &mut (impl Read + Seek), len: u64) -> io::Result<Option<MotionVideo>> {
    const NAME: &[u8] = b"MotionPhoto_Data";
    let Some(tail_at) = len.checked_sub(8) else { return Ok(None) };
    let tail = read_up_to(file, tail_at, 8)?;
    if tail.get(4..) != Some(b"SEFT") {
        return Ok(None);
    }
    let word = |data: &[u8], at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let size = word(&tail, 0).unwrap_or(0) as u64;
    let Some(directory_at) = tail_at.checked_sub(size) else { return Ok(None) };
    let directory = read_up_to(file, directory_at, size.min(12 + 12 * MAX_ENTRIES as u64))?;
    if !directory.starts_with(b"SEFH") {
        return Ok(None);
    }
    let count = word(&directory, 8).unwrap_or(0) as usize;
    for entry in directory.get(12..).unwrap_or_default().chunks_exact(12).take(count.min(MAX_ENTRIES)) {
        let (back, size) = (word(entry, 4).unwrap_or(0) as u64, word(entry, 8).unwrap_or(0) as u64);
        let Some(start) = directory_at.checked_sub(back) else { continue };
        let end = (start + size).min(directory_at);
        // Each entry starts with its kind and its name.
        let head = read_up_to(file, start, 64)?;
        let name = word(&head, 4).unwrap_or(0) as usize;
        if head.get(8..).and_then(|rest| rest.get(..name)) == Some(NAME) {
            let offset = start + 8 + name as u64;
            if let Some(len) = video_len(file, offset, end)? {
                return Ok(Some(MotionVideo { offset, len, still_us: None }));
            }
        }
    }
    Ok(None)
}

/// The properties of an XMP packet in the order of the file. It is enough for
/// packets that cameras write; it is no XML parser.
pub(crate) struct Xmp<'a> {
    /// Name without its prefix, and value, or `None` for the start of an element.
    properties: Vec<(&'a str, Option<&'a str>)>,
}

/// A part of a file, from `Container:Directory`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Part<'a> {
    pub mime: &'a str,
    pub semantic: &'a str,
    pub length: u64,
    pub padding: u64,
}

impl<'a> Xmp<'a> {
    pub fn parse(text: &'a str) -> Xmp<'a> {
        let local = |name: &'a str| name.rsplit(':').next().unwrap_or(name);
        let mut properties = Vec::new();
        let mut rest = text;
        while let Some(at) = rest.find('<') {
            rest = &rest[at + 1..];
            let Some(end) = tag_end(rest) else { break };
            let (tag, after) = (&rest[..end], &rest[end + 1..]);
            rest = after;
            if tag.starts_with(['/', '?', '!']) {
                continue;
            }
            let tag = tag.trim_end_matches('/');
            let name_end = tag.find(char::is_whitespace).unwrap_or(tag.len());
            let name = local(&tag[..name_end]);
            properties.push((name, None));
            let mut attributes = &tag[name_end..];
            while let Some(equals) = attributes.find('=') {
                let key = local(attributes[..equals].trim());
                let value = attributes[equals + 1..].trim_start();
                let Some(quote) = value.chars().next().filter(|c| matches!(c, '"' | '\'')) else { break };
                let Some(close) = value[1..].find(quote) else { break };
                properties.push((key, Some(&value[1..1 + close])));
                attributes = &value[close + 2..];
            }
            // Text up to the next tag is the value of the element.
            let content = after[..after.find('<').unwrap_or(0)].trim();
            if !content.is_empty() {
                properties.push((name, Some(content)));
            }
        }
        Xmp { properties }
    }

    pub fn value(&self, name: &str) -> Option<&'a str> {
        self.properties.iter().find_map(|&(key, value)| value.filter(|_| key == name))
    }

    /// The numbers of a property, which can be a list of up to three.
    pub fn numbers(&self, name: &str) -> Vec<f32> {
        let Some(at) = self.properties.iter().position(|&(key, _)| key == name) else { return Vec::new() };
        if let Some(value) = self.value(name) {
            return value.trim().parse().ok().into_iter().collect();
        }
        self.properties[at + 1..]
            .iter()
            .take_while(|(key, _)| matches!(*key, "Seq" | "li"))
            .filter_map(|(_, value)| value.and_then(|v| v.trim().parse().ok()))
            .take(3)
            .collect()
    }

    /// The parts of the file, the photo itself first.
    pub fn container(&self) -> Vec<Part<'a>> {
        let mut parts: Vec<Part> = Vec::new();
        for &(name, value) in &self.properties {
            let number = || value.and_then(|v| v.trim().parse().ok()).unwrap_or(0);
            if name == "Item" && value.is_none() && parts.len() < MAX_ENTRIES {
                parts.push(Part::default());
            }
            match (name, value, parts.last_mut()) {
                ("Mime", Some(value), Some(part)) => part.mime = value,
                ("Semantic", Some(value), Some(part)) => part.semantic = value,
                ("Length", Some(_), Some(part)) => part.length = number(),
                ("Padding", Some(_), Some(part)) => part.padding = number(),
                _ => {}
            }
        }
        parts
    }
}

/// The end of a tag; `>` can be in the value of an attribute.
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    text.bytes().position(|b| {
        match (quote, b) {
            (None, b'"' | b'\'') => quote = Some(b),
            (Some(q), b) if q == b => quote = None,
            (None, b'>') => return true,
            _ => {}
        }
        false
    })
}

/// The identifier that an iPhone gives to a Live Photo, from its photo or its
/// video, which are two files with the same one.
pub fn live_photo_id(file: &mut (impl Read + Seek)) -> io::Result<Option<String>> {
    let len = file.seek(SeekFrom::End(0))?;
    match top_level_box(file, len, b"moov")? {
        Some((offset, size)) => Ok(quicktime_id(&read_up_to(file, offset, size.min(MAX_HEAD * 16))?)),
        None => Ok(maker_note_id(&read_up_to(file, 0, MAX_HEAD)?)),
    }
}

fn child<'a>(data: &'a [u8], wanted: &[u8; 4]) -> Option<&'a [u8]> {
    children(data).find(|(kind, _)| kind == wanted).map(|(_, payload)| payload)
}

fn children(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(data.get(..4)?.try_into().ok()?) as usize;
        let kind = data.get(4..8)?.try_into().ok()?;
        let payload = data.get(8..size)?;
        data = &data[size..];
        Some((kind, payload))
    })
}

/// `moov/meta/{keys, ilst}`: a list of names, and values by their number.
fn quicktime_id(moov: &[u8]) -> Option<String> {
    let meta = child(moov, b"meta")?;
    // An ISO file has a version here, a QuickTime file does not.
    let meta = if child(meta, b"keys").is_some() { meta } else { meta.get(4..)? };
    let keys = child(meta, b"keys")?.get(8..)?;
    let number = children(keys).position(|(_, name)| name == b"com.apple.quicktime.content.identifier")? as u32 + 1;
    let (_, item) = children(child(meta, b"ilst")?).find(|(kind, _)| *kind == number.to_be_bytes())?;
    let text = child(item, b"data")?.get(8..)?;
    Some(String::from_utf8_lossy(text).into_owned())
}

/// Entry 17 of the maker note in the EXIF data.
fn maker_note_id(head: &[u8]) -> Option<String> {
    const SIGNATURE: &[u8] = b"Apple iOS\0\0\x01MM";
    let at = head.windows(SIGNATURE.len()).position(|w| w == SIGNATURE)?;
    let note = &head[at..];
    let count = u16::from_be_bytes(note.get(14..16)?.try_into().ok()?) as usize;
    let entry = note.get(16..)?.chunks_exact(12).take(count).find(|e| e[..4] == [0, 17, 0, 2])?;
    let size = u32::from_be_bytes(entry[4..8].try_into().ok()?) as usize;
    let offset = u32::from_be_bytes(entry[8..12].try_into().ok()?) as usize;
    let text = note.get(offset..offset.checked_add(size.min(256))?)?;
    let text = text.split(|&b| b == 0).next()?;
    Some(String::from_utf8_lossy(text).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const VIDEO: &[u8] = include_bytes!("../tests/fixtures/av.mp4");

    fn jpeg(xmp: &str) -> Vec<u8> {
        let mut packet = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
        packet.extend(xmp.as_bytes());
        let mut out = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 4, 1, 2, 0xFF, 0xE1];
        out.extend((packet.len() as u16 + 2).to_be_bytes());
        out.extend(packet);
        out.extend([0xFF, 0xDA, 0, 2, 1, 2, 3, 0xFF, 0xD9]);
        out
    }

    fn found(file: &[u8]) -> Option<MotionVideo> {
        find(&mut Cursor::new(file)).unwrap()
    }

    fn with_directory(gain_map: usize) -> Vec<u8> {
        let xmp = format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description rdf:about="" note="a > b"
            GCamera:MotionPhoto="1" GCamera:MotionPhotoVersion="1"
            GCamera:MotionPhotoPresentationTimestampUs="1500000">
            <Container:Directory><rdf:Seq>
            <rdf:li rdf:parseType="Resource"><Container:Item Item:Mime="image/jpeg" Item:Semantic="Primary" Item:Length="0" Item:Padding="0"/></rdf:li>
            <rdf:li rdf:parseType="Resource"><Container:Item Item:Mime="image/jpeg" Item:Semantic="GainMap" Item:Length="{gain_map}"/></rdf:li>
            <rdf:li rdf:parseType="Resource"><Container:Item Item:Mime="video/mp4" Item:Semantic="MotionPhoto" Item:Length="{}" Item:Padding="0"/></rdf:li>
            </rdf:Seq></Container:Directory></rdf:Description></rdf:RDF></x:xmpmeta>"#,
            VIDEO.len()
        );
        let mut file = jpeg(&xmp);
        file.extend(vec![7; gain_map]);
        file.extend(VIDEO);
        file
    }

    #[test]
    fn a_directory_of_parts() {
        let file = with_directory(50);
        let video = found(&file).unwrap();
        assert_eq!((video.offset, video.len), ((file.len() - VIDEO.len()) as u64, VIDEO.len() as u64));
        assert_eq!(video.still_us, Some(1_500_000));
        // The packet stayed, the video is gone.
        assert_eq!(found(&file[..file.len() - VIDEO.len()]), None);
    }

    #[test]
    fn a_directory_of_elements() {
        let xmp = "<rdf:Description><Camera:MotionPhoto>1</Camera:MotionPhoto><Container:Directory><rdf:Seq>\
            <rdf:li rdf:parseType='Resource'><Container:Item rdf:parseType='Resource'><Item:Mime>image/jpeg</Item:Mime>\
            <Item:Semantic>Primary</Item:Semantic></Container:Item></rdf:li>\
            <rdf:li rdf:parseType='Resource'><Container:Item rdf:parseType='Resource'><Item:Mime>video/mp4</Item:Mime>\
            <Item:Semantic>MotionPhoto</Item:Semantic><Item:Length>LEN</Item:Length></Container:Item></rdf:li>\
            </rdf:Seq></Container:Directory></rdf:Description>"
            .replace("LEN", &VIDEO.len().to_string());
        let mut file = jpeg(&xmp);
        let offset = file.len() as u64;
        file.extend(VIDEO);
        assert_eq!(found(&file), Some(MotionVideo { offset, len: VIDEO.len() as u64, still_us: None }));
    }

    #[test]
    fn a_distance_from_the_end() {
        let xmp = format!(
            r#"<rdf:Description GCamera:MicroVideo="1" GCamera:MicroVideoOffset="{}" GCamera:MicroVideoPresentationTimestampUs="-1"/>"#,
            VIDEO.len()
        );
        let mut file = jpeg(&xmp);
        file.extend(VIDEO);
        assert_eq!(found(&file).unwrap().still_us, None);
        let wrong = xmp.replace("Offset=\"", "Offset=\"9999999999");
        assert_eq!(found(&[jpeg(&wrong), VIDEO.to_vec()].concat()), None);
    }

    #[test]
    fn a_box_in_heic() {
        let mut file = vec![0, 0, 0, 16];
        file.extend(b"ftypheic\0\0\0\0");
        file.extend([0, 0, 0, 12]);
        file.extend(b"mdat1234");
        assert_eq!(found(&file), None);
        file.extend((VIDEO.len() as u32 + 8).to_be_bytes());
        file.extend(b"mpvd");
        let offset = file.len() as u64;
        file.extend(VIDEO);
        assert_eq!(found(&file), Some(MotionVideo { offset, len: VIDEO.len() as u64, still_us: None }));
    }

    #[test]
    fn a_trailer() {
        let mut file = jpeg("");
        let start = file.len();
        file.extend([0, 0, 0x30, 0x0A]);
        file.extend(16u32.to_le_bytes());
        file.extend(b"MotionPhoto_Data");
        let offset = file.len() as u64;
        file.extend(VIDEO);
        let directory = file.len();
        file.extend(b"SEFH");
        file.extend(106u32.to_le_bytes());
        file.extend(1u32.to_le_bytes());
        file.extend([0, 0, 0x30, 0x0A]);
        file.extend(((directory - start) as u32).to_le_bytes());
        file.extend(((directory - start) as u32).to_le_bytes());
        let size = (file.len() - directory) as u32;
        file.extend(size.to_le_bytes());
        file.extend(b"SEFT");
        assert_eq!(found(&file), Some(MotionVideo { offset, len: VIDEO.len() as u64, still_us: None }));
    }

    #[test]
    fn identifiers_of_live_photos() {
        fn boxed(kind: &[u8], payload: &[u8]) -> Vec<u8> {
            [&(payload.len() as u32 + 8).to_be_bytes()[..], kind, payload].concat()
        }
        let keys = [
            &[0, 0, 0, 0, 0, 0, 0, 2][..],
            &boxed(b"mdta", b"com.apple.quicktime.make"),
            &boxed(b"mdta", b"com.apple.quicktime.content.identifier"),
        ]
        .concat();
        let data = |text: &[u8]| boxed(b"data", &[&[0, 0, 0, 1, 0, 0, 0, 0], text].concat());
        let values = [boxed(&[0, 0, 0, 1], &data(b"Apple")), boxed(&[0, 0, 0, 2], &data(b"ABC-1"))].concat();
        let meta = [boxed(b"keys", &keys), boxed(b"ilst", &values)].concat();
        let movie = [boxed(b"ftyp", b"qt  "), boxed(b"moov", &boxed(b"meta", &meta))].concat();
        assert_eq!(live_photo_id(&mut Cursor::new(movie)).unwrap().as_deref(), Some("ABC-1"));

        let mut photo = b"\xFF\xD8 something Apple iOS\0\0\x01MM\0\x02".to_vec();
        photo.extend([0, 1, 0, 9, 0, 0, 0, 1, 0, 0, 0, 14]);
        photo.extend([0, 17, 0, 2, 0, 0, 0, 6, 0, 0, 0, 44]);
        photo.extend([0; 4]);
        photo.extend(b"ABC-1\0");
        assert_eq!(live_photo_id(&mut Cursor::new(photo)).unwrap().as_deref(), Some("ABC-1"));
        assert_eq!(live_photo_id(&mut Cursor::new(VIDEO)).unwrap(), None);
    }

    #[test]
    fn lists_of_numbers() {
        let xmp = Xmp::parse(
            "<rdf:Description hdrgm:GainMapMin='0.5' hdrgm:Gamma=\"1\"><hdrgm:GainMapMax><rdf:Seq>\
             <rdf:li>1</rdf:li><rdf:li>2.5</rdf:li><rdf:li>3</rdf:li></rdf:Seq></hdrgm:GainMapMax>\
             <hdrgm:OffsetSDR>0.1</hdrgm:OffsetSDR></rdf:Description>",
        );
        assert_eq!(xmp.numbers("GainMapMin"), [0.5]);
        assert_eq!(xmp.numbers("GainMapMax"), [1.0, 2.5, 3.0]);
        assert_eq!(xmp.numbers("OffsetSDR"), [0.1]);
        assert!(xmp.numbers("OffsetHDR").is_empty());
    }

    #[test]
    fn damaged_files_are_no_motion_photos_or_have_a_video_inside() {
        let good = with_directory(9);
        let head = good.len() - VIDEO.len() + 64;
        let mut state = 1u64;
        let mut random = move |below: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        for _ in 0..3000 {
            let mut file = good.clone();
            for _ in 0..1 + random(4) {
                let at = random(head);
                file[at] = b"0123456789<>=\"/\xFF\0:"[random(18)];
            }
            file.truncate(good.len() - random(3) * random(good.len()) / 2);
            if let Some(video) = found(&file) {
                assert!(video.offset + video.len <= file.len() as u64);
            }
            let _ = live_photo_id(&mut Cursor::new(&file));
        }
    }
}
