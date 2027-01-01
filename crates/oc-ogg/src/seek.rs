use std::io::{self, Read, Seek, SeekFrom};

use crate::{Page, LARGEST_PAGE};

/// What is read at once: any page that starts in the first half is whole in it.
const WINDOW: usize = 2 * LARGEST_PAGE;

/// The first page of stream `serial` that starts in `from..to` and has a position,
/// or the first one with or without if `any`. Returns where it starts, and the
/// position.
fn find<R: Read + Seek>(
    source: &mut R,
    serial: u32,
    mut from: u64,
    to: u64,
    any: bool,
) -> io::Result<Option<(u64, i64)>> {
    let mut window = Vec::new();
    while from < to {
        window.clear();
        source.seek(SeekFrom::Start(from))?;
        source.take(WINDOW as u64).read_to_end(&mut window)?;
        let all = window.len() < WINDOW;
        let mut at = 0;
        while at < window.len() && (all || at <= WINDOW - LARGEST_PAGE) {
            if from + at as u64 >= to {
                return Ok(None);
            }
            match Page::parse(&window[at..]) {
                Ok((page, size)) => {
                    if page.serial == serial && (any || page.granulepos >= 0) {
                        return Ok(Some((from + at as u64, page.granulepos)));
                    }
                    at += size;
                }
                Err(_) => {
                    let next = window[at + 1..].iter().position(|&byte| byte == b'O');
                    at = next.map_or(window.len(), |next| at + 1 + next);
                }
            }
        }
        if all {
            break;
        }
        from += at as u64;
    }
    Ok(None)
}

/// Where to start reading to get the packets of stream `serial` that come after
/// position `target`: the last page with a position up to that, or the first page
/// of the stream if none has one. The packets that follow there before the target
/// are to be dropped by the caller, and so is the end of one that began on a page
/// before.
///
/// The source is somewhere else afterwards. This takes few reads if the positions go
/// up, and ends in any case.
pub fn seek<R: Read + Seek>(source: &mut R, serial: u32, target: i64) -> io::Result<u64> {
    let length = source.seek(SeekFrom::End(0))?;
    let first = find(source, serial, 0, length, true)?;
    let mut low = first.map_or(0, |(offset, _)| offset);
    let mut high = length;
    while high.saturating_sub(low) > WINDOW as u64 {
        let middle = low + (high - low) / 2;
        match find(source, serial, middle, high, false)? {
            Some((offset, position)) if position <= target => low = offset,
            _ => high = middle,
        }
    }
    let mut next = low + 1;
    while let Some((offset, position)) = find(source, serial, next, high, false)? {
        if position > target {
            break;
        }
        low = offset;
        next = offset + 1;
    }
    Ok(low)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn page(serial: u32, sequence: u32, granulepos: i64, size: usize) -> Vec<u8> {
        let segments = [&vec![255; size / 255][..], &[(size % 255) as u8]].concat();
        Page {
            continued: false,
            bos: sequence == 0,
            eos: false,
            granulepos,
            serial,
            sequence,
            segments: &segments,
            // Full of what could be the start of a page.
            data: &b"OggS".repeat(size / 4 + 1)[..size],
        }
        .to_bytes()
    }

    #[test]
    fn finds_the_page_before_a_position() {
        for size in [300, 60000] {
            // Stream 2 starts before stream 1 and is mixed with it, and stream 3
            // comes after both.
            let mut file = page(2, 0, 0, 10);
            let mut offsets = Vec::new();
            for n in 0..60u32 {
                // Every fifth page has no end of a packet.
                let position = if n % 5 == 4 { -1 } else { i64::from(n) * 100 };
                offsets.push((file.len() as u64, position));
                file.extend(page(1, n, position, size + n as usize));
                file.extend(page(2, n + 1, i64::from(n) * 7, 100));
                file.extend(b"OggS junk");
            }
            for n in 0..60 {
                file.extend(page(3, n, i64::from(n) * 100, size));
            }
            let mut source = Cursor::new(&file[..]);
            for target in (0..6100).step_by(211).chain([i64::MAX]) {
                let mut before = offsets.iter().filter(|page| (0..=target).contains(&page.1));
                let want = before.next_back().unwrap().0;
                assert_eq!(seek(&mut source, 1, target).unwrap(), want, "{target}");
            }
            assert_eq!(seek(&mut source, 1, -5).unwrap(), offsets[0].0);
            assert_eq!(seek(&mut source, 4, 100).unwrap(), 0);
            // Cut off in a page.
            let mut source = Cursor::new(&file[..offsets[30].0 as usize + 50]);
            assert_eq!(seek(&mut source, 1, 5000).unwrap(), offsets[28].0);
        }
    }
}
