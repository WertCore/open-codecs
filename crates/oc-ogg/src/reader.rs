use std::io::{self, Read, Seek, SeekFrom};

use crate::{Page, PageError, LARGEST_PAGE};

/// What the container says about a packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet {
    /// The logical stream.
    pub serial: u32,
    /// The first packet of its stream, which says what codec it is.
    pub first: bool,
    /// The last packet of a page that says the stream ends.
    pub last: bool,
    /// The position after this packet, if the page has it: it is there for the
    /// last packet that ends on a page.
    pub granule: Option<i64>,
    /// Something between the packet before and this one is not there: packets, or
    /// part of one.
    pub lost: bool,
}

/// A logical stream that has not ended yet.
struct Stream {
    serial: u32,
    /// The number of its next page.
    sequence: u32,
    begun: bool,
    lost: bool,
    /// The start of a packet that goes on.
    partial: Vec<u8>,
}

/// Streams that are open at once. Files have a handful.
const MOST_STREAMS: usize = 64;

/// Reads the packets of a file, page by page.
pub struct Reader<R> {
    source: R,
    /// What was read and not used yet is `buffer[start..end]`.
    buffer: Vec<u8>,
    start: usize,
    end: usize,
    /// The rest of the current page.
    segments: Vec<u8>,
    at_segment: usize,
    /// Where its data goes on in the buffer.
    at_data: usize,
    page: PageFacts,
    streams: Vec<Stream>,
    /// The memory of a packet that is complete, for the next one to take.
    spare: Vec<u8>,
    largest_packet: usize,
    damaged: bool,
}

#[derive(Clone, Copy, Default)]
struct PageFacts {
    granule: i64,
    eos: bool,
    /// The segments up to and with the end of the last packet.
    complete: usize,
    /// The index of its stream.
    stream: usize,
}

impl<R: Read> Reader<R> {
    pub fn new(source: R) -> Reader<R> {
        Reader {
            source,
            buffer: vec![0; 2 * LARGEST_PAGE],
            start: 0,
            end: 0,
            segments: Vec::with_capacity(255),
            at_segment: 0,
            at_data: 0,
            page: PageFacts::default(),
            streams: Vec::new(),
            spare: Vec::new(),
            largest_packet: 32 << 20,
            damaged: false,
        }
    }

    /// Larger packets are left out as damage, and no more than this is held of
    /// packets that are not complete. 32 MiB unless it is set.
    pub fn with_largest_packet(mut self, bytes: usize) -> Reader<R> {
        self.largest_packet = bytes;
        self
    }

    /// Whether any of the file so far was not as it should be: bytes that are no
    /// page, a page that is missing or cut off, a packet without its end.
    pub fn is_damaged(&self) -> bool {
        self.damaged
    }

    pub fn into_inner(self) -> R {
        self.source
    }

    /// Puts the next packet of any stream into `data`, in place of what is there.
    /// There is none after the last.
    pub fn next_packet(&mut self, data: &mut Vec<u8>) -> io::Result<Option<Packet>> {
        loop {
            while self.at_segment < self.segments.len() {
                if let Some(packet) = self.next_of_page(data) {
                    return Ok(Some(packet));
                }
            }
            if !self.next_page()? {
                // Packets without an end have no meaning.
                self.damaged |= self.streams.iter().any(|s| !s.partial.is_empty());
                self.streams.clear();
                return Ok(None);
            }
        }
    }

    /// Takes the segments up to the end of a packet or of the page.
    fn next_of_page(&mut self, data: &mut Vec<u8>) -> Option<Packet> {
        let rest = &self.segments[self.at_segment..];
        let (count, whole) = match rest.iter().position(|&size| size < 255) {
            Some(last) => (last + 1, true),
            None => (rest.len(), false),
        };
        let size: usize = rest[..count].iter().map(|&size| size as usize).sum();
        let bytes = &self.buffer[self.at_data..][..size];
        self.at_segment += count;
        self.at_data += size;
        let stream = &mut self.streams[self.page.stream];
        if whole {
            if stream.partial.len() + size > self.largest_packet {
                stream.partial = Vec::new();
                stream.lost = true;
                self.damaged = true;
                return None;
            }
            data.clear();
            data.extend_from_slice(&stream.partial);
            data.extend_from_slice(bytes);
            let mut done = std::mem::take(&mut stream.partial);
            if done.capacity() > self.spare.capacity() {
                done.clear();
                self.spare = done;
            }
            let last_of_page = self.at_segment == self.page.complete;
            return Some(Packet {
                serial: stream.serial,
                first: !std::mem::replace(&mut stream.begun, true),
                last: last_of_page && self.page.eos,
                granule: (last_of_page && self.page.granule != -1).then_some(self.page.granule),
                lost: std::mem::take(&mut stream.lost),
            });
        }
        if self.make_room(size) {
            let bytes = &self.buffer[self.at_data - size..self.at_data];
            self.streams[self.page.stream]
                .partial
                .extend_from_slice(bytes);
        } else {
            let stream = &mut self.streams[self.page.stream];
            stream.partial = Vec::new();
            // The next page goes on with a packet that has no start.
            stream.lost = true;
            self.damaged = true;
        }
        None
    }

    /// Gets memory for `more` bytes of the packet that goes on. False if all
    /// streams would hold more than the limit then, counting what is allocated.
    fn make_room(&mut self, more: usize) -> bool {
        let index = self.page.stream;
        let partial = &mut self.streams[index].partial;
        if partial.capacity() == 0 {
            *partial = std::mem::take(&mut self.spare);
        }
        let (size, needed) = (partial.len(), partial.len() + more);
        if needed <= partial.capacity() {
            return true;
        }
        let held = |streams: &[Stream]| -> usize {
            let others = streams.iter().enumerate().filter(|&(i, _)| i != index);
            others.map(|(_, stream)| stream.partial.capacity()).sum()
        };
        let mut room = self.largest_packet.saturating_sub(held(&self.streams));
        if needed + self.spare.capacity() > room {
            self.spare = Vec::new();
            for stream in &mut self.streams {
                stream.partial.shrink_to_fit();
            }
            room = self.largest_packet.saturating_sub(held(&self.streams));
        }
        room = room.saturating_sub(self.spare.capacity());
        if needed > room {
            return false;
        }
        let grown = needed.max(2 * size).min(room);
        self.streams[index].partial.reserve_exact(grown - size);
        true
    }

    /// Goes to the next page that is as it should be. False at the end.
    fn next_page(&mut self) -> io::Result<bool> {
        if self.page.eos {
            self.page.eos = false;
            let stream = self.streams.swap_remove(self.page.stream);
            self.damaged |= !stream.partial.is_empty();
        }
        self.segments.clear();
        self.at_segment = 0;
        loop {
            match Page::parse(&self.buffer[self.start..self.end]) {
                Ok((page, size)) => {
                    let (stream, skip) = enter(&mut self.streams, &page, &mut self.damaged);
                    let skipped: usize = page.segments[..skip].iter().map(|&s| s as usize).sum();
                    self.segments.extend_from_slice(page.segments);
                    self.at_segment = skip;
                    self.at_data = self.start + size - page.data.len() + skipped;
                    let last = page.segments.iter().rposition(|&size| size < 255);
                    self.page = PageFacts {
                        granule: page.granulepos,
                        eos: page.eos,
                        complete: last.map_or(0, |last| last + 1),
                        stream,
                    };
                    self.start += size;
                    return Ok(true);
                }
                Err(PageError::Needs(size)) => {
                    if !self.fill(size)? {
                        if self.start == self.end {
                            return Ok(false);
                        }
                        // The start of a page, or only four bytes like one.
                        self.damaged = true;
                        self.search();
                    }
                }
                Err(_) => {
                    self.damaged = true;
                    self.search();
                }
            }
        }
    }

    /// Drops at least one byte, up to where a page could start.
    fn search(&mut self) {
        let rest = &self.buffer[self.start + 1..self.end];
        let ahead = (0..rest.len()).find(|&at| {
            let there = (rest.len() - at).min(4);
            rest[at..at + there] == b"OggS"[..there]
        });
        self.start += 1 + ahead.unwrap_or(rest.len());
    }

    /// Reads until `size` bytes are there. False if the file ends before.
    fn fill(&mut self, size: usize) -> io::Result<bool> {
        if self.start + size > self.buffer.len() {
            self.buffer.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
        while self.end - self.start < size {
            match self.source.read(&mut self.buffer[self.end..]) {
                Ok(0) => return Ok(false),
                Ok(read) => self.end += read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }
}

/// Finds the stream of a page, or starts it, and how many of the segments
/// belong to a packet whose start is not there.
fn enter(streams: &mut Vec<Stream>, page: &Page<'_>, damaged: &mut bool) -> (usize, usize) {
    let open = streams.iter().position(|s| s.serial == page.serial);
    let index = match open {
        Some(index) if !page.bos => index,
        _ => {
            // A stream that starts again without having ended, or too many.
            let old = open.or((streams.len() >= MOST_STREAMS).then_some(0));
            if let Some(old) = old {
                *damaged = true;
                streams.remove(old);
            }
            *damaged |= !page.bos;
            streams.push(Stream {
                serial: page.serial,
                sequence: page.sequence,
                begun: !page.bos,
                lost: !page.bos,
                partial: Vec::new(),
            });
            streams.len() - 1
        }
    };
    let stream = &mut streams[index];
    if stream.sequence != page.sequence || page.continued == stream.partial.is_empty() {
        stream.lost = true;
        stream.partial = Vec::new();
        *damaged = true;
    }
    stream.sequence = page.sequence.wrapping_add(1);
    let skip = if page.continued && stream.partial.is_empty() {
        let end = page.segments.iter().position(|&size| size < 255);
        end.map_or(page.segments.len(), |end| end + 1)
    } else {
        0
    };
    (index, skip)
}

/// The last position that the pages of a stream have, read from the end of the
/// file, which stays where it was.
pub fn last_granule<R: Read + Seek>(source: &mut R, serial: u32) -> io::Result<Option<i64>> {
    let before = source.stream_position()?;
    let length = source.seek(SeekFrom::End(0))?;
    let mut window = 2 * LARGEST_PAGE as u64;
    let found = loop {
        let start = length.saturating_sub(window);
        source.seek(SeekFrom::Start(start))?;
        let mut reader = Reader::new(&mut *source);
        let mut found = None;
        while reader.next_page()? {
            let of_stream = reader.streams[reader.page.stream].serial == serial;
            if of_stream && reader.page.granule != -1 {
                found = Some(reader.page.granule);
            }
        }
        if found.is_some() || start == 0 {
            break found;
        }
        window *= 8;
    };
    source.seek(SeekFrom::Start(before))?;
    Ok(found)
}

#[cfg(test)]
mod tests;
