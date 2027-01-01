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
    partial: Partial,
}

/// Bytes in chunks that are all full but the last, so that more of them never
/// move the ones that are there.
#[derive(Default)]
struct Partial {
    chunks: Vec<Box<[u8; CHUNK]>>,
    size: usize,
}

impl Partial {
    fn is_empty(&self) -> bool {
        self.size == 0
    }
}

const CHUNK: usize = 4096;

/// The chunks of all streams. Those that are free wait here for the next packet.
struct Pool {
    free: Vec<Box<[u8; CHUNK]>>,
    allocated: usize,
    most: usize,
}

impl Pool {
    /// Adds to `partial`. False if there are not enough chunks for that, which
    /// leaves it as it is.
    fn append(&mut self, partial: &mut Partial, mut bytes: &[u8]) -> bool {
        let needed = (partial.size + bytes.len()).div_ceil(CHUNK) - partial.chunks.len();
        if needed > self.free.len() + self.most - self.allocated {
            return false;
        }
        while !bytes.is_empty() {
            let used = partial.size % CHUNK;
            if used == 0 {
                let chunk = self.free.pop().unwrap_or_else(|| {
                    self.allocated += 1;
                    Box::new([0; CHUNK])
                });
                partial.chunks.push(chunk);
            }
            let (now, later) = bytes.split_at(bytes.len().min(CHUNK - used));
            let chunk = partial.chunks.last_mut().expect("there is one with room");
            chunk[used..][..now.len()].copy_from_slice(now);
            partial.size += now.len();
            bytes = later;
        }
        true
    }

    fn clear(&mut self, partial: &mut Partial) {
        self.free.append(&mut partial.chunks);
        partial.size = 0;
    }

    /// Moves what is in `partial` to the end of `data`.
    fn take(&mut self, partial: &mut Partial, data: &mut Vec<u8>) {
        let mut left = partial.size;
        for chunk in &partial.chunks {
            let size = left.min(CHUNK);
            data.extend_from_slice(&chunk[..size]);
            left -= size;
        }
        self.clear(partial);
    }

    /// Finds the stream of a page, or starts it, and how many of the segments
    /// belong to a packet whose start is not there.
    fn enter(
        &mut self,
        streams: &mut Vec<Stream>,
        page: &Page<'_>,
        in_the_middle: bool,
        damaged: &mut bool,
    ) -> (usize, usize) {
        let open = streams.iter().position(|s| s.serial == page.serial);
        let joined = in_the_middle && open.is_none() && !page.bos;
        let index = match open {
            Some(index) if !page.bos => index,
            _ => {
                // A stream that starts again without having ended, or too many.
                let old = open.or((streams.len() >= MOST_STREAMS).then_some(0));
                if let Some(old) = old {
                    *damaged = true;
                    self.clear(&mut streams.remove(old).partial);
                }
                let lost = !page.bos && !joined;
                *damaged |= lost;
                streams.push(Stream {
                    serial: page.serial,
                    sequence: page.sequence,
                    begun: !page.bos,
                    lost,
                    partial: Partial::default(),
                });
                streams.len() - 1
            }
        };
        let stream = &mut streams[index];
        let goes_on =
            stream.sequence == page.sequence && page.continued != stream.partial.is_empty();
        if !goes_on && !joined {
            stream.lost = true;
            self.clear(&mut stream.partial);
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
}

/// Streams that are open at once. Files have a handful.
const MOST_STREAMS: usize = 64;

const DEFAULT_LARGEST: usize = 32 << 20;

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
    pool: Pool,
    largest_packet: usize,
    in_the_middle: bool,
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
            pool: Pool {
                free: Vec::new(),
                allocated: 0,
                most: DEFAULT_LARGEST.div_ceil(CHUNK),
            },
            largest_packet: DEFAULT_LARGEST,
            in_the_middle: false,
            damaged: false,
        }
    }

    /// Larger packets are left out as damage, and no more than this, rounded up to
    /// 4096 bytes, is held of packets that are not complete. 32 MiB unless it is set.
    pub fn with_largest_packet(mut self, bytes: usize) -> Reader<R> {
        self.largest_packet = bytes;
        self.pool.most = bytes.div_ceil(CHUNK);
        self
    }

    /// For a source that is somewhere in a file, as after [`crate::seek`]. Streams that
    /// go on there are no damage, and neither is a packet whose start was before.
    pub fn in_the_middle(mut self) -> Reader<R> {
        self.in_the_middle = true;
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
            if stream.partial.size + size > self.largest_packet {
                self.pool.clear(&mut stream.partial);
                stream.lost = true;
                self.damaged = true;
                return None;
            }
            data.clear();
            data.reserve(stream.partial.size + size);
            self.pool.take(&mut stream.partial, data);
            data.extend_from_slice(bytes);
            let last_of_page = self.at_segment == self.page.complete;
            return Some(Packet {
                serial: stream.serial,
                first: !std::mem::replace(&mut stream.begun, true),
                last: last_of_page && self.page.eos,
                granule: (last_of_page && self.page.granule != -1).then_some(self.page.granule),
                lost: std::mem::take(&mut stream.lost),
            });
        }
        if !self.pool.append(&mut stream.partial, bytes) {
            // The next page goes on with a packet that has no start.
            self.pool.clear(&mut stream.partial);
            stream.lost = true;
            self.damaged = true;
        }
        None
    }

    /// Goes to the next page that is as it should be. False at the end.
    fn next_page(&mut self) -> io::Result<bool> {
        if self.page.eos {
            self.page.eos = false;
            let mut stream = self.streams.swap_remove(self.page.stream);
            self.damaged |= !stream.partial.is_empty();
            self.pool.clear(&mut stream.partial);
        }
        self.segments.clear();
        self.at_segment = 0;
        loop {
            match Page::parse(&self.buffer[self.start..self.end]) {
                Ok((page, size)) => {
                    let (stream, skip) = self.pool.enter(
                        &mut self.streams,
                        &page,
                        self.in_the_middle,
                        &mut self.damaged,
                    );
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
