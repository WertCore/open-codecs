//! The packets of Ogg files, with what the pages say about them.

use std::cell::Cell;
use std::collections::VecDeque;
use std::io::{self, SeekFrom};
use std::rc::Rc;

use super::packets::{Finder, Found, Source};

/// What is known about a packet apart from its bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Note {
    /// It starts a stream, which is not the first one.
    pub restart: bool,
    /// The position after the last packet of its page. A page that says the stream
    /// ends can end before all of its sound.
    pub page_end: Option<i64>,
    pub last_page: bool,
    /// The samples of the packets of its page from it on.
    pub rest_of_page: u64,
    /// Whether other packets follow on its page.
    pub more: bool,
    /// Something before it is not there.
    pub lost: bool,
}

/// What differs between codecs.
#[derive(Clone, Copy)]
pub struct Mapping {
    /// Whether a packet is the first of a stream of this codec.
    pub starts: fn(&[u8]) -> bool,
    /// What a WAVE file cannot change, as the first packet of a stream has it.
    pub format: fn(&[u8]) -> u64,
    /// The samples per channel of a packet, or 0 if nobody knows.
    pub samples: fn(&[u8]) -> u32,
}

impl Mapping {
    pub fn is_start(&self, packet: &[u8]) -> bool {
        (self.starts)(packet)
    }
}

/// Goes through a stream of an Ogg file, and the streams of the same codec that
/// follow on it. Other streams at the same time are left out.
pub struct Pages {
    /// Nothing only if going to another place failed.
    reader: Option<oc_ogg::Reader<Box<dyn Source>>>,
    mapping: Mapping,
    /// The last stream, and whether it goes on.
    serial: u32,
    open: bool,
    /// The file ended before the stream did.
    cut: bool,
    streams: u32,
    format: Option<u64>,
    /// Whether the next packet is of another format, which was not said yet, or was.
    changes: bool,
    told: bool,
    /// The packets of a page, or of more if a page does not say where it ends.
    page: VecDeque<(Vec<u8>, Note)>,
    spare: Vec<Vec<u8>>,
    /// Of the last packet that was given out.
    note: Rc<Cell<Note>>,
}

/// Pages with a packet that ends have a position. So many packets without one are
/// damage.
const MOST_PACKETS: usize = 255;

impl Pages {
    /// Starts with the stream `serial`. `source` is at the start of the file.
    pub fn new(source: Box<dyn Source>, serial: u32, mapping: Mapping) -> Pages {
        Pages {
            reader: Some(oc_ogg::Reader::new(source)),
            mapping,
            serial,
            open: true,
            cut: false,
            streams: 0,
            format: None,
            changes: false,
            told: false,
            page: VecDeque::new(),
            spare: Vec::new(),
            note: Rc::default(),
        }
    }

    /// Where the note of each packet is once it was read.
    pub fn note(&self) -> Rc<Cell<Note>> {
        self.note.clone()
    }

    fn read_page(&mut self) -> io::Result<()> {
        let Some(reader) = &mut self.reader else {
            return Ok(());
        };
        loop {
            let mut data = self.spare.pop().unwrap_or_default();
            let Some(found) = reader.next_packet(&mut data)? else {
                // As good as a file without its last page.
                self.cut = self.open;
                break;
            };
            if found.first && (!self.open || self.serial == found.serial) {
                self.open = self.mapping.is_start(&data);
                self.serial = found.serial;
                self.streams += self.open as u32;
            }
            if !self.open || self.serial != found.serial {
                self.spare.push(data);
                continue;
            }
            let note = Note {
                restart: found.first && self.streams > 1,
                lost: found.lost,
                ..Note::default()
            };
            self.page.push_back((data, note));
            self.open = !found.last;
            if found.granule.is_some() || found.last || self.page.len() >= MOST_PACKETS {
                self.finish_page(found.granule, found.last);
                break;
            }
        }
        Ok(())
    }

    fn finish_page(&mut self, end: Option<i64>, last: bool) {
        let (mut rest, mut more) = (0, false);
        for (data, note) in self.page.iter_mut().rev() {
            rest += u64::from((self.mapping.samples)(data));
            note.rest_of_page = rest;
            note.more = std::mem::replace(&mut more, true);
            note.page_end = end;
            note.last_page = last;
        }
    }
}

impl Finder for Pages {
    fn next(&mut self, packet: &mut Vec<u8>) -> io::Result<Option<Found>> {
        if self.page.is_empty() {
            self.read_page()?;
        }
        if let Some((next, _)) = self.page.front() {
            if !self.told && self.mapping.is_start(next) {
                let format = Some((self.mapping.format)(next));
                self.changes = self.format.is_some() && self.format != format;
                self.format = format;
                if self.changes {
                    self.told = true;
                    return Ok(None);
                }
            }
        }
        (self.changes, self.told) = (false, false);
        let Some((next, note)) = self.page.pop_front() else {
            return Ok(None);
        };
        self.note.set(note);
        self.spare.push(std::mem::replace(packet, next));
        Ok(Some(Found {
            samples: (self.mapping.samples)(packet),
            ..Found::default()
        }))
    }

    fn is_damaged(&self) -> bool {
        self.cut || self.reader.as_ref().map_or(true, |r| r.is_damaged())
    }

    fn changes_format(&self) -> bool {
        self.changes
    }

    fn seek(&mut self, position: i64) -> io::Result<bool> {
        let Some(reader) = self.reader.take() else {
            return Ok(false);
        };
        let mut source = reader.into_inner();
        let offset = oc_ogg::seek(&mut source, self.serial, position)?;
        source.seek(SeekFrom::Start(offset))?;
        self.reader = Some(oc_ogg::Reader::new(source).in_the_middle());
        self.page.clear();
        (self.open, self.cut) = (true, false);
        Ok(true)
    }
}

/// The first stream whose first packet `starts` accepts, and that packet. Goes back to
/// the start of the file.
pub fn find(
    source: &mut Box<dyn Source>,
    starts: impl Fn(&[u8]) -> bool,
) -> io::Result<Option<(u32, Vec<u8>)>> {
    let mut reader = oc_ogg::Reader::new(&mut *source);
    let mut data = Vec::new();
    let found = loop {
        match reader.next_packet(&mut data)? {
            Some(packet) if packet.first && starts(&data) => break Some((packet.serial, data)),
            Some(packet) if packet.first => {}
            // All streams start before the first one goes on.
            _ => break None,
        }
    };
    drop(reader);
    source.rewind()?;
    Ok(found)
}

/// The first `count` packets of stream `serial`, or all if it has fewer. Goes back to
/// the start of the file.
pub fn headers(
    source: &mut Box<dyn Source>,
    serial: u32,
    count: usize,
) -> io::Result<Vec<Vec<u8>>> {
    let mut found = Vec::new();
    let mut reader = oc_ogg::Reader::new(&mut *source);
    let mut data = Vec::new();
    while found.len() < count {
        match reader.next_packet(&mut data)? {
            Some(packet) if packet.serial == serial => found.push(std::mem::take(&mut data)),
            Some(_) => {}
            None => break,
        }
    }
    drop(reader);
    source.rewind()?;
    Ok(found)
}
