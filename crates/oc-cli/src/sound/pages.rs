//! The packets of Ogg files, with what the pages say about them.

use std::cell::Cell;
use std::collections::VecDeque;
use std::io;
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

/// Goes through a stream of an Ogg file, and the streams of the same codec that
/// follow on it. Other streams at the same time are left out.
pub struct Pages {
    reader: oc_ogg::Reader<Box<dyn Source>>,
    mapping: Mapping,
    /// The stream, if one is open.
    serial: Option<u32>,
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
    pub fn new(source: Box<dyn Source>, mapping: Mapping) -> Pages {
        Pages {
            reader: oc_ogg::Reader::new(source),
            mapping,
            serial: None,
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
        loop {
            let mut data = self.spare.pop().unwrap_or_default();
            let Some(found) = self.reader.next_packet(&mut data)? else {
                break;
            };
            if found.first && (self.serial.is_none() || self.serial == Some(found.serial)) {
                let starts = (self.mapping.starts)(&data);
                self.serial = starts.then_some(found.serial);
                self.streams += starts as u32;
            }
            if self.serial != Some(found.serial) {
                self.spare.push(data);
                continue;
            }
            let note = Note {
                restart: found.first && self.streams > 1,
                lost: found.lost,
                ..Note::default()
            };
            self.page.push_back((data, note));
            if found.last {
                self.serial = None;
            }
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
            if !self.told && (self.mapping.starts)(next) {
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
        // A file that was cut off is as good as one without its last page.
        self.reader.is_damaged() || (self.serial.is_some() && self.page.is_empty())
    }

    fn changes_format(&self) -> bool {
        self.changes
    }
}

/// Reads the first `count` packets of the first stream that `starts` finds, and
/// goes back to the start of the file. `None` if there is no such stream.
pub fn headers(
    source: &mut Box<dyn Source>,
    starts: fn(&[u8]) -> bool,
    count: usize,
) -> io::Result<Option<Vec<Vec<u8>>>> {
    let mut found = Vec::new();
    let mut reader = oc_ogg::Reader::new(&mut *source);
    let mut serial = None;
    let mut data = Vec::new();
    while let Some(packet) = reader.next_packet(&mut data)? {
        if serial.is_none() {
            if !packet.first {
                // All streams start before the first one goes on.
                break;
            }
            serial = starts(&data).then_some(packet.serial);
        }
        if serial == Some(packet.serial) {
            found.push(std::mem::take(&mut data));
            if found.len() == count {
                break;
            }
        }
    }
    drop(reader);
    source.rewind()?;
    Ok((!found.is_empty()).then_some(found))
}
