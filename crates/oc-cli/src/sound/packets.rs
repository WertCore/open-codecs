use std::borrow::Cow;
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use oc_ac3::stream as ac3;
use oc_dts::stream as dts;

pub use oc_mkv::Source;

/// Where a packet is, and its samples per channel, or 0 if nobody says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Place {
    pub offset: u64,
    pub size: u32,
    pub frames: u32,
    /// Samples per channel to drop of what it decodes to: at its end, or if
    /// negative at its start.
    pub trim: i64,
}

/// What finds the packets of a file by its own rules.
pub trait Finder {
    /// Puts the next packet into `packet`, in place of what is there.
    fn next(&mut self, packet: &mut Vec<u8>) -> io::Result<Option<Found>>;

    /// Whether a part of the file so far could not be read.
    fn is_damaged(&self) -> bool;

    /// Whether the last packet was the last only of its format, and others follow.
    /// The next one says what they are.
    fn changes_format(&self) -> bool {
        false
    }

    /// Goes to where the packets come that end behind `position`, as the container
    /// counts, and maybe a few before. False if it can only go ahead.
    fn seek(&mut self, _position: i64) -> io::Result<bool> {
        Ok(false)
    }
}

#[derive(Default)]
pub struct Found {
    /// The samples per channel, or 0 if nobody knows.
    pub samples: u32,
    /// See [`Place::trim`].
    pub trim: i64,
    /// Why there is no packet that could be decoded.
    pub problem: Option<String>,
}

/// The packets of a track, one after the other.
pub struct Packets {
    source: BufReader<Box<dyn Source>>,
    /// Where `source` is.
    at: u64,
    kind: Kind,
    /// Undoes what Matroska did to the packets.
    pub unpack: Option<oc_mkv::FrameDecoder>,
    /// [`Place::trim`] of the last packet, and why it could not be unpacked.
    pub trim: i64,
    pub problem: Option<String>,
    /// See [`super::Played`].
    pub missing: u64,
    pub left_out: bool,
    /// Set by the source if it finds a part damaged or missing.
    pub damage: Option<Arc<AtomicBool>>,
    /// What the codec gets before the packets with these numbers, and how they and
    /// the ones after are packed: another part of the track starts there.
    pub headers: VecDeque<(u64, Arc<[u8]>, Option<oc_mkv::FrameDecoder>)>,
    /// Packets of a list so far.
    given: u64,
}

/// See [`Packets::position`].
pub struct Position {
    kind: Kind,
    at: u64,
    given: u64,
    missing: u64,
    left_out: bool,
}

enum Kind {
    Places(std::vec::IntoIter<Place>),
    /// Pieces of one size and one length from here on, and how many bytes.
    Pieces {
        place: Place,
        left: u64,
    },
    Found(Box<dyn Finder>),
    /// AAC frames in a row with a header each, up to the end.
    Adts {
        end: u64,
    },
    /// DTS or AC-3 access units in a row up to the end. `buffer` has what comes before
    /// the place that is read next, and `used` bytes of it are done with.
    Units {
        form: Form,
        end: u64,
        buffer: Vec<u8>,
        used: usize,
    },
    /// ALAC packets in a row up to the end, without a list: the decoder finds out
    /// where each one ends, and says so with [`Packets::back`].
    /// `size` is what is read at once.
    InARow {
        end: u64,
        size: u64,
    },
}

impl Kind {
    /// The same from the same place on, unless a [`Finder`] knows more than that.
    fn again(&self) -> Option<Kind> {
        Some(match self {
            Kind::Places(places) => Kind::Places(places.clone()),
            &Kind::Pieces { place, left } => Kind::Pieces { place, left },
            &Kind::Adts { end } => Kind::Adts { end },
            &Kind::InARow { end, size } => Kind::InARow { end, size },
            Kind::Units {
                form,
                end,
                buffer,
                used,
            } => Kind::Units {
                form: *form,
                end: *end,
                buffer: buffer.clone(),
                used: *used,
            },
            Kind::Found(_) => return None,
        })
    }
}

/// What tells where an access unit of a raw stream ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Dts,
    Ac3,
}

impl Form {
    fn find(self, data: &[u8], last: bool) -> dts::Found {
        match self {
            Form::Dts => dts::find_unit(data, last),
            Form::Ac3 => match ac3::find_unit(data, last) {
                ac3::Found::Unit(unit) => dts::Found::Unit(unit),
                ac3::Found::More(nothing) => dts::Found::More(nothing),
            },
        }
    }

    /// Whether a unit starts with these four bytes.
    fn is_sync(self, word: &[u8]) -> bool {
        match self {
            Form::Dts => matches!(word, [0x7F, 0xFE, 0x80, 1] | [0x64, 0x58, 0x20, 0x25]),
            Form::Ac3 => matches!(word, [0x0B, 0x77, ..] | [0x77, 0x0B, ..]),
        }
    }

    /// The samples per channel of a unit, if that is easy to say.
    fn samples(self, unit: &[u8]) -> Option<u32> {
        match self {
            Form::Dts => None,
            Form::Ac3 => oc_ac3::Description::of(unit).ok().map(|d| d.samples as u32),
        }
    }
}

/// The largest ALAC packet: eight channels of 4096 samples as they are, and the
/// headers.
const LARGEST_ALAC: u64 = 8 * 4 * 4096 + 1024;
/// What is read at first of a packet whose size nobody knows.
const FIRST_GUESS: u64 = 512;

impl Packets {
    fn new(source: Box<dyn Source>, kind: Kind) -> Packets {
        Packets {
            source: BufReader::with_capacity(64 << 10, source),
            // Nowhere, so that the first read goes to its place.
            at: u64::MAX,
            kind,
            unpack: None,
            trim: 0,
            problem: None,
            missing: 0,
            left_out: false,
            damage: None,
            headers: VecDeque::new(),
            given: 0,
        }
    }

    /// For a track whose packets are still to be found.
    pub fn none() -> Packets {
        Packets::of_places(Box::new(io::empty()), Vec::new())
    }

    pub fn of_places(source: Box<dyn Source>, places: Vec<Place>) -> Packets {
        Packets::new(source, Kind::Places(places.into_iter()))
    }

    /// Whether the source or the packets were found to be damaged somewhere.
    pub fn is_left_out(&self) -> bool {
        let damage = self.damage.as_ref();
        self.left_out || damage.is_some_and(|damage| damage.load(Ordering::Relaxed))
    }

    /// Sets [`Place::trim`] of the packets in a list.
    pub fn set_trims(&mut self, trims: impl Iterator<Item = i64>) {
        if let Kind::Places(places) = &mut self.kind {
            let places = std::mem::take(places);
            let places = places.zip(trims);
            let places = places.map(|(place, trim)| Place { trim, ..place });
            self.kind = Kind::Places(places.collect::<Vec<_>>().into_iter());
        }
    }

    /// The bytes from `offset` in pieces. The last one can be shorter, and the file can
    /// end before it.
    pub fn in_pieces(source: Box<dyn Source>, place: Place, length: u64) -> Packets {
        let left = length;
        Packets::new(source, Kind::Pieces { place, left })
    }

    pub fn of_finder(finder: Box<dyn Finder>) -> Packets {
        Packets::new(Box::new(io::empty()), Kind::Found(finder))
    }

    pub fn of_adts(source: Box<dyn Source>, start: u64, end: u64) -> io::Result<Packets> {
        let mut packets = Packets::new(source, Kind::Adts { end });
        packets.go_to(start)?;
        Ok(packets)
    }

    /// Access units in a row. `end` can be past the end of the source.
    pub fn of_units(
        source: Box<dyn Source>,
        form: Form,
        start: u64,
        end: u64,
    ) -> io::Result<Packets> {
        let (buffer, used) = (Vec::new(), 0);
        let kind = Kind::Units {
            form,
            end,
            buffer,
            used,
        };
        let mut packets = Packets::new(source, kind);
        packets.go_to(start)?;
        Ok(packets)
    }

    /// Where the next packet is, to come back to it. `None` if that cannot be.
    pub fn position(&self) -> Option<Position> {
        Some(Position {
            kind: self.kind.again()?,
            at: self.at,
            given: self.given,
            missing: self.missing,
            left_out: self.left_out,
        })
    }

    pub fn return_to(&mut self, position: &Position) -> io::Result<()> {
        if let Some(kind) = position.kind.again() {
            self.kind = kind;
        }
        self.given = position.given;
        (self.missing, self.left_out) = (position.missing, position.left_out);
        match position.at {
            u64::MAX => Ok(()),
            at => self.go_to(at),
        }
    }

    /// Shows up to `count` packets to `look`, and stays where it was. Shows none if it
    /// could not go back.
    pub fn peek(&mut self, count: usize, mut look: impl FnMut(&[u8])) -> Result<(), String> {
        let Some(position) = self.position() else {
            return Ok(());
        };
        let mut packet = Vec::new();
        for _ in 0..count {
            if self.next(&mut packet)?.is_none() {
                break;
            }
            if self.problem.take().is_none() {
                look(&packet);
            }
        }
        self.return_to(&position)
            .map_err(|error| format!("reading: {error}"))
    }

    pub fn in_a_row(source: Box<dyn Source>, start: u64, end: u64) -> io::Result<Packets> {
        let mut packets = Packets::new(
            source,
            Kind::InARow {
                end,
                size: FIRST_GUESS,
            },
        );
        packets.go_to(start)?;
        Ok(packets)
    }

    /// See [`Finder::seek`].
    pub fn seek(&mut self, position: i64) -> io::Result<bool> {
        match &mut self.kind {
            Kind::Found(finder) => finder.seek(position),
            _ => Ok(false),
        }
    }

    /// Leaves out packets of a list as long as `passes` says so, which gets the first
    /// bytes of each.
    pub fn pass_over(&mut self, mut passes: impl FnMut(&[u8]) -> bool) -> io::Result<()> {
        let mut head = Vec::new();
        while let Kind::Places(places) = &self.kind {
            let Some(&place) = places.as_slice().first() else {
                break;
            };
            let is_plain = self
                .unpack
                .as_ref()
                .map_or(true, |unpack| unpack.is_plain());
            let at_header = self
                .headers
                .front()
                .is_some_and(|header| header.0 <= self.given);
            if !is_plain || at_header || place.trim != 0 {
                break;
            }
            self.go_to(place.offset)?;
            self.read(u64::from(place.size).min(16), &mut head)?;
            if !passes(&head) {
                break;
            }
            if let Kind::Places(places) = &mut self.kind {
                places.next();
                self.given += 1;
            }
        }
        Ok(())
    }

    /// Lets the codec say how long packets are.
    pub fn forget_lengths(&mut self) {
        if let Kind::Places(places) = &mut self.kind {
            let places = std::mem::take(places);
            let places = places.map(|place| Place { frames: 0, ..place });
            self.kind = Kind::Places(places.collect::<Vec<_>>().into_iter());
        }
    }

    /// How many there are, if they are in a list.
    pub fn count(&self) -> Option<u64> {
        match &self.kind {
            Kind::Places(places) => Some(places.as_slice().len() as u64),
            _ => None,
        }
    }

    /// Whether a list names the same bytes over and over, as that of an MP4 file could.
    /// A small file would hold endless sound.
    pub fn are_larger_than_the_file(&mut self) -> io::Result<bool> {
        let Kind::Places(places) = &self.kind else {
            return Ok(false);
        };
        let places = places.as_slice().iter();
        let size: u64 = places.map(|place| u64::from(place.size)).sum();
        self.at = u64::MAX;
        Ok(size > self.source.seek(SeekFrom::End(0))?)
    }

    fn go_to(&mut self, offset: u64) -> io::Result<()> {
        if offset != self.at {
            // Forgets what is buffered only if the place is not in it.
            match offset.checked_sub(self.at).map(i64::try_from) {
                Some(Ok(ahead)) if self.at != u64::MAX => self.source.seek_relative(ahead)?,
                _ => {
                    self.source.seek(SeekFrom::Start(offset))?;
                }
            }
            self.at = offset;
        }
        Ok(())
    }

    /// Reads up to `size` bytes; fewer are there only at the end of the file.
    fn read(&mut self, size: u64, packet: &mut Vec<u8>) -> io::Result<()> {
        packet.clear();
        let source = &mut self.source;
        self.at += source.take(size).read_to_end(packet)? as u64;
        Ok(())
    }

    /// Puts the next packet into `packet`, and returns its length if that is
    /// known, or nothing after the last one.
    pub fn next(&mut self, packet: &mut Vec<u8>) -> Result<Option<Option<u32>>, String> {
        self.advance(packet)
            .map_err(|error| format!("reading: {error}"))
    }

    pub(super) fn advance(&mut self, packet: &mut Vec<u8>) -> io::Result<Option<Option<u32>>> {
        if self
            .headers
            .front()
            .is_some_and(|header| header.0 <= self.given)
        {
            if let Some((_, header, unpack)) = self.headers.pop_front() {
                self.unpack = unpack;
                self.trim = 0;
                packet.clear();
                packet.extend_from_slice(&header);
                return Ok(Some(None));
            }
        }
        let (offset, size, frames) = match &mut self.kind {
            Kind::Places(places) => match places.next() {
                Some(place) => {
                    self.given += 1;
                    self.trim = place.trim;
                    (place.offset, place.size.into(), place.frames)
                }
                None => return Ok(None),
            },
            Kind::Pieces { place, left } => {
                let size = u64::from(place.size).min(*left);
                if size == 0 {
                    return Ok(None);
                }
                let offset = place.offset;
                place.offset += size;
                *left -= size;
                (offset, size, place.frames)
            }
            Kind::Found(finder) => {
                let found = finder.next(packet)?;
                self.left_out = finder.is_damaged();
                return Ok(found.map(|found| {
                    self.trim = found.trim;
                    self.problem = found.problem;
                    (found.samples > 0).then_some(found.samples)
                }));
            }
            Kind::InARow { end, size } => {
                let size = (*size).min(end.saturating_sub(self.at));
                if size == 0 {
                    return Ok(None);
                }
                (self.at, size, 0)
            }
            Kind::Adts { end } => {
                let end = *end;
                return self.next_adts(end, packet);
            }
            Kind::Units {
                form,
                end,
                buffer,
                used,
            } => {
                let (form, end) = (*form, *end);
                let (mut buffer, mut used) = (std::mem::take(buffer), *used);
                let found = self.next_unit(form, end, &mut buffer, &mut used, packet);
                self.kind = Kind::Units {
                    form,
                    end,
                    buffer,
                    used,
                };
                return found;
            }
        };
        self.go_to(offset)?;
        self.read(size, packet)?;
        if packet.is_empty() && matches!(self.kind, Kind::Pieces { .. }) {
            return Ok(None);
        }
        if let Some(unpack) = &mut self.unpack {
            match unpack.decode(packet) {
                Ok(Cow::Owned(frame)) => *packet = frame,
                Ok(Cow::Borrowed(_)) => {}
                Err(error) => self.problem = Some(error.to_string()),
            }
        }
        Ok(Some((frames > 0).then_some(frames)))
    }

    /// See [`Finder::changes_format`].
    pub fn changes_format(&self) -> bool {
        matches!(&self.kind, Kind::Found(finder) if finder.changes_format())
    }

    /// Whether a damaged packet hides where the next one starts.
    pub fn depend_on_decoding(&self) -> bool {
        matches!(self.kind, Kind::InARow { .. })
    }

    /// Goes back to where the last packet of a row really ended.
    pub fn back(&mut self, unused: usize) -> Result<(), String> {
        if let Kind::InARow { end, size } = &mut self.kind {
            // The next one is about as long.
            let used = size.saturating_sub(unused as u64);
            if self.at < *end {
                *size = (2 * used).clamp(FIRST_GUESS, LARGEST_ALAC);
            }
        }
        self.rewind(unused)
    }

    /// Goes back to the start of a packet of `read` bytes that was not all there,
    /// to read more of it. False if there is no more.
    pub fn read_more(&mut self, read: usize) -> Result<bool, String> {
        let Kind::InARow { end, size } = &mut self.kind else {
            return Ok(false);
        };
        if self.at >= *end || *size >= LARGEST_ALAC {
            return Ok(false);
        }
        *size = (4 * *size).min(LARGEST_ALAC);
        self.rewind(read).map(|()| true)
    }

    fn rewind(&mut self, bytes: usize) -> Result<(), String> {
        let relative = self.source.seek_relative(-(bytes as i64));
        self.at -= bytes as u64;
        relative.map_err(|error| format!("reading: {error}"))
    }

    /// The next access unit of a raw stream.
    fn next_unit(
        &mut self,
        form: Form,
        end: u64,
        buffer: &mut Vec<u8>,
        used: &mut usize,
        packet: &mut Vec<u8>,
    ) -> io::Result<Option<Option<u32>>> {
        // Units in a WAVE file can have a few bytes around them, and zeros. More
        // than that between two of them were one.
        const AROUND: usize = 16;
        let mut skipped = 0;
        let mut skip = |bytes: &[u8]| skipped += bytes.iter().filter(|&&byte| byte != 0).count();
        let mut cut = false;
        let found = loop {
            let last = self.at >= end;
            let rest = &buffer[*used..];
            match form.find(rest, last) {
                dts::Found::Unit(unit) if unit.end <= rest.len() => {
                    skip(&rest[..unit.start]);
                    packet.clear();
                    packet.extend_from_slice(&rest[unit.clone()]);
                    *used += unit.end;
                    break true;
                }
                dts::Found::Unit(unit) => {
                    // The last one, if none comes after all.
                    cut = true;
                    skip(&rest[..unit.start + 1]);
                    *used += unit.start + 1;
                }
                dts::Found::More(nothing) if last => {
                    // Too short for a header, but it can be the start of one.
                    cut |= rest[nothing..].windows(4).any(|word| form.is_sync(word));
                    skip(rest);
                    *used = buffer.len();
                    break false;
                }
                dts::Found::More(nothing) => {
                    skip(&rest[..nothing]);
                    buffer.drain(..*used + nothing);
                    *used = 0;
                    let size = (buffer.len() as u64).max(64 << 10).min(end - self.at);
                    let read = (&mut self.source).take(size).read_to_end(buffer)?;
                    // Nothing if the file became shorter.
                    self.at = if read == 0 {
                        end
                    } else {
                        self.at + read as u64
                    };
                }
            }
        };
        if found || !cut {
            self.left_out |= skipped > AROUND;
        }
        self.missing += u64::from(cut && !found);
        Ok(found.then(|| form.samples(packet)))
    }

    /// The next ADTS frame, header and all.
    fn next_adts(&mut self, end: u64, packet: &mut Vec<u8>) -> io::Result<Option<Option<u32>>> {
        let (mut skipped, mut cut) = (false, false);
        while self.at < end {
            // Only from where one starts: twelve ones (ISO/IEC 14496-3, 1.A.2).
            let buffered = self.source.fill_buf()?;
            if buffered.is_empty() {
                break;
            }
            let found = buffered.iter().position(|&byte| byte == 0xFF);
            let ahead = found.unwrap_or(buffered.len());
            self.source.consume(ahead);
            self.at += ahead as u64;
            skipped |= ahead > 0;
            if found.is_none() {
                continue;
            }
            self.read(7.min(end - self.at), packet)?;
            if let Ok(header) = oc_aac::parse_adts(packet) {
                let rest = header.frame_length.saturating_sub(packet.len()) as u64;
                if rest <= end - self.at {
                    let source = &mut self.source;
                    let read = source.take(rest).read_to_end(packet)? as u64;
                    self.at += read;
                    if read == rest {
                        self.left_out |= skipped;
                        return Ok(Some(None));
                    }
                }
                // The last one, if none comes after all.
                cut = true;
            }
            skipped = true;
            let read = packet.len() as i64;
            self.source.seek_relative(1 - read)?;
            self.at -= read as u64 - 1;
        }
        self.missing += u64::from(cut);
        self.left_out |= skipped && !cut;
        Ok(None)
    }
}
