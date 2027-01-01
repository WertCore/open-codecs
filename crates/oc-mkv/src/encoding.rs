//! What was done to the frames of a track, or to its `CodecPrivate`, before they
//! were written: `ContentEncodings` (RFC 9559, 5.1.4.1.31).

use std::borrow::Cow;
use std::fmt;

use super::*;

const ID_ENCODING: u32 = 0x6240;
const ID_ORDER: u32 = 0x5031;
const ID_SCOPE: u32 = 0x5032;
const ID_TYPE: u32 = 0x5033;
const ID_COMPRESSION: u32 = 0x5034;
const ID_COMPRESSION_ALGORITHM: u32 = 0x4254;
const ID_COMPRESSION_SETTINGS: u32 = 0x4255;
const ID_ENCRYPTION: u32 = 0x5035;
const ID_ENCRYPTION_ALGORITHM: u32 = 0x47E1;

/// Bits of `ContentEncodingScope`.
const FRAMES: u64 = 1;
const PRIVATE: u64 = 2;
const NEXT: u64 = 4;

/// Writers use one, or two. Each takes a pass over every frame.
const MAX_ENCODINGS: usize = 8;
/// The most that one frame becomes: a picture of 4096x4096 with 32 bits.
const MAX_FRAME: u64 = 64 << 20;
/// The same for a `CodecPrivate`, and for those of a file together.
const MAX_PRIVATE: u64 = 16 << 20;
pub(super) const MAX_PRIVATES: Budget = Budget::new(64 << 20);

/// What unpacking may still cost, in bytes that are written. Every encoding of a
/// frame writes all of it again, and one that fails has cost what it wrote until
/// then, or what it read.
#[derive(Clone, Copy, Debug)]
pub(super) struct Budget {
    work: u64,
    /// A frame was longer than any can be.
    exceeded: bool,
}

impl Budget {
    const fn new(work: u64) -> Budget {
        Budget {
            work,
            exceeded: false,
        }
    }

    /// For the frames of a file of `length` bytes. Video and sound that were
    /// compressed again become little more than they were; the gigabyte is for
    /// short files of plain samples.
    fn of_frames(length: u64) -> Budget {
        Budget::new(length.saturating_mul(16).saturating_add(1 << 30))
    }

    /// Undoes encodings one after the other, each with `most` bytes at most.
    fn undo<'a>(
        &mut self,
        encodings: &[Encoding],
        stored: Cow<'a, [u8]>,
        most: u64,
    ) -> Result<Cow<'a, [u8]>> {
        let mut data = stored;
        for encoding in encodings {
            if self.work == 0 {
                return Err(Error::Encoding(TOO_LONG));
            }
            let limit = most.min(self.work);
            let (read, result) = (data.len(), encoding.undo(data, limit));
            let (cost, result) = match result {
                Ok(data) if data.len() as u64 > limit => (limit, Err(Error::Encoding(TOO_LONG))),
                Ok(data) => (data.len() as u64, Ok(data)),
                Err(failed) => (
                    failed.made.max(read) as u64,
                    Err(Error::Encoding(failed.reason)),
                ),
            };
            self.exceeded |= result.is_err() && cost >= most;
            self.work = self.work.saturating_sub(cost);
            data = result?;
        }
        Ok(data)
    }
}

const TOO_LONG: &str = "compressed data is longer than it can be";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Encoding {
    /// The bytes that are missing at the start.
    Stripped(Vec<u8>),
    Zlib,
}

impl Encoding {
    fn undo<'a>(&self, data: Cow<'a, [u8]>, limit: u64) -> oc_inflate::Result<Cow<'a, [u8]>> {
        match self {
            Encoding::Stripped(start) => Ok([start, &data[..]].concat().into()),
            Encoding::Zlib => {
                let limit = usize::try_from(limit).unwrap_or(usize::MAX);
                oc_inflate::zlib(&data, limit).map(|(data, _)| data.into())
            }
        }
    }
}

/// The encodings of a track, in the order in which they have to be undone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encodings {
    frames: Vec<Encoding>,
    problem: Option<Error>,
}

impl Encodings {
    /// Whether frames are in the file as they are.
    pub fn is_plain(&self) -> bool {
        self.frames.is_empty() && self.problem.is_none()
    }

    /// Why the track cannot be read. Others of the file can.
    pub fn problem(&self) -> Option<&Error> {
        self.problem.as_ref()
    }

    /// The frame that was written as `stored`.
    fn undo<'a>(&self, stored: &'a [u8], budget: &mut Budget) -> Result<Cow<'a, [u8]>> {
        match &self.problem {
            Some(problem) => Err(problem.clone()),
            None => budget.undo(&self.frames, Cow::Borrowed(stored), MAX_FRAME),
        }
    }

    /// Reads the element, and brings the `CodecPrivate` of the track back to what
    /// it was.
    pub(super) fn parse<'a>(
        data: &'a [u8],
        element: &Elem,
        private: &mut Cow<'a, [u8]>,
        budget: &mut Budget,
    ) -> Result<Encodings> {
        let mut all = Vec::new();
        let mut pos = skip_crc(data, element.start, element.end)?;
        while let Some(child) = read_element(data, pos, element.end)? {
            pos = child.end;
            if child.id == ID_ENCODING {
                all.push(Described::parse(data, &child)?);
            }
        }
        let mut encodings = Encodings::default();
        if all.len() > MAX_ENCODINGS {
            encodings.problem = Some(Error::Unsupported("more than 8 encodings of a track"));
            return Ok(encodings);
        }
        // The last one that was applied has the highest number.
        all.sort_by_key(|one| std::cmp::Reverse(one.order));
        for one in all {
            let encoding = match one.encoding {
                _ if one.scope & (FRAMES | PRIVATE | NEXT) == 0 => continue,
                _ if one.scope & NEXT != 0 => Err(Error::Unsupported("an encoding of an encoding")),
                encoding => encoding,
            };
            let encoding = match encoding {
                Ok(Some(encoding)) => encoding,
                Ok(None) => continue,
                Err(problem) => {
                    encodings.problem.get_or_insert(problem);
                    continue;
                }
            };
            if one.scope & PRIVATE != 0 && !private.is_empty() && encodings.problem.is_none() {
                let stored = std::mem::take(private);
                match budget.undo(std::slice::from_ref(&encoding), stored, MAX_PRIVATE) {
                    Ok(data) => *private = data,
                    Err(problem) => encodings.problem = Some(problem),
                }
            }
            if one.scope & FRAMES != 0 {
                encodings.frames.push(encoding);
            }
        }
        Ok(encodings)
    }
}

impl fmt::Display for Encodings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(problem) = &self.problem {
            return write!(f, "{problem}");
        }
        for (n, encoding) in self.frames.iter().enumerate() {
            f.write_str(if n > 0 { ", " } else { "" })?;
            match encoding {
                Encoding::Stripped(start) => write!(f, "{} bytes stripped", start.len())?,
                Encoding::Zlib => f.write_str("zlib")?,
            }
        }
        Ok(())
    }
}

/// One `ContentEncoding`, or nothing if it changes nothing.
struct Described {
    order: u64,
    scope: u64,
    encoding: Result<Option<Encoding>>,
}

impl Described {
    fn parse(data: &[u8], element: &Elem) -> Result<Described> {
        let (mut order, mut scope, mut kind) = (0, FRAMES, 0);
        let (mut compression, mut settings, mut encryption) = (0, &[][..], 0);
        let mut pos = skip_crc(data, element.start, element.end)?;
        while let Some(child) = read_element(data, pos, element.end)? {
            pos = child.end;
            match child.id {
                ID_ORDER => order = elem_uint(data, &child),
                ID_SCOPE => scope = elem_uint(data, &child),
                ID_TYPE => kind = elem_uint(data, &child),
                ID_COMPRESSION | ID_ENCRYPTION => {
                    let mut pos = skip_crc(data, child.start, child.end)?;
                    while let Some(field) = read_element(data, pos, child.end)? {
                        pos = field.end;
                        match field.id {
                            ID_COMPRESSION_ALGORITHM => compression = elem_uint(data, &field),
                            ID_COMPRESSION_SETTINGS => settings = &data[field.start..field.end],
                            ID_ENCRYPTION_ALGORITHM => encryption = elem_uint(data, &field),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        let encoding = match (kind, compression, encryption) {
            (0, 0, _) => Ok(Some(Encoding::Zlib)),
            (0, 1, _) => Err("a track compressed with bzlib"),
            (0, 2, _) => Err("a track compressed with lzo1x"),
            (0, 3, _) if settings.is_empty() => Ok(None),
            (0, 3, _) => Ok(Some(Encoding::Stripped(settings.to_vec()))),
            (0, ..) => Err("a track with an unknown compression"),
            // Only signed, maybe.
            (1, _, 0) => Ok(None),
            (1, ..) => Err("an encrypted track"),
            _ => Err("a track with an unknown encoding"),
        };
        let encoding = encoding.map_err(Error::Unsupported);
        Ok(Described {
            order,
            scope,
            encoding,
        })
    }
}

/// Gives the frames of a track as they were before they were written.
#[derive(Clone, Debug)]
pub struct FrameDecoder {
    encodings: Encodings,
    budget: Budget,
}

impl FrameDecoder {
    /// Whether frames are stored as they are.
    pub fn is_plain(&self) -> bool {
        self.encodings.is_plain()
    }

    /// For a file of `length` bytes. An error if the track cannot be read.
    pub(super) fn new(encodings: &Encodings, length: u64) -> Result<FrameDecoder> {
        if let Some(problem) = encodings.problem() {
            return Err(problem.clone());
        }
        let (encodings, budget) = (encodings.clone(), Budget::of_frames(length));
        Ok(FrameDecoder { encodings, budget })
    }

    /// The frame that is in the file as `stored`. Only what changes is copied.
    pub fn decode<'a>(&mut self, stored: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        if self.budget.exceeded {
            return Err(Error::Encoding(TOO_LONG));
        }
        self.encodings.undo(stored, &mut self.budget)
    }
}

/// [`FrameDecoder`] for all tracks of a file, whose frames can be read again and
/// again. Each counts only once.
#[derive(Debug)]
pub(super) struct FrameDecoders {
    budget: Budget,
    /// Up to where the frames of each track have been counted.
    counted: Vec<u64>,
}

impl FrameDecoders {
    pub fn new(tracks: usize, length: u64) -> FrameDecoders {
        FrameDecoders {
            budget: Budget::of_frames(length),
            counted: vec![0; tracks],
        }
    }

    pub fn decode(
        &mut self,
        track: &Track,
        index: usize,
        offset: u64,
        stored: Vec<u8>,
    ) -> Result<Vec<u8>> {
        if track.encodings.is_plain() {
            return Ok(stored);
        }
        const ENDED: u64 = u64::MAX;
        let mut again = Budget::new(MAX_FRAME * MAX_ENCODINGS as u64);
        let counted = &mut self.counted[index];
        if *counted == ENDED {
            return Err(Error::Encoding(TOO_LONG));
        }
        let budget = if offset >= *counted {
            &mut self.budget
        } else {
            &mut again
        };
        *counted = offset.saturating_add(1).max(*counted);
        let frame = track.encodings.undo(&stored, budget);
        if std::mem::take(&mut budget.exceeded) {
            *counted = ENDED;
        }
        frame.map(Cow::into_owned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn elem(id: u32, body: &[u8]) -> Vec<u8> {
        let id = id.to_be_bytes();
        let from = id.iter().position(|&b| b != 0).unwrap();
        let size = (body.len() as u64 | 1 << 56).to_be_bytes();
        [&id[from..], &size, body].concat()
    }

    /// One `ContentEncoding` of this order, scope and algorithm.
    fn encoding(order: u8, scope: u8, algorithm: u8, settings: &[u8]) -> Vec<u8> {
        let compression = [
            elem(ID_COMPRESSION_ALGORITHM, &[algorithm]),
            elem(ID_COMPRESSION_SETTINGS, settings),
        ];
        let fields = [
            elem(ID_ORDER, &[order]),
            elem(ID_SCOPE, &[scope]),
            elem(ID_COMPRESSION, &compression.concat()),
        ];
        elem(ID_ENCODING, &fields.concat())
    }

    /// A file with a track of each of these encodings, and a frame for each.
    fn file(tracks: &[(Vec<u8>, &[u8], &[u8])]) -> Vec<u8> {
        let (mut entries, mut blocks) = (Vec::new(), elem(ID_CLUSTER_TIMESTAMP, &[0]));
        for (n, (encodings, private, frame)) in tracks.iter().enumerate() {
            let number = n as u8 + 1;
            let fields = [
                elem(ID_TRACK_NUMBER, &[number]),
                elem(ID_TRACK_TYPE, &[2]),
                // Before what it has to be unpacked with.
                elem(ID_CODEC_PRIVATE, private),
                elem(ID_CONTENT_ENCODINGS, encodings),
            ];
            entries.extend(elem(ID_TRACK_ENTRY, &fields.concat()));
            let block = [&[0x80 | number, 0, 0, 0x80][..], frame].concat();
            blocks.extend(elem(ID_SIMPLE_BLOCK, &block));
        }
        let segment = [elem(ID_TRACKS, &entries), elem(ID_CLUSTER, &blocks)].concat();
        let doc_type = elem(0x4282, b"matroska");
        [elem(ID_EBML, &doc_type), elem(ID_SEGMENT, &segment)].concat()
    }

    /// zlib data of one stored block.
    fn zlib(data: &[u8]) -> Vec<u8> {
        let len = data.len() as u16;
        let header = [0x78, 1, 1];
        [
            &header[..],
            &len.to_le_bytes(),
            &(!len).to_le_bytes(),
            data,
            &[0; 4],
        ]
        .concat()
    }

    type Read = Vec<std::result::Result<Vec<u8>, String>>;

    /// `CodecPrivate` and the frame of each track, which both readers have to agree
    /// on.
    fn read(file: &[u8]) -> (Vec<Vec<u8>>, Read) {
        let movie = Movie::open(file).unwrap();
        let frames = movie.samples.iter().map(|sample| {
            let mut decoder = movie.frame_decoder(sample.track)?;
            decoder.decode(sample.stored).map(Cow::into_owned)
        });
        let frames = frames.map(|frame| frame.map_err(|error| error.to_string()));
        let frames: Read = frames.collect();
        let mut indexed = IndexedMovie::open(Box::new(Cursor::new(file.to_vec()))).unwrap();
        // Again and again, and in any order.
        for index in (0..frames.len()).chain((0..frames.len()).rev()) {
            let frame = indexed.read(index).map_err(|error| error.to_string());
            assert_eq!(frame, frames[index], "{index}");
        }
        let private = |tracks: &[Track]| -> Vec<Vec<u8>> {
            tracks
                .iter()
                .map(|track| track.codec_private.to_vec())
                .collect()
        };
        assert_eq!(private(&movie.tracks), private(indexed.tracks()));
        (private(&movie.tracks), frames)
    }

    #[test]
    fn encodings_are_undone_from_the_last_to_the_first() {
        let both = |first: Vec<u8>, second: Vec<u8>| [first, second].concat();
        // Stripped, and the rest compressed; the other way around; and in the
        // order of the file, which does not matter.
        let inside = zlib(b"me");
        let outside = &zlib(b"frame")[2..];
        let (private, frames) = read(&file(&[
            (encoding(0, 1, 3, b"fra"), b"private", b"me"),
            (encoding(0, 3, 0, b""), &zlib(b"private"), &zlib(b"frame")),
            (encoding(0, 2, 3, b"pri"), b"vate", b"frame"),
            (
                both(encoding(0, 1, 3, b"fra"), encoding(1, 1, 0, b"")),
                b"private",
                &inside,
            ),
            (
                both(encoding(1, 1, 3, &[0x78, 1]), encoding(0, 1, 0, b"")),
                b"private",
                outside,
            ),
            (
                both(encoding(7, 3, 0, b""), encoding(2, 1, 3, b"fra")),
                &zlib(b"private"),
                &inside,
            ),
            (encoding(0, 1, 3, b""), b"private", b"frame"),
            (Vec::new(), b"private", b"frame"),
        ]));
        assert_eq!(private, vec![b"private".to_vec(); 8]);
        assert_eq!(frames, vec![Ok(b"frame".to_vec()); 8]);
    }

    #[test]
    fn what_cannot_be_undone_is_an_error_for_that_track_only() {
        let encryption = |algorithm| {
            let settings = elem(ID_ENCRYPTION, &elem(ID_ENCRYPTION_ALGORITHM, &[algorithm]));
            elem(ID_ENCODING, &[elem(ID_TYPE, &[1]), settings].concat())
        };
        let (_, frames) = read(&file(&[
            (encoding(0, 1, 1, b""), b"", b"frame"),
            (encoding(0, 1, 2, b""), b"", b"frame"),
            (encoding(0, 1, 9, b""), b"", b"frame"),
            (encryption(5), b"", b"frame"),
            (encoding(0, 5, 3, b""), b"", b"frame"),
            (encoding(0, 1, 3, b"").repeat(9), b"", b"frame"),
            (encoding(0, 1, 0, b""), b"", b"frame"),
            (encoding(0, 3, 0, b""), b"private", &zlib(b"frame")),
            (encryption(0), b"", b"frame"),
            (encoding(0, 1, 3, b"fra"), b"", b"me"),
        ]));
        let problems = [
            "bzlib",
            "lzo1x",
            "unknown compression",
            "encrypted",
            "of an encoding",
            "8 encodings",
            "",
            "",
        ];
        for (frame, problem) in frames.iter().zip(problems) {
            assert!(
                frame.as_ref().unwrap_err().contains(problem),
                "{frame:?}, not {problem}"
            );
        }
        assert_eq!(frames[8..], vec![Ok(b"frame".to_vec()); 2]);
    }

    /// 300 MB of zeros, from a table of codes on.
    fn zeros() -> Vec<u8> {
        let mut zeros = vec![0x78, 0xda, 0xec, 0xc1, 1, 1, 0, 0, 0, 0x80, 0x90, 0xfe];
        zeros.extend([0xaf, 0xee, 0x08, 0x0a]);
        zeros.resize(300_000, 0);
        zeros
    }

    #[test]
    fn frames_do_not_grow_without_an_end() {
        let zeros = zeros();
        let (private, frames) = read(&file(&[
            (encoding(0, 1, 0, b""), b"", &zeros),
            (encoding(0, 2, 0, b""), &zeros, b"frame"),
        ]));
        assert!(private[1].is_empty());
        assert!(frames
            .iter()
            .all(|frame| frame.as_ref().unwrap_err().contains("longer")));

        // One that is longer than any ends its track, but not the others.
        let packed = || (encoding(0, 1, 0, b""), &b""[..], &b""[..]);
        let data = file(&[packed(), packed()]);
        let movie = Movie::open(&data).unwrap();
        let mut decoder = movie.frame_decoder(0).unwrap();
        let good = zlib(b"frame");
        assert!(decoder.decode(&good).is_ok() && decoder.decode(&zeros).is_err());
        let left = decoder.budget.work;
        assert!(decoder.decode(&zeros).is_err() && decoder.decode(&good).is_err());
        assert_eq!(decoder.budget.work, left);
        let mut decoders = FrameDecoders::new(2, 1000);
        let mut read = |track: usize, offset, frame: &[u8]| {
            let frame = decoders.decode(&movie.tracks[track], track, offset, frame.to_vec());
            frame.is_ok()
        };
        assert!(read(0, 1, &good) && !read(0, 2, &zeros) && !read(0, 3, &good));
        assert!(!read(0, 1, &good) && read(1, 4, &good));

        // Each frame counts once, however often it is read.
        let data = file(&[(encoding(0, 1, 3, &[0; 100]), b"", b"frame")]);
        let movie = Movie::open(&data).unwrap();
        let mut decoders = FrameDecoders {
            budget: Budget::new(250),
            counted: vec![0],
        };
        let mut read = |offset| {
            let frame = decoders.decode(&movie.tracks[0], 0, offset, b"frame".to_vec());
            frame.is_ok()
        };
        assert!([10, 10, 20, 10, 20].map(&mut read).iter().all(|&good| good));
        assert!(!read(30) && read(10));
    }

    #[test]
    fn all_work_counts_whether_it_succeeds_or_not() {
        let undo = |budget: &mut Budget, encodings: &[Encoding], stored: &[u8], most| {
            let frame = budget.undo(encodings, Cow::Borrowed(stored), most);
            frame.map(|frame| frame.len())
        };
        // Both encodings write, and the second of an exhausted budget cannot.
        let both = [Encoding::Zlib, Encoding::Stripped(Vec::new())];
        let frame = zlib(&[7; 100]);
        let mut budget = Budget::new(300);
        assert_eq!(undo(&mut budget, &both, &frame, MAX_FRAME), Ok(100));
        assert_eq!(budget.work, 100);
        assert!(undo(&mut budget, &both, &frame, MAX_FRAME).is_err());
        assert_eq!(budget.work, 0);
        assert!(undo(&mut budget, &both, &frame, MAX_FRAME).is_err());
        assert_eq!(budget.work, 0);
        let mut budget = Budget::new(250);
        assert!(undo(&mut budget, &both, &frame, MAX_FRAME).is_ok());
        assert!(undo(&mut budget, &both, &frame, MAX_FRAME).is_err());
        assert_eq!(budget.work, 0);

        // 1000 frames that go on after the limit write no more than ten such.
        let zeros = zeros();
        let most = 1 << 20;
        let mut budget = Budget::new(10 * most);
        let mut tried = 0;
        for _ in 0..1000 {
            tried += u32::from(budget.work > 0);
            assert!(undo(&mut budget, &[Encoding::Zlib], &zeros, most).is_err());
        }
        assert!(tried <= 10 && budget.work == 0, "{tried}");

        // One that is damaged costs what it has written, and the others play.
        let mut budget = Budget::new(100_000);
        for _ in 0..100 {
            assert!(undo(&mut budget, &[Encoding::Zlib], &frame[..60], MAX_FRAME).is_err());
        }
        assert_eq!(
            undo(&mut budget, &[Encoding::Zlib], &frame, MAX_FRAME),
            Ok(100)
        );
    }

    #[test]
    fn many_private_parts_that_are_too_long_take_no_longer() {
        let zeros = zeros();
        let track = || (encoding(0, 2, 0, b""), &zeros[..], &b"frame"[..]);
        let tracks: Vec<_> = (0..100).map(|_| track()).collect();
        let data = file(&tracks);
        let movie = Movie::open(&data).unwrap();
        assert_eq!(movie.private_budget.work, 0);
        assert!(movie
            .tracks
            .iter()
            .all(|track| track.encodings.problem().is_some()));
    }
}
