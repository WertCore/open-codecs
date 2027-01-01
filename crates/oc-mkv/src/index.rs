//! A Matroska file that stays where it is: only its headers and the place of
//! each sample are kept, and samples are read when they are needed.

use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom};

use super::encoding::{FrameDecoders, MAX_PRIVATES};
use super::*;

/// What a file is read from.
pub trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

/// The place of a sample, and what [`Sample`] says of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// Index into [`IndexedMovie::tracks`].
    pub track: usize,
    pub offset: u64,
    /// Bytes in the file, which is not the size of a frame that was compressed.
    pub size: usize,
    pub pts_ns: i64,
    pub duration_ns: Option<u64>,
    pub keyframe: bool,
    pub discardable: bool,
    pub discard_padding_ns: i64,
}

/// Like [`OwnedMovie`], but without the samples in memory.
///
/// It also takes files that [`Movie`] refuses or reads in part: ones that end
/// in the middle, as a recording that was cut off does, and ones with clusters
/// of unknown size, as programs write that cannot go back. It does not verify
/// the checksums of clusters.
pub struct IndexedMovie {
    head: OwnedMovie,
    places: Vec<Place>,
    source: Box<dyn Source>,
    decoders: FrameDecoders,
    length: u64,
    damaged: bool,
}

/// Bytes read around a place that is looked at. The blocks are all over the
/// file, and reading it in large pieces is faster than going to each.
const WINDOW: usize = 256 << 10;
/// More than any description of tracks has.
const LARGEST_HEADER: u64 = 64 << 20;
pub(super) const ID_VOID: u32 = 0xEC;
const ID_CRC: u32 = 0xBF;
const ID_TAGS: u32 = 0x1254_C367;
const ID_CHAPTERS: u32 = 0x1043_A770;
const ID_ATTACHMENTS: u32 = 0x1941_A469;

/// An element: where it starts, where its content starts and ends, whether its
/// size is known, and whether it goes on after its parent or the file.
#[derive(Clone, Copy)]
struct Span {
    id: u32,
    pos: u64,
    start: u64,
    end: u64,
    known: bool,
    cut: bool,
}

/// The most samples of a file that is not in memory. Dolby TrueHD has 1200 in a
/// second, so this is four hours of that with everything else of a film, in
/// 1.5 GB.
const MAX_PLACES: usize = 20_000_000;

/// [`max_samples`], with an end for files of any size.
fn most(length: u64) -> usize {
    max_samples(usize::try_from(length).unwrap_or(usize::MAX)).min(MAX_PLACES)
}

struct Reader {
    source: Box<dyn Source>,
    length: u64,
    window: Vec<u8>,
    at: u64,
    /// Bytes that may still be read. Every part of a file is looked at once or
    /// twice, and what is damaged a few times more. Past that it is not worth
    /// it: the rest is left out.
    budget: u64,
    /// Something could not be read, or was left out.
    damaged: bool,
}

/// What it takes to read the header of an element.
const HEADER: usize = 12;

impl Reader {
    fn new(source: Box<dyn Source>, length: u64) -> Reader {
        let budget = length.saturating_mul(4).saturating_add(4 * WINDOW as u64);
        Reader { source, length, window: Vec::new(), at: 0, budget, damaged: false }
    }

    /// Appends up to `count` bytes from `pos` to `out`.
    fn fetch(&mut self, pos: u64, count: u64, out: &mut Vec<u8>) -> io::Result<()> {
        if count > self.budget {
            self.damaged = true;
            return Ok(());
        }
        self.source.seek(SeekFrom::Start(pos))?;
        let read = self.source.by_ref().take(count).read_to_end(out)?;
        self.budget -= read as u64;
        Ok(())
    }

    /// The bytes that are in the window from `pos` on.
    fn buffered(&self, pos: u64) -> &[u8] {
        let skip = pos.checked_sub(self.at).and_then(|skip| usize::try_from(skip).ok());
        skip.and_then(|skip| self.window.get(skip..)).unwrap_or(&[])
    }

    /// Up to `count` bytes from `pos`, fewer only at the end of the file.
    fn peek(&mut self, pos: u64, count: usize) -> io::Result<&[u8]> {
        let count = count.min(self.length.saturating_sub(pos).min(usize::MAX as u64) as usize);
        if self.buffered(pos).len() < count {
            // Keep what is there, and read on from its end.
            let kept = self.buffered(pos).len();
            let mut window = std::mem::take(&mut self.window);
            window.drain(..window.len() - kept);
            let from = pos + kept as u64;
            let left = self.length.saturating_sub(from).min((WINDOW.max(count) - kept) as u64);
            self.at = pos;
            self.fetch(from, left, &mut window)?;
            self.window = window;
        }
        let bytes = self.buffered(pos);
        Ok(&bytes[..count.min(bytes.len())])
    }

    /// Like [`Reader::element`], but leaves the window where it is: for a look at
    /// another place.
    fn probe(&mut self, pos: u64, limit: u64) -> io::Result<Option<Span>> {
        let count = self.length.saturating_sub(pos).min(HEADER as u64);
        if self.buffered(pos).len() as u64 >= count {
            return self.element(pos, limit);
        }
        let mut bytes = Vec::with_capacity(HEADER);
        self.fetch(pos, count, &mut bytes)?;
        Ok(header(&bytes, pos, limit))
    }

    /// The element at `pos`, or nothing if there is none before `limit`. One
    /// that runs past the end of the file ends there.
    fn element(&mut self, pos: u64, limit: u64) -> io::Result<Option<Span>> {
        Ok(header(self.peek(pos, HEADER)?, pos, limit))
    }

    /// Where there is something to play again at or after `pos`, or `limit`.
    fn next_start(&mut self, mut pos: u64, limit: u64) -> io::Result<u64> {
        // As many bytes of the next part as it takes to see one.
        const HEAD: usize = 16;
        self.damaged = true;
        while pos < limit {
            let left = usize::try_from(limit - pos).unwrap_or(usize::MAX);
            if self.peek(pos, HEAD)?.is_empty() {
                break;
            }
            let bytes = self.buffered(pos);
            let bytes = &bytes[..bytes.len().min(left)];
            if let Some(at) = (0..bytes.len()).find(|&at| starts_again(&bytes[at..])) {
                return Ok(pos + at as u64);
            }
            if bytes.len() <= HEAD {
                break;
            }
            pos += (bytes.len() - HEAD) as u64;
        }
        Ok(limit)
    }

    /// The bytes of a small element.
    fn load(&mut self, start: u64, end: u64) -> Result<Vec<u8>> {
        if end - start > LARGEST_HEADER {
            return Err(Error::Truncated("header"));
        }
        Ok(self.peek(start, (end - start) as usize).map_err(failed)?.to_vec())
    }

    fn uint(&mut self, element: &Span) -> Result<u64> {
        let end = element.end.min(element.start + 8);
        let bytes = self.load(element.start, end)?;
        Ok(bytes.iter().fold(0, |value, &b| value << 8 | u64::from(b)))
    }
}

/// Reads the header of an element out of its first bytes.
fn header(bytes: &[u8], pos: u64, limit: u64) -> Option<Span> {
    let id_len = bytes.first()?.leading_zeros() as usize + 1;
    if pos >= limit || id_len > 4 || bytes.len() <= id_len {
        return None;
    }
    let id = bytes[..id_len].iter().fold(0, |id, &b| id << 8 | u32::from(b));
    let size_len = bytes[id_len].leading_zeros() as usize + 1;
    let (size, _) = read_vint_unsigned(bytes, id_len).ok()?;
    let start = pos + (id_len + size_len) as u64;
    if start > limit {
        return None;
    }
    let known = size != (1 << (7 * size_len)) - 1;
    let end = if known { start.saturating_add(size).min(limit) } else { limit };
    let cut = known && end - start < size;
    Some(Span { id, pos, start, end, known, cut })
}

fn failed(error: io::Error) -> Error {
    Error::Io(error.to_string())
}

/// Whether an element belongs to the segment, and so ends a cluster of unknown
/// size.
pub(super) fn belongs_to_segment(id: u32) -> bool {
    matches!(
        id,
        ID_CLUSTER | ID_CUES | ID_INFO | ID_TRACKS | ID_SEEK_HEAD | ID_TAGS | ID_CHAPTERS
            | ID_ATTACHMENTS | ID_SEGMENT | ID_EBML
    )
}

/// Whether this can be next in a segment after a cluster or anything else.
pub(super) fn known_in_segment(id: u32) -> bool {
    belongs_to_segment(id) || matches!(id, ID_VOID | ID_CRC)
}

/// Whether RFC 9559, 5.1.3 has this in a cluster: time, position, sizes, blocks
/// of all kinds, silent tracks; or anything can have it.
pub(super) fn belongs_to_cluster(id: u32) -> bool {
    matches!(
        id,
        ID_CLUSTER_TIMESTAMP | ID_SIMPLE_BLOCK | ID_BLOCK_GROUP | 0xA7 | 0xAB | 0xAF | 0x5854 | ID_VOID | ID_CRC
    )
}

/// Whether a cluster starts here, or what is needed to play one. Any four bytes
/// can be in a frame by chance, so look at its first child as well.
pub(super) fn starts_again(bytes: &[u8]) -> bool {
    let Some(&[a, b, c, d, size, ..]) = bytes.get(..5) else {
        return false;
    };
    let first = bytes.get(5 + size.leading_zeros() as usize);
    // A checksum can always be first.
    match u32::from_be_bytes([a, b, c, d]) {
        // The time has to be there, and RFC 9559, 5.1.3.1 wants it before the
        // blocks; its position and the size of the one before are no blocks.
        ID_CLUSTER => matches!(first, Some(0xBF | 0xE7 | 0xA7 | 0xAB)),
        ID_TRACKS => matches!(first, Some(0xBF | 0xAE)),
        // The scale, the duration, names, dates and numbers of segments.
        ID_INFO => matches!(first, Some(0xBF | 0x2A | 0x3C | 0x3E | 0x44 | 0x4D | 0x57 | 0x73 | 0x7B)),
        _ => false,
    }
}

impl IndexedMovie {
    pub fn open_file(file: File) -> Result<IndexedMovie> {
        IndexedMovie::open(Box::new(file))
    }

    pub fn open_bytes(data: Vec<u8>) -> Result<IndexedMovie> {
        IndexedMovie::open(Box::new(Cursor::new(data)))
    }

    pub fn open(mut source: Box<dyn Source>) -> Result<IndexedMovie> {
        let length = source.seek(SeekFrom::End(0)).map_err(failed)?;
        let mut reader = Reader::new(source, length);
        if !is_mkv(reader.peek(0, 4).map_err(failed)?) {
            return Err(Error::NotMkv);
        }
        let ebml = reader.element(0, length).map_err(failed)?.ok_or(Error::NotMkv)?;
        // A file with the headers alone, for the other parser, which has limits
        // for the tracks.
        let mut head = reader.load(0, ebml.end)?;
        let mut places = Vec::new();
        let mut tracks = 0;
        let mut budget = MAX_PRIVATES;
        let mut pos = ebml.end;
        while let Some(segment) = reader.element(pos, length).map_err(failed)? {
            if matches!(segment.id, ID_VOID | ID_EBML) {
                pos = segment.end;
                continue;
            }
            if segment.id != ID_SEGMENT {
                break;
            }
            let (more, end) =
                index_segment(&mut reader, &segment, tracks, &mut head, &mut places, &mut budget)?;
            tracks += more;
            pos = end;
        }
        let head = OwnedMovie::open(head)?;
        Ok(IndexedMovie {
            decoders: FrameDecoders::new(head.tracks().len(), length),
            length,
            head,
            places,
            source: reader.source,
            damaged: reader.damaged,
        })
    }

    pub fn tracks(&self) -> &[Track<'_>] {
        self.head.tracks()
    }

    pub fn duration_ns(&self) -> Option<f64> {
        self.head.duration_ns()
    }

    pub fn video_track(&self) -> Option<&Track<'_>> {
        self.head.video_track()
    }

    pub fn audio_track(&self) -> Option<&Track<'_>> {
        self.head.audio_track()
    }

    pub fn track_index(&self, number: u64) -> Option<usize> {
        self.head.track_index(number)
    }

    /// Whether a part of the file could not be read and is left out.
    pub fn is_damaged(&self) -> bool {
        self.damaged
    }

    /// See [`Movie::frame_decoder`]. Only for who reads the places without
    /// [`IndexedMovie::read`].
    pub fn frame_decoder(&self, track: usize) -> Result<FrameDecoder> {
        let track = self.tracks().get(track).ok_or(Error::Truncated("track list"))?;
        FrameDecoder::new(&track.encodings, self.length)
    }

    /// What it reads from, for someone who knows the places.
    pub fn into_source(self) -> Box<dyn Source> {
        self.source
    }

    /// Every sample, in the order of the file.
    pub fn places(&self) -> &[Place] {
        &self.places
    }

    /// Reads the sample with this index, and gives the frame it was before it was
    /// written.
    pub fn read(&mut self, index: usize) -> io::Result<Vec<u8>> {
        let place = *self.places.get(index).ok_or(io::ErrorKind::InvalidInput)?;
        self.source.seek(SeekFrom::Start(place.offset))?;
        // It was inside the file when that was opened.
        let mut data = vec![0; place.size];
        self.source.read_exact(&mut data)?;
        let track = &self.head.tracks()[place.track];
        let frame = self.decoders.decode(track, place.track, place.offset, data);
        frame.map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))
    }
}

/// Appends the headers of a segment to `head` and its samples to `places`, and
/// returns how many tracks it has and where it ends. `base` is how many there were
/// before.
fn index_segment(
    reader: &mut Reader,
    segment: &Span,
    base: usize,
    head: &mut Vec<u8>,
    places: &mut Vec<Place>,
    budget: &mut Budget,
) -> Result<(usize, u64)> {
    let mut children = Vec::new();
    let mut clusters = Vec::new();
    let mut pos = segment.start;
    while pos < segment.end {
        let child = match reader.probe(pos, segment.end).map_err(failed)? {
            Some(child) if known_in_segment(child.id) || !child.cut => child,
            // Damage. Everything else that is of use is in the clusters.
            _ => {
                pos = reader.next_start(pos + 1, segment.end).map_err(failed)?;
                continue;
            }
        };
        // One of unknown size ends where the next one starts (RFC 8794, 6.2).
        if !segment.known && matches!(child.id, ID_EBML | ID_SEGMENT) {
            break;
        }
        pos = child.end;
        match child.id {
            ID_INFO | ID_TRACKS => {
                if (head.len() + children.len()) as u64 + (child.end - child.pos) > LARGEST_HEADER {
                    return Err(Error::Truncated("header"));
                }
                children.extend(reader.load(child.pos, child.end)?);
            }
            ID_CLUSTER => {
                if clusters.len() == most(reader.length) {
                    return Err(Error::Truncated("cluster list, which is too long for the file"));
                }
                let (end, next) = cluster_end(reader, &child, segment.end).map_err(failed)?;
                // What is read of it and what is next are never the same.
                debug_assert!(child.start <= end && end <= next && child.pos < next);
                reader.damaged |= child.cut;
                clusters.push(Span { end, ..child });
                pos = next;
            }
            _ => {}
        }
    }
    let mut size = (1u64 << 56 | children.len() as u64).to_be_bytes().to_vec();
    head.extend(ID_SEGMENT.to_be_bytes());
    head.append(&mut size);
    let start = head.len();
    head.extend(children);

    // The tracks and the time scale may come after the clusters.
    let mut described = Movie {
        doc_type: String::new(),
        timestamp_scale_ns: 1_000_000,
        duration_ns: None,
        tracks: Vec::new(),
        samples: Vec::new(),
        cues: Vec::new(),
        length: head.len(),
        private_budget: *budget,
    };
    let whole = Elem { pos: start, id: ID_SEGMENT, size: UNKNOWN_SIZE, start, end: head.len() };
    parse_segment(head, &whole, &mut described)?;
    *budget = described.private_budget;
    for cluster in clusters {
        index_cluster(reader, &cluster, base, &described, places)?;
    }
    Ok((described.tracks.len(), pos.min(segment.end)))
}

/// Where a cluster ends, and where to read on. Its size says so unless it is
/// unknown or something else is in that place than there can be.
fn cluster_end(reader: &mut Reader, cluster: &Span, limit: u64) -> io::Result<(u64, u64)> {
    let follows = |reader: &mut Reader, pos: u64| {
        let next = reader.probe(pos, limit)?;
        io::Result::Ok(pos == limit || next.is_some_and(|next| known_in_segment(next.id)))
    };
    if cluster.known && !cluster.cut && follows(reader, cluster.end)? {
        return Ok((cluster.end, cluster.end));
    }
    let mut pos = cluster.start;
    let mut last = pos;
    while let Some(child) = reader.element(pos, cluster.end)? {
        if belongs_to_segment(child.id) {
            return Ok((pos, pos));
        }
        // Nothing in a cluster can be of unknown size, and something unknown has
        // to be followed by something known (RFC 8794, 6.2).
        if child.cut || !child.known {
            break;
        }
        if !belongs_to_cluster(child.id) {
            let next = reader.element(child.end, cluster.end)?;
            let known = next.is_some_and(|e| belongs_to_cluster(e.id) || belongs_to_segment(e.id));
            if !known && child.end < cluster.end {
                break;
            }
        }
        last = pos;
        pos = child.end;
    }
    if follows(reader, pos)? {
        return Ok((pos, pos));
    }
    // The size of the last one can be what is wrong, and cover what comes next.
    // Then that is not a part of this cluster.
    let next = reader.next_start(last + 1, limit)?;
    Ok((pos.min(next), next))
}

fn index_cluster(
    reader: &mut Reader,
    cluster: &Span,
    base: usize,
    movie: &Movie,
    places: &mut Vec<Place>,
) -> Result<()> {
    let mut units = 0;
    let mut pos = cluster.start;
    while let Some(child) = reader.element(pos, cluster.end).map_err(failed)? {
        pos = child.end;
        if places.len() > most(reader.length) {
            return Err(Error::Truncated("sample list, which is too long for the file"));
        }
        match child.id {
            ID_CLUSTER_TIMESTAMP => units = reader.uint(&child)? as i64,
            _ if child.cut && child.id == ID_SIMPLE_BLOCK => reader.damaged = true,
            ID_SIMPLE_BLOCK => index_block(reader, &child, units, None, 0, base, movie, places)?,
            ID_BLOCK_GROUP => {
                let (mut block, mut duration_ns, mut padding) = (None, None, 0);
                let mut at = child.start;
                while let Some(field) = reader.element(at, child.end).map_err(failed)? {
                    at = field.end;
                    match field.id {
                        ID_BLOCK if !field.cut => block = Some(field),
                        ID_BLOCK_DURATION => {
                            let value = reader.uint(&field)?;
                            duration_ns = Some(value.saturating_mul(movie.timestamp_scale_ns));
                        }
                        ID_DISCARD_PADDING => {
                            let end = field.end.min(field.start + 8);
                            let bytes = reader.load(field.start, end)?;
                            let shift = 64 - 8 * bytes.len() as u32;
                            let value = bytes.iter().fold(0, |v: u64, &b| v << 8 | u64::from(b));
                            padding = value.checked_shl(shift).map_or(0, |v| v as i64 >> shift);
                        }
                        _ => {}
                    }
                }
                if let Some(block) = block {
                    index_block(reader, &block, units, duration_ns, padding, base, movie, places)?;
                }
            }
            _ => {}
        }
    }
    reader.damaged |= pos < cluster.end;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn index_block(
    reader: &mut Reader,
    block: &Span,
    units: i64,
    duration_ns: Option<u64>,
    padding: i64,
    base: usize,
    movie: &Movie,
    places: &mut Vec<Place>,
) -> Result<()> {
    let Ok(length) = usize::try_from(block.end - block.start) else {
        return Ok(());
    };
    // Its header is at most twelve bytes, but with lacing it has a size of up
    // to any length for each of 256 frames.
    let mut wanted = 32;
    loop {
        let bytes = reader.peek(block.start, wanted.min(length)).map_err(failed)?;
        let frames = parse_frames(bytes, length, units, duration_ns, padding, &movie.tracks, movie.timestamp_scale_ns);
        match frames {
            Frames::Found(frames) => {
                places.extend(frames.into_iter().map(|frame| Place {
                    track: base + frame.track,
                    offset: block.start + frame.start as u64,
                    size: frame.size,
                    pts_ns: frame.pts_ns,
                    duration_ns: frame.duration_ns,
                    keyframe: frame.keyframe,
                    discardable: frame.discardable,
                    discard_padding_ns: frame.discard_padding_ns,
                }));
                return Ok(());
            }
            Frames::Short if wanted < length.min(1 << 20) => wanted *= 16,
            _ => return Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    /// Counts what is read.
    struct Counted(Cursor<Vec<u8>>, Arc<AtomicU64>);

    impl Read for Counted {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
    }

    impl Seek for Counted {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.0.seek(to)
        }
    }

    /// The samples and how often the file was read, in all.
    fn open(file: &[u8]) -> (Result<Vec<Place>>, f64) {
        let read = Arc::new(AtomicU64::new(0));
        let movie = IndexedMovie::open(Box::new(Counted(Cursor::new(file.to_vec()), read.clone())));
        let times = read.load(Ordering::Relaxed) as f64 / file.len() as f64;
        (movie.map(|movie| movie.places), times)
    }

    fn elem(id: u32, size: Option<u64>, body: &[u8]) -> Vec<u8> {
        let id = id.to_be_bytes();
        let size = size.map_or(u64::MAX >> 7, |size| size) | 1 << 56;
        let from = id.iter().position(|&b| b != 0).unwrap_or(0);
        [&id[from..], &size.to_be_bytes(), body].concat()
    }

    fn whole(id: u32, body: &[u8]) -> Vec<u8> {
        elem(id, Some(body.len() as u64), body)
    }

    fn file(children: &[Vec<u8>]) -> Vec<u8> {
        let head = whole(ID_EBML, &whole(0x4282, b"webm"));
        let track = whole(ID_TRACKS, &whole(0xAE, &[whole(0xD7, &[1]), whole(0x83, &[1])].concat()));
        [head, whole(ID_SEGMENT, &[track, children.concat()].concat())].concat()
    }

    fn block(content: &[u8]) -> Vec<u8> {
        whole(ID_SIMPLE_BLOCK, &[&[0x81, 0, 0, 0x80][..], content].concat())
    }

    #[test]
    fn clusters_that_claim_the_rest_of_the_file_are_read_once() {
        let many = 40_000;
        let content = block(&[7; 100]);
        for size in [Some(1 << 40), None] {
            // Each one goes on to the end of the segment, or has no size.
            let clusters = elem(ID_CLUSTER, size, &content).repeat(many);
            let (places, times) = open(&file(&[clusters]));
            let places = places.unwrap();
            // Where the next one starts says more than the size.
            assert_eq!(places.len(), many);
            assert!(times < 3.0, "{times}");
        }
        // Groups that claim more than their cluster has.
        let group = elem(ID_BLOCK_GROUP, Some(1 << 30), &whole(ID_BLOCK, &[0x81, 0, 0, 0, 1]));
        let clusters = whole(ID_CLUSTER, &group.repeat(3)).repeat(many);
        let (places, times) = open(&file(&[clusters]));
        assert_eq!(places.unwrap().len(), many);
        assert!(times < 3.0, "{times}");
        // Segments in the same way.
        let mut segments = file(&[]);
        segments.extend(elem(ID_SEGMENT, Some(1 << 50), &[]).repeat(many));
        let (places, times) = open(&segments);
        assert!(places.is_ok() && times < 3.0, "{times}");
    }

    /// Opens files of `n` and of `2 * n` parts, which may take no more than
    /// twice the work, and returns how often the larger one was read.
    fn doubled(name: &str, n: usize, make: &dyn Fn(usize) -> Vec<u8>) -> (usize, f64) {
        let run = |n| {
            let file = make(n);
            let (places, times) = open(&file);
            (places.unwrap().len(), times, times * file.len() as f64)
        };
        let (small, large) = (run(n), run(2 * n));
        assert!(large.2 < 2.2 * small.2 + 1e5, "{name}: {small:?} {large:?}");
        (large.0, large.1)
    }

    #[test]
    fn damage_does_not_make_it_read_more_than_a_few_times() {
        let time = whole(ID_CLUSTER_TIMESTAMP, &[1]);
        let small = |size: Option<u64>, content: &[u8]| {
            elem(ID_CLUSTER, size, &[&time[..], content].concat())
        };
        let one = block(&[7; 20]);
        // Junk between clusters, so that it looks for the next one every time.
        let junk = |n: usize| file(&[[&[0; 5][..], &small(Some(43), &one)].concat().repeat(n)]);
        let (found, times) = doubled("junk", 20_000, &junk);
        assert!(found == 40_000 && times < 3.0, "{found} {times}");
        // Clusters that end in the block of the next one, or at some place far on.
        for size in [50, 2000, 1_000_000, 1 << 40] {
            let make = |n: usize| file(&[small(Some(size), &one).repeat(n)]);
            let (found, times) = doubled("ends", 20_000, &make);
            assert!(found == 40_000 && times < 4.5, "{size}: {found} {times}");
        }
        // No size at all, in a row.
        let unknown = |n: usize| file(&[small(None, &one).repeat(n)]);
        let (found, times) = doubled("unknown", 20_000, &unknown);
        assert!(found == 40_000 && times < 3.0, "{found} {times}");
        // Block groups in clusters that all end in the same place, with a byte
        // of junk before it.
        let nested = |n: usize| {
            let mut tail = [&one[..], &[0]].concat();
            for _ in 0..n {
                let group = elem(ID_BLOCK_GROUP, Some(tail.len() as u64), &[]);
                let cluster = elem(ID_CLUSTER, None, &[&time[..], &group].concat());
                tail.splice(0..0, cluster);
            }
            file(&[tail])
        };
        let (_, times) = doubled("nested", 2000, &nested);
        assert!(times < 4.5, "{times}");
    }

    #[test]
    fn a_file_without_damage_is_read_about_once() {
        for (size, count) in [(200, 50_000), (5_000, 2_000), (400_000, 30)] {
            let cluster = |_| {
                let blocks = block(&vec![9; size]).repeat(50.min(count));
                whole(ID_CLUSTER, &[whole(ID_CLUSTER_TIMESTAMP, &[1]), blocks].concat())
            };
            let clusters: Vec<_> = (0..count / 50.min(count)).map(cluster).collect();
            let source = Cursor::new(file(&clusters));
            let movie = IndexedMovie::open(Box::new(source)).unwrap();
            assert!(!movie.is_damaged() && movie.places.len() == count);
            let (_, times) = open(&file(&clusters));
            assert!(times < 1.1, "{size}: {times}");
        }
    }

    #[test]
    fn whole_files_have_every_sample() {
        let cluster = |time: u8, sizes: &[usize]| {
            let blocks: Vec<u8> = sizes.iter().flat_map(|&n| block(&vec![9; n])).collect();
            whole(ID_CLUSTER, &[whole(ID_CLUSTER_TIMESTAMP, &[time]), blocks].concat())
        };
        // Blocks larger than what is read at once, too.
        let file = file(&[cluster(1, &[1, 300_000, 2]), cluster(2, &[900_000]), cluster(3, &[4; 5])]);
        let (places, times) = open(&file);
        let places = places.unwrap();
        let sizes: Vec<usize> = places.iter().map(|place| place.size).collect();
        assert_eq!(sizes, [1, 300_000, 2, 900_000, 4, 4, 4, 4, 4]);
        assert!(places.iter().all(|place| file[place.offset as usize] == 9));
        assert_eq!(places.iter().map(|place| place.pts_ns / 1_000_000).collect::<Vec<_>>(), [1, 1, 1, 2, 3, 3, 3, 3, 3]);
        assert!(times < 3.0, "{times}");
        // Cut off anywhere, the samples before that are still there.
        for length in (0..file.len()).step_by(997) {
            let found = open(&file[..length]).0.map_or(0, |found| found.len());
            assert!(found <= places.len());
        }
    }

    #[test]
    fn lists_are_no_longer_than_a_file_can_mean() {
        let empty = whole(ID_CLUSTER, &[]).repeat(1_100_000);
        assert!(open(&file(&[empty])).0.is_ok());
        let laced = whole(ID_SIMPLE_BLOCK, &[&[0x81, 0, 0, 0x82, 255][..], &[0; 255]].concat());
        let many = whole(ID_CLUSTER, &laced.repeat(6000));
        assert!(open(&file(&[many])).0.is_err());
    }
}
