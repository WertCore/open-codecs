//! A Matroska file that stays where it is: only its headers and the place of
//! each sample are kept, and samples are read when they are needed.

use std::fs::File;
use std::io::{self, Cursor, Read, Seek, SeekFrom};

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
}

/// Bytes read around a place that is looked at. The blocks are all over the
/// file, and reading it in large pieces is faster than going to each.
const WINDOW: usize = 256 << 10;
/// More than any description of tracks has.
const LARGEST_HEADER: u64 = 64 << 20;
const ID_VOID: u32 = 0xEC;
const ID_TAGS: u32 = 0x1254_C367;
const ID_CHAPTERS: u32 = 0x1043_A770;
const ID_ATTACHMENTS: u32 = 0x1941_A469;

/// An element: where it starts, where its content starts and ends, and whether
/// its size is known.
#[derive(Clone, Copy)]
struct Span {
    id: u32,
    pos: u64,
    start: u64,
    end: u64,
    known: bool,
}

/// The most samples of a file that is not in memory: a day of video and sound, in
/// 600 MB.
const MAX_PLACES: usize = 8_000_000;

/// [`max_samples`], with an end for files of any size.
fn most(length: u64) -> usize {
    max_samples(usize::try_from(length).unwrap_or(usize::MAX)).min(MAX_PLACES)
}

struct Reader {
    source: Box<dyn Source>,
    length: u64,
    window: Vec<u8>,
    at: u64,
}

impl Reader {
    /// Up to `count` bytes from `pos`, fewer only at the end of the file.
    fn peek(&mut self, pos: u64, count: usize) -> io::Result<&[u8]> {
        let count = count.min(self.length.saturating_sub(pos).min(usize::MAX as u64) as usize);
        let inside = pos >= self.at && pos + count as u64 <= self.at + self.window.len() as u64;
        if !inside {
            let left = self.length.saturating_sub(pos).min(WINDOW as u64) as usize;
            self.window.clear();
            self.at = pos;
            self.source.seek(SeekFrom::Start(pos))?;
            let mut source = self.source.by_ref().take(left.max(count) as u64);
            source.read_to_end(&mut self.window)?;
        }
        let start = (pos - self.at) as usize;
        let end = (start + count).min(self.window.len());
        Ok(self.window.get(start..end).unwrap_or(&[]))
    }

    /// The element at `pos`, or nothing if there is none before `limit`. One
    /// that runs past the end of the file ends there.
    fn element(&mut self, pos: u64, limit: u64) -> io::Result<Option<Span>> {
        let bytes = self.peek(pos, 12)?;
        let Some(id_len) = bytes.first().map(|b| b.leading_zeros() as usize + 1) else {
            return Ok(None);
        };
        if pos >= limit || id_len > 4 || bytes.len() <= id_len {
            return Ok(None);
        }
        let id = bytes[..id_len].iter().fold(0, |id, &b| id << 8 | u32::from(b));
        let size_len = bytes[id_len].leading_zeros() as usize + 1;
        let Ok((size, _)) = read_vint_unsigned(bytes, id_len) else {
            return Ok(None);
        };
        let start = pos + (id_len + size_len) as u64;
        if start > limit {
            return Ok(None);
        }
        let known = size != (1 << (7 * size_len)) - 1;
        let end = if known { start.saturating_add(size).min(limit) } else { limit };
        Ok(Some(Span { id, pos, start, end, known }))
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

fn failed(error: io::Error) -> Error {
    Error::Io(error.to_string())
}

/// Whether an element belongs to the segment, and so ends a cluster of unknown
/// size.
fn ends_cluster(id: u32) -> bool {
    matches!(
        id,
        ID_CLUSTER | ID_CUES | ID_INFO | ID_TRACKS | ID_SEEK_HEAD | ID_TAGS | ID_CHAPTERS
            | ID_ATTACHMENTS | ID_SEGMENT | ID_EBML
    )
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
        let mut reader = Reader { source, length, window: Vec::new(), at: 0 };
        if !is_mkv(reader.peek(0, 4).map_err(failed)?) {
            return Err(Error::NotMkv);
        }
        let ebml = reader.element(0, length).map_err(failed)?.ok_or(Error::NotMkv)?;
        // A file with the headers alone, for the other parser, which has limits
        // for the tracks.
        let mut head = reader.load(0, ebml.end)?;
        let mut places = Vec::new();
        let mut tracks = 0;
        let mut pos = ebml.end;
        while let Some(segment) = reader.element(pos, length).map_err(failed)? {
            if segment.id == ID_VOID {
                pos = segment.end;
                continue;
            }
            if segment.id != ID_SEGMENT {
                break;
            }
            tracks += index_segment(&mut reader, &segment, tracks, &mut head, &mut places)?;
            pos = segment.end;
        }
        Ok(IndexedMovie {
            head: OwnedMovie::open(head)?,
            places,
            source: reader.source,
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

    /// Every sample, in the order of the file.
    pub fn places(&self) -> &[Place] {
        &self.places
    }

    /// Reads the sample with this index.
    pub fn read(&mut self, index: usize) -> io::Result<Vec<u8>> {
        let place = self.places.get(index).ok_or(io::ErrorKind::InvalidInput)?;
        self.source.seek(SeekFrom::Start(place.offset))?;
        // It was inside the file when that was opened.
        let mut data = vec![0; place.size];
        self.source.read_exact(&mut data)?;
        Ok(data)
    }
}

/// Appends the headers of a segment to `head` and its samples to `places`, and
/// returns how many tracks it has. `base` is how many there were before.
fn index_segment(
    reader: &mut Reader,
    segment: &Span,
    base: usize,
    head: &mut Vec<u8>,
    places: &mut Vec<Place>,
) -> Result<usize> {
    let mut children = Vec::new();
    let mut clusters = Vec::new();
    let mut pos = segment.start;
    while let Some(child) = reader.element(pos, segment.end).map_err(failed)? {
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
                clusters.push(child);
                if !child.known {
                    // Its end is where the next one starts.
                    pos = skip_children(reader, &child)?;
                    if let Some(cluster) = clusters.last_mut() {
                        cluster.end = pos;
                    }
                }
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
    };
    let whole = Elem { pos: start, id: ID_SEGMENT, size: UNKNOWN_SIZE, start, end: head.len() };
    parse_segment(head, &whole, &mut described)?;
    for cluster in clusters {
        index_cluster(reader, &cluster, base, &described, places)?;
    }
    Ok(described.tracks.len())
}

fn skip_children(reader: &mut Reader, cluster: &Span) -> Result<u64> {
    let mut pos = cluster.start;
    while let Some(child) = reader.element(pos, cluster.end).map_err(failed)? {
        if ends_cluster(child.id) {
            break;
        }
        pos = child.end;
    }
    // Without a next element, what is left cannot be understood.
    let next = reader.element(pos, cluster.end).map_err(failed)?;
    Ok(if next.is_some() { pos } else { cluster.end })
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
            ID_SIMPLE_BLOCK => index_block(reader, &child, units, None, 0, base, movie, places)?,
            ID_BLOCK_GROUP => {
                let (mut block, mut duration_ns, mut padding) = (None, None, 0);
                let mut at = child.start;
                while let Some(field) = reader.element(at, child.end).map_err(failed)? {
                    at = field.end;
                    match field.id {
                        ID_BLOCK => block = Some(field),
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
            // With a size, the others are in the first one, where they have no
            // meaning.
            assert_eq!(places.len(), if size.is_some() { 1 } else { many });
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
