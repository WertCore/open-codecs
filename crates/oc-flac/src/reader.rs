//! Finds the frames of a FLAC file.
//!
//! A frame does not say how long it is, so the next one is found by decoding it.
//! After damage the sync code is looked for, and a frame is one if its header and
//! both of its checksums are right.

use std::io::{self, Read, Seek, SeekFrom};

use crate::metadata::{seek_points, BlockHeader, BlockKind, Comments, SeekPoint};
use crate::{frame, Decoder, Error, FrameHeader, StreamInfo};

/// A metadata block and where its contents are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub kind: BlockKind,
    pub offset: u64,
    pub length: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub header: FrameHeader,
    /// The number of its first sample, as the header says.
    pub sample: u64,
}

/// What [`Reader::next`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Frame(Frame),
    /// No frame could be read from `offset` on.
    Damage {
        offset: u64,
        error: Error,
        /// Samples per channel that are missing between the frames before and
        /// after, or 0 if the numbers in them cannot be trusted.
        lost: u64,
    },
    /// Another FLAC file goes on here, and [`Reader::info`] and the others are
    /// about that now.
    Stream,
}

/// STREAMINFO has 24 bits for the size of a frame.
const MAX_FRAME: usize = (1 << 24) - 1;
/// What is read of a file at once.
const CHUNK: usize = 64 << 10;

/// A part of the file.
struct Window<R> {
    source: R,
    /// Nothing is read from here on.
    end: u64,
    data: Vec<u8>,
    /// Where `data` starts, and the source is behind it. Nothing if that is not
    /// so.
    offset: Option<u64>,
}

impl<R: Read + Seek> Window<R> {
    /// The bytes from `offset` on: at least `size`, or all there are.
    fn at(&mut self, offset: u64, size: usize) -> io::Result<&[u8]> {
        let held = self.offset.and_then(|start| offset.checked_sub(start));
        let held = held.filter(|&skip| skip <= self.data.len() as u64);
        let mut skip = held.unwrap_or(0) as usize;
        if held.is_none() {
            self.data.clear();
            self.source.seek(SeekFrom::Start(offset))?;
            self.offset = Some(offset);
        }
        if self.data.len() - skip < size {
            self.data.copy_within(skip.., 0);
            self.data.truncate(self.data.len() - skip);
            self.offset = Some(offset);
            skip = 0;
            let left = self.end.saturating_sub(offset + self.data.len() as u64);
            let more = (size - self.data.len()).max(CHUNK) as u64;
            let more = more.min(left) as usize;
            self.data.reserve(more);
            let source = &mut self.source;
            source.take(more as u64).read_to_end(&mut self.data)?;
        }
        Ok(&self.data[skip..])
    }

    /// Some bytes at `offset`, for places far apart: no more than that are read.
    fn part(&mut self, offset: u64, size: usize) -> io::Result<Vec<u8>> {
        let held = self.offset.and_then(|start| offset.checked_sub(start));
        if let Some(part) = held.and_then(|skip| self.data.get(usize::try_from(skip).ok()?..)) {
            if part.len() >= size {
                return Ok(part[..size].to_vec());
            }
        }
        let size = self.end.saturating_sub(offset).min(size as u64);
        let mut part = Vec::new();
        self.source.seek(SeekFrom::Start(offset))?;
        (&mut self.source).take(size).read_to_end(&mut part)?;
        // What is held stays, and the source goes back to its end.
        if let Some(start) = self.offset {
            self.source
                .seek(SeekFrom::Start(start + self.data.len() as u64))?;
        }
        Ok(part)
    }

    fn forget(&mut self) {
        self.data = Vec::new();
        self.offset = None;
    }
}

pub struct Reader<R> {
    window: Window<R>,
    length: u64,
    decoder: Decoder,
    blocks: Vec<Block>,
    channel_mask: Option<u32>,
    metadata_error: Option<Error>,
    /// The first frame.
    start: u64,
    /// The next one.
    at: u64,
    /// The sample that should follow, if there is a way to know.
    expected: Option<u64>,
    /// The size of all blocks of a stream with one, seen in a frame before the last.
    block_size: Option<u32>,
    /// Whether frames that say they have a fixed size are numbered by their first
    /// sample, as in old files with variable block sizes (RFC 9639, B.1).
    sample_numbers: bool,
    /// The number and the block size of the last frame, if nothing was lost since.
    last: Option<(u64, u32)>,
    /// What is read for a frame at first.
    size: usize,
    /// Work on what looked like frames and was not.
    wasted: u64,
    /// Whether to stay in this stream.
    seeking: bool,
    scratch: Vec<i32>,
}

impl<R: Read + Seek> Reader<R> {
    fn new(source: R, start: u64, end: u64, info: Option<StreamInfo>) -> Reader<R> {
        Reader {
            window: Window {
                source,
                end,
                data: Vec::new(),
                offset: None,
            },
            length: end,
            decoder: Decoder::new(info),
            blocks: Vec::new(),
            channel_mask: None,
            metadata_error: None,
            start,
            at: start,
            expected: None,
            block_size: None,
            sample_numbers: info.is_some_and(|info| info.min_block != info.max_block),
            last: None,
            size: 4096,
            wasted: 0,
            seeking: false,
            scratch: Vec::new(),
        }
    }

    /// Reads frames in a row that start at `start` and end before `end`, as in a WAVE
    /// file.
    pub fn of_frames(source: R, start: u64, end: u64, info: Option<StreamInfo>) -> Reader<R> {
        Reader {
            expected: Some(0),
            ..Reader::new(source, start.min(end), end, info)
        }
    }

    /// Opens a FLAC file, with ID3v2 tags before it or not, or a stream that starts
    /// within 64 KiB of its start with a frame. `None` if it is neither.
    pub fn open(mut source: R) -> io::Result<Option<Reader<R>>> {
        let length = source.seek(SeekFrom::End(0))?;
        let mut reader = Reader::new(source, 0, length, None);
        let (offset, blocks) = reader.signature(0)?;
        if let Some(blocks) = blocks {
            reader.metadata(blocks, true)?;
        } else {
            match reader.find(offset, offset.saturating_add(CHUNK as u64))? {
                Some((at, _)) => reader.start = at,
                None => return Ok(None),
            }
        }
        reader.at = reader.start;
        Ok(Some(reader))
    }

    /// Where the ID3v2 tags end that start at `offset`, and where the metadata blocks
    /// start if the signature follows.
    fn signature(&mut self, mut offset: u64) -> io::Result<(u64, Option<u64>)> {
        // Some files have two.
        for _ in 0..4 {
            let Some(size) = id3v2(&self.window.part(offset, 10)?) else {
                break;
            };
            offset += size;
        }
        let found = self.window.part(offset, 4)? == b"fLaC";
        Ok((offset, found.then_some(offset + 4)))
    }

    /// Reads the metadata from `offset` on, and sets where the frames start. If that
    /// is not where the blocks end, a search finds out, but only for the first file:
    /// what comes later is found by [`Reader::next`], which never goes back.
    fn metadata(&mut self, mut offset: u64, is_first: bool) -> io::Result<()> {
        self.blocks.clear();
        (self.channel_mask, self.metadata_error) = (None, None);
        (self.block_size, self.last, self.expected) = (None, None, Some(0));
        self.sample_numbers = false;
        let mut info = None;
        // Where the frames are looked for if they are not where they should be.
        let mut trusted = offset;
        let error = loop {
            let Ok(bytes) = self.window.part(offset, 4)?.try_into() else {
                break Some(Error::EndsEarly);
            };
            self.wasted += if is_first {
                0
            } else {
                BlockHeader::LENGTH as u64
            };
            if self.gave_up() {
                break Some(Error::Malformed("there are too many metadata blocks"));
            }
            let header = match BlockHeader::parse(bytes) {
                Ok(header) => header,
                Err(error) => break Some(error),
            };
            offset += 4;
            let (kind, length) = (header.kind, header.length);
            if offset + u64::from(length) > self.length {
                break Some(Error::Malformed("a metadata block is longer than the file"));
            }
            let block = Block {
                kind,
                offset,
                length,
            };
            match kind {
                BlockKind::StreamInfo if info.is_none() => {
                    let size = StreamInfo::LENGTH.min(length as usize);
                    match StreamInfo::parse(&self.window.part(offset, size)?) {
                        Ok(parsed) => info = Some(parsed),
                        Err(error) => self.metadata_error = Some(error),
                    }
                    trusted = offset + u64::from(length);
                }
                BlockKind::VorbisComment if self.channel_mask.is_none() => {
                    self.wasted += if is_first { 0 } else { u64::from(length) };
                    let bytes = self.window.part(offset, length as usize)?;
                    let comments = Comments::parse(&bytes).ok();
                    self.channel_mask = comments.and_then(|comments| comments.channel_mask());
                }
                _ => {}
            }
            self.blocks.push(block);
            offset += u64::from(length);
            if header.last {
                break None;
            }
        };
        self.metadata_error = self.metadata_error.or(error);
        self.decoder = Decoder::new(info);
        if let Some(info) = info {
            self.sample_numbers = info.min_block != info.max_block;
        }
        self.start = offset.min(self.length);
        let first = self.window.part(self.start, frame::MAX_LENGTH)?;
        if FrameHeader::parse(&first, self.decoder.info()).is_ok() {
            return Ok(());
        }
        if !is_first {
            self.start = trusted;
        } else if let Some((at, header)) = self.find(trusted, self.length)? {
            if at < self.start {
                self.start = trusted;
            }
            if header.number == 0 {
                // There is all of the sound, only the metadata is wrong.
                self.start = at;
                let wrong = Error::Malformed("the metadata does not end at a frame");
                self.metadata_error.get_or_insert(wrong);
            }
        }
        Ok(())
    }

    pub fn info(&self) -> Option<&StreamInfo> {
        self.decoder.info()
    }

    /// The speakers of the channels if the file says so; otherwise they are those
    /// of [`crate::metadata::default_mask`].
    pub fn channel_mask(&self) -> Option<u32> {
        self.channel_mask
    }

    /// What is wrong with the metadata, if that did not keep the sound from being
    /// found.
    pub fn metadata_error(&self) -> Option<Error> {
        self.metadata_error
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Where the reader is: at the next frame, or behind the last.
    pub fn offset(&self) -> u64 {
        self.at
    }

    /// Where the first frame is.
    pub fn sound_offset(&self) -> u64 {
        self.start
    }

    /// The first frame of the stream that can be decoded, wherever the reader is.
    pub fn first_frame(&mut self) -> io::Result<Option<Frame>> {
        let found = self.find(self.start, self.length)?;
        Ok(found.map(|(_, header)| Frame {
            header,
            sample: self.position(&header),
        }))
    }

    /// The contents of a metadata block, shorter if the file is.
    pub fn read_block(&mut self, block: &Block) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.window.forget();
        let source = &mut self.window.source;
        source.seek(SeekFrom::Start(block.offset))?;
        source.take(block.length.into()).read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    /// Decodes the next frame and appends its samples to `out`, interleaved, as
    /// integers of the bit depth in its header. `None` is the end of the sound;
    /// tags behind it are not looked at.
    pub fn next(&mut self, out: &mut Vec<i32>) -> io::Result<Option<Item>> {
        let start = out.len();
        let (header, size) = match self.decode(self.at, out)? {
            Ok(decoded) => decoded,
            Err(error) => return self.resync(error),
        };
        if let (false, Some((last, size)), Some(expected)) =
            (header.variable, self.last, self.expected)
        {
            // The second frame shows what is counted.
            if (last + 1 == header.number) != (expected == header.number) {
                self.sample_numbers = expected == header.number;
            }
            if last + 1 == header.number {
                self.block_size = Some(size);
            }
        }
        let sample = self.position(&header);
        if let (Some((last, _)), Some(expected)) = (self.last, self.expected) {
            let by_sample = header.variable || self.sample_numbers;
            let next = if by_sample { expected } else { last + 1 };
            let in_stream = self.total().map_or(true, |total| sample < total);
            if header.number > next && sample > expected && in_stream {
                out.truncate(start);
                self.go_to(self.at, Some(sample));
                return Ok(Some(Item::Damage {
                    offset: self.at,
                    error: Error::Malformed("frames are missing"),
                    lost: sample - expected,
                }));
            }
        }
        self.expected = Some(sample + u64::from(header.block_size));
        self.last = Some((header.number, header.block_size));
        self.at += size as u64;
        // Enough for a frame that is half as long again, without much to move.
        self.size = (self.size - self.size / 16).max(size + size / 2);
        Ok(Some(Item::Frame(Frame { header, sample })))
    }

    /// The first sample of a frame.
    fn position(&self, header: &FrameHeader) -> u64 {
        if header.variable || self.sample_numbers {
            return header.number;
        }
        let of_info = || self.info().map(|info| info.max_block);
        let size = self.block_size.or_else(of_info);
        // STREAMINFO can be wrong.
        let size = size.filter(|&size| size >= header.block_size);
        header.number * u64::from(size.unwrap_or(header.block_size))
    }

    fn decode(
        &mut self,
        at: u64,
        out: &mut Vec<i32>,
    ) -> io::Result<Result<(FrameHeader, usize), Error>> {
        let mut size = self.size.min(MAX_FRAME);
        loop {
            let data = self.window.at(at, size)?;
            let all = data.len() < size;
            // More than asked for may be there, which is as well.
            match self.decoder.decode(data, out) {
                Err(Error::EndsEarly) if !all && size < MAX_FRAME => {
                    size = (4 * size.max(data.len())).min(MAX_FRAME);
                }
                Ok(decoded) => return Ok(Ok(decoded)),
                Err(error) => {
                    if let Ok(header) = FrameHeader::parse(data, self.decoder.info()) {
                        let samples = header.block_size as usize * header.channels;
                        self.wasted += (4 * samples + size) as u64;
                    }
                    return Ok(Err(error));
                }
            }
        }
    }

    /// The first frame that starts in `from..to`.
    fn find(&mut self, from: u64, to: u64) -> io::Result<Option<(u64, FrameHeader)>> {
        let found = self.look(from, to, false)?;
        Ok(found.and_then(|(at, header)| Some((at, header?))))
    }

    /// The first frame that starts in `from..to`, or with `files` the start of another
    /// FLAC file, which has no frame header, if that comes first. This passes over the
    /// bytes once.
    fn look(
        &mut self,
        mut from: u64,
        to: u64,
        files: bool,
    ) -> io::Result<Option<(u64, Option<FrameHeader>)>> {
        while from < to && !self.gave_up() {
            // What starts before the end of the window has to be whole in it.
            let data = self.window.at(from, CHUNK)?;
            let all = data.len() < CHUNK;
            let starts = data.len() - if all { 0 } else { FILE_START };
            let mut at = 0;
            let mut frame = false;
            while let Some(next) = candidate(&data[at..]) {
                at += next;
                if at >= starts {
                    break;
                }
                if files && is_file(&data[at..]) {
                    let at = from + at as u64;
                    return Ok((at < to).then_some((at, None)));
                }
                frame = FrameHeader::parse(&data[at..], self.decoder.info()).is_ok();
                if frame {
                    break;
                }
                at += 1;
            }
            if !frame {
                self.wasted += starts as u64;
                if all {
                    break;
                }
                from += starts as u64;
                continue;
            }
            self.wasted += at as u64;
            let at = from + at as u64;
            if at >= to {
                break;
            }
            if let Ok((header, _)) = self.decode_scratch(at)? {
                return Ok(Some((at, Some(header))));
            }
            from = at + 1;
        }
        Ok(None)
    }

    /// Whether more bytes were passed over, or decoded in vain, than any damage makes
    /// necessary.
    fn gave_up(&self) -> bool {
        self.wasted / 16 > (4 << 20) + self.length
    }

    /// Goes on with the next frame after `self.at`, where `error` was found.
    fn resync(&mut self, error: Error) -> io::Result<Option<Item>> {
        let offset = self.at;
        let (file, _) = self.signature(offset)?;
        if is_file(&self.window.part(file, FILE_START)?) && !self.gave_up() {
            let lost = self.missing();
            if lost > 0 {
                self.expected = self.total();
                return Ok(Some(Item::Damage {
                    offset,
                    error: Error::EndsEarly,
                    lost,
                }));
            }
            if self.seeking {
                return Ok(None);
            }
            self.metadata(file + 4, false)?;
            self.at = self.start;
            return Ok(Some(Item::Stream));
        }
        let rest = self.window.at(offset, 128)?;
        let is_tag = [&b"TAG"[..], b"APETAGEX", b"ID3", b"LYRICSBEGIN"]
            .iter()
            .any(|tag| rest.starts_with(tag));
        if rest.is_empty() && self.missing() == 0 || is_tag && self.last.is_some() {
            self.at = self.length;
            return Ok(None);
        }
        let found = self.look(offset + 1, self.length, true)?;
        let lost = match found {
            Some((_, Some(header))) => {
                let (sample, total) = (self.position(&header), self.total());
                self.expected
                    .and_then(|expected| sample.checked_sub(expected))
                    .filter(|_| total.map_or(true, |total| sample < total))
                    .unwrap_or(0)
            }
            _ => self.missing(),
        };
        self.last = None;
        match found {
            Some((at, header)) => {
                self.at = at;
                let of_header = header.map(|header| self.position(&header));
                self.expected = of_header.or(self.total()).or(self.expected);
            }
            None => {
                self.at = self.length;
                self.expected = self.total().or(self.expected);
                if lost == 0 && self.total().is_some() {
                    // Something behind the last frame.
                    return Ok(None);
                }
            }
        }
        Ok(Some(Item::Damage {
            offset,
            error,
            lost,
        }))
    }

    fn total(&self) -> Option<u64> {
        self.info().and_then(|info| info.total)
    }

    /// Samples that should still come.
    fn missing(&self) -> u64 {
        let (total, expected) = (self.total(), self.expected);
        total.map_or(0, |total| total.saturating_sub(expected.unwrap_or(total)))
    }

    /// Goes to the frame with this sample, or if that is missing to the next. Returns
    /// the first sample of the frame, or `None` if there is none so late in the
    /// stream. That takes few reads, or if the frame is missing or the numbers do not
    /// go up, all frames from the start.
    pub fn seek(&mut self, sample: u64) -> io::Result<Option<u64>> {
        self.wasted = 0;
        self.seeking = true;
        let mut found = self.search(sample);
        // A frame too late may mean that the numbers led astray.
        let astray = matches!(found, Ok(found) if found.map_or(true, |start| start > sample));
        if astray && self.total().map_or(true, |total| sample < total) {
            self.go_to(self.start, None);
            found = self.walk(sample);
        }
        self.seeking = false;
        found
    }

    fn search(&mut self, sample: u64) -> io::Result<Option<u64>> {
        if self.last.is_none() || self.block_size.is_none() {
            // The first two frames show how they are numbered.
            self.go_to(self.start, None);
            for _ in 0..2 {
                self.scan()?;
            }
        }
        let Some((mut low, first)) = self.find(self.start, self.length)? else {
            return Ok(None);
        };
        let mut low_sample = self.position(&first);
        let mut high = self.length;
        if let (Some(point), next) = self.seek_points(sample)? {
            if let Ok((header, _)) = self.decode_scratch(point.offset)? {
                // Only if it is right.
                if self.position(&header) == point.sample {
                    (low_sample, low) = (point.sample, point.offset);
                    high = next.map_or(self.length, |next| next.offset);
                }
            }
        }
        while high.saturating_sub(low) > (CHUNK + 4 * self.size) as u64 && low_sample < sample {
            let middle = low + (high - low) / 2;
            match self.find(middle, high)? {
                Some((at, header)) if self.position(&header) <= sample => {
                    (low, low_sample) = (at, self.position(&header));
                }
                _ => high = middle,
            }
        }
        self.go_to(low, Some(low_sample));
        self.walk(sample)
    }

    /// Passes over frames up to the one with this sample.
    fn walk(&mut self, sample: u64) -> io::Result<Option<u64>> {
        loop {
            let (at, expected) = (self.at, self.expected);
            match self.scan()? {
                Some(Item::Frame(frame)) => {
                    if frame.sample + u64::from(frame.header.block_size) > sample {
                        self.go_to(at, expected);
                        return Ok(Some(frame.sample));
                    }
                }
                Some(_) => {}
                None => return Ok(None),
            }
        }
    }

    fn go_to(&mut self, at: u64, expected: Option<u64>) {
        self.at = at;
        self.expected = expected;
        self.last = None;
    }

    /// [`Reader::next`] without the samples.
    fn scan(&mut self) -> io::Result<Option<Item>> {
        let mut samples = std::mem::take(&mut self.scratch);
        samples.clear();
        let item = self.next(&mut samples);
        self.scratch = samples;
        item
    }

    fn decode_scratch(&mut self, at: u64) -> io::Result<Result<(FrameHeader, usize), Error>> {
        let mut samples = std::mem::take(&mut self.scratch);
        samples.clear();
        let decoded = self.decode(at, &mut samples);
        self.scratch = samples;
        decoded
    }

    /// The last seek point up to `sample` and the one after, with offsets from the
    /// start of the file. Points that are not in the file, or not in order, are left
    /// out.
    fn seek_points(&mut self, sample: u64) -> io::Result<(Option<SeekPoint>, Option<SeekPoint>)> {
        let mut blocks = self.blocks.iter();
        let Some(&block) = blocks.find(|block| block.kind == BlockKind::SeekTable) else {
            return Ok((None, None));
        };
        let table = self.read_block(&block)?;
        let total = self.total().unwrap_or(u64::MAX);
        let mut best: Option<SeekPoint> = None;
        for mut point in seek_points(&table) {
            let offset = self.start.checked_add(point.offset);
            let Some(offset) = offset.filter(|&offset| offset < self.length) else {
                continue;
            };
            point.offset = offset;
            let after = |best: SeekPoint| point.sample > best.sample && offset > best.offset;
            if point.sample >= total || !best.map_or(true, after) {
                continue;
            }
            if point.sample > sample {
                return Ok((best, Some(point)));
            }
            best = Some(point);
        }
        Ok((best, None))
    }
}

/// The bytes that [`is_file`] looks at, more than a frame header has.
const FILE_START: usize = 4 + BlockHeader::LENGTH + StreamInfo::LENGTH;

/// Whether a FLAC file starts here, strictly by the rules: with STREAMINFO.
fn is_file(data: &[u8]) -> bool {
    let header = data
        .get(4..8)
        .is_some_and(|h| h[0] & 0x7f == 0 && h[1..] == [0, 0, 34]);
    data.starts_with(b"fLaC")
        && header
        && data
            .get(8..FILE_START)
            .is_some_and(|info| StreamInfo::parse(info).is_ok())
}

/// Where a frame or a file could start next.
fn candidate(data: &[u8]) -> Option<usize> {
    data.windows(2)
        .position(|pair| pair[0] == 0xff && pair[1] & 0xfe == 0xf8 || pair == b"fL")
}

/// The size of an ID3v2 tag at the start of `data`, four times seven bits.
fn id3v2(data: &[u8]) -> Option<u64> {
    let header = data.get(..10)?;
    if !header.starts_with(b"ID3") {
        return None;
    }
    let size = header[6..]
        .iter()
        .fold(0, |size, &byte| size << 7 | u64::from(byte & 0x7f));
    let footer = if header[5] & 0x10 != 0 { 10 } else { 0 };
    Some(10 + size + footer)
}
