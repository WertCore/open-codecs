//! One elementary stream of a transport stream, read piece by piece: the payloads of
//! its PES packets one after the other, as if they were a file.
//!
//! In contrast to [`Movie`], which wants a whole and sound file, this takes what is
//! there and remembers that something is missing.

use std::collections::HashSet;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::*;

/// How many bytes of a file are looked at to find its tracks.
const TABLES: usize = 16 << 20;

/// The numbers that an elementary stream can have.
const PIDS: usize = 1 << 13;

/// So many different sections are read of the tables.
const MAX_SECTIONS: usize = 1024;

/// The length of a PES packet has 16 bits, but may be missing.
const MAX_PACKET: usize = 1 << 20;

/// Transport packets that are read at once.
const AT_ONCE: usize = 256;

/// Where the transport packets are in a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Framing {
    first: u64,
    stride: usize,
    prefix: usize,
}

impl Framing {
    fn of(data: &[u8]) -> Result<Framing> {
        let found = sniff(data).ok_or(Error::NotTs)?;
        let (stride, prefix) = match found.format {
            PacketFormat::Ts188 => (PACKET_SIZE, 0),
            PacketFormat::M2ts192 => (PACKET_SIZE + 4, 4),
            // The parity after each packet is not used.
            PacketFormat::Ts204 => (PACKET_SIZE + 16, 0),
        };
        Ok(Framing {
            first: found.offset as u64,
            stride,
            prefix,
        })
    }

    /// The whole packets in `data`, which is the start of the file.
    fn packets<'a>(&self, data: &'a [u8]) -> impl Iterator<Item = &'a [u8]> {
        let (stride, prefix) = (self.stride, self.prefix);
        let body = data.get(self.first as usize..).unwrap_or_default();
        let whole = body.chunks_exact(stride);
        whole.map(move |packet| &packet[prefix..prefix + PACKET_SIZE])
    }
}

/// The private streams of a recording that has lost its tables: their PES packets say
/// what they are.
fn without_tables(data: &[u8], framing: &Framing) -> Vec<Track> {
    let mut pids: Vec<u16> = Vec::new();
    let mut is_known = [false; PIDS];
    for packet in framing.packets(data) {
        let Ok(view) = parse_packet(packet, 0) else {
            continue;
        };
        let is_private = view.pusi && view.payload.starts_with(&[0, 0, 1, 0xBD]);
        if is_private && !is_known[usize::from(view.pid)] {
            is_known[usize::from(view.pid)] = true;
            pids.push(view.pid);
        }
    }
    let track = |pid| Track {
        pid,
        program_number: 0,
        stream_type: 0x06,
        registration: None,
        kind: Codec::PrivateData.kind(),
        codec: Codec::PrivateData,
        descriptors: Vec::new(),
    };
    pids.into_iter().map(track).collect()
}

/// Finds out what private streams are, all in one go through the packets.
fn classify(tracks: &mut [Track], data: &[u8], framing: &Framing) {
    /// So much of a stream is enough.
    const ENOUGH: usize = 64 << 10;
    /// The start of a stream, and what its first PES packet that looks like something is.
    #[derive(Default)]
    struct Start(Assembler, Option<Codec>);
    let mut starts: Vec<Option<Box<Start>>> = Vec::new();
    starts.resize_with(PIDS, || None);
    for track in tracks
        .iter()
        .filter(|track| track.codec == Codec::PrivateData)
    {
        starts[usize::from(track.pid)] = Some(Box::default());
    }
    for packet in framing.packets(data) {
        let Ok(view) = parse_packet(packet, 0) else {
            continue;
        };
        let Some(start) = &mut starts[usize::from(view.pid)] else {
            continue;
        };
        if view.pusi && start.1.is_none() {
            let header = view.payload.get(8).map(|&more| 9 + usize::from(more));
            let payload = header.and_then(|header| view.payload.get(header..));
            start.1 = payload.and_then(classify_private);
        }
        if start.0.payload.len() < ENOUGH {
            start.0.take(packet);
        }
    }
    for track in tracks {
        if let Some(Start(stream, found)) = starts[usize::from(track.pid)].as_deref() {
            // The other way takes any byte for VP9 that starts with 10.
            if let Some(codec) = classify_unaligned(&stream.payload).or(*found) {
                (track.codec, track.kind) = (codec, codec.kind());
            }
        }
    }
}

/// Finds AC-3 and E-AC-3 whose frames do not start with a PES packet: three sync words
/// at equal distances, give or take a word as at 44.1 kHz, with the same rate behind.
fn classify_unaligned(data: &[u8]) -> Option<Codec> {
    const LONGEST: usize = 4096;
    // By chance few of them are in a frame. A stream made for it could have any number.
    const TRIES: usize = 16;
    let is_sync = |at: usize| data.get(at..at + 2) == Some(&[0x0B, 0x77]);
    let syncs: Vec<usize> = (0..data.len()).filter(|&at| is_sync(at)).collect();
    for (n, &first) in syncs.iter().enumerate() {
        let Some(version) = data.get(first + 5) else {
            break;
        };
        if version >> 3 > 16 {
            continue;
        }
        let near = syncs[n + 1..]
            .iter()
            .take_while(|&&at| at <= first + LONGEST);
        for &second in near.take(TRIES) {
            let length = second - first;
            let is_next = |third| is_sync(third) && data.get(third + 5) == Some(version);
            let third = second + length;
            if length >= 64
                && is_next(second)
                && [third - 2, third, third + 2].map(is_next).contains(&true)
            {
                return Some(if version >> 3 > 10 {
                    Codec::Eac3
                } else {
                    Codec::Ac3
                });
            }
        }
    }
    None
}

/// The tracks that the tables at the start of a file announce. What private data is
/// shows in its first payload.
fn tracks(data: &[u8], framing: &Framing) -> Vec<Track> {
    let mut movie = Movie {
        programs: Vec::new(),
        tracks: Vec::new(),
        samples: Vec::new(),
        pcrs: Vec::new(),
    };
    // Twice, as the first PMT can come before the PAT.
    for _ in 0..2 {
        let mut assemblers: Vec<Option<SectionAssembler>> = Vec::new();
        assemblers.resize_with(PIDS, || None);
        // Tables are sent again and again, and each costs a look at all programs.
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        let mut is_table = [false; PIDS];
        is_table[0] = true;
        let mark = |is_table: &mut [bool; PIDS], movie: &Movie| {
            let pids = movie.programs.iter().map(|program| program.pmt_pid);
            pids.for_each(|pid| is_table[usize::from(pid)] = true);
        };
        mark(&mut is_table, &movie);
        for packet in framing.packets(data) {
            let Ok(view) = parse_packet(packet, 0) else {
                continue;
            };
            let pid = usize::from(view.pid);
            if !is_table[pid] {
                continue;
            }
            let assembler = assemblers[pid].get_or_insert_with(SectionAssembler::new);
            for section in assembler.feed(view.payload, view.pusi).unwrap_or_default() {
                if seen.len() == MAX_SECTIONS || seen.contains(&section) {
                    continue;
                }
                // A damaged table comes again.
                if pid == 0 {
                    let _ = parse_pat_section(&section, &mut movie);
                    mark(&mut is_table, &movie);
                } else {
                    let _ = parse_pmt_section(&section, view.pid, &mut movie);
                }
                seen.insert(section);
            }
        }
    }
    if movie.tracks.is_empty() {
        movie.tracks = without_tables(data, framing);
    }
    classify(&mut movie.tracks, data, framing);
    movie.tracks
}

/// The tracks that the tables in the first 16 MB of a transport stream announce, or if
/// there are none its private streams. Nothing else of the file is read.
pub fn find_tracks(source: &mut (impl Read + Seek)) -> io::Result<Vec<Track>> {
    let (mut data, mut wanted) = (Vec::new(), 1 << 20);
    source.rewind()?;
    loop {
        let missing = (wanted - data.len()) as u64;
        let read = source.take(missing).read_to_end(&mut data)?;
        let Ok(framing) = Framing::of(&data) else {
            return Ok(Vec::new());
        };
        let tracks = tracks(&data, &framing);
        let is_open = |track: &Track| track.codec == Codec::PrivateData;
        let is_all = (read as u64) < missing || wanted >= TABLES;
        if is_all || !(tracks.is_empty() || tracks.iter().any(is_open)) {
            return Ok(tracks);
        }
        wanted *= 4;
    }
}

/// What comes next in the PES packet that is being read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Pes {
    /// Nothing until one starts.
    #[default]
    Outside,
    /// Its header, as far as it was read.
    Header,
    /// So many bytes, or all until the next one starts.
    Payload(Option<usize>),
}

/// Puts the payloads of the PES packets with one PID together.
#[derive(Default)]
struct Assembler {
    state: Pes,
    header: Vec<u8>,
    /// The continuity counter of the last packet.
    counter: Option<u8>,
    /// What the packets had that was not taken yet.
    payload: Vec<u8>,
    /// Whether a PES packet started since the payload was taken.
    begins: bool,
    /// The error of a packet without a key for it.
    scrambled: Option<Error>,
    is_damaged: bool,
}

impl Assembler {
    /// Takes a transport packet with this PID.
    fn take(&mut self, packet: &[u8]) {
        let view = match parse_packet(packet, 0) {
            Ok(view) => view,
            Err(error) => {
                self.is_damaged = true;
                if matches!(error, Error::Scrambled(_)) {
                    self.scrambled = Some(error);
                }
                return;
            }
        };
        // Only packets with a payload count.
        if packet[3] >> 4 & 1 == 0 {
            return;
        }
        let is_next = |last: u8| view.cc == last.wrapping_add(1) & 15;
        match self.counter {
            Some(last) if last == view.cc && !view.discontinuity => return,
            Some(last) if !is_next(last) && !view.discontinuity => {
                self.is_damaged = true;
                // The rest of a header that lost a part is no header.
                if self.state == Pes::Header {
                    self.state = Pes::Outside;
                }
            }
            _ => {}
        }
        self.counter = Some(view.cc);
        if view.pusi {
            if matches!(self.state, Pes::Payload(Some(1..))) {
                self.is_damaged = true;
            }
            self.state = Pes::Header;
            self.header.clear();
        }
        let mut data = view.payload;
        if self.state == Pes::Header {
            let before = self.header.len();
            self.header.extend_from_slice(data);
            let Some(&[0, 0, 1, id, high, low, flags, _, more]) = self.header.get(..9) else {
                if self.header.len() >= 9 {
                    self.is_damaged = true;
                    self.state = Pes::Outside;
                }
                return;
            };
            if !pes_stream_id_has_optional_header(id) {
                self.state = Pes::Outside;
                return;
            }
            if flags & 0x30 != 0 {
                self.is_damaged = true;
                self.scrambled = Some(Error::PesScrambled(view.pid));
                self.state = Pes::Outside;
                return;
            }
            let length = 9 + usize::from(more);
            if self.header.len() < length {
                return;
            }
            data = &data[length - before..];
            let size = usize::from(u16::from_be_bytes([high, low]));
            self.begins = true;
            self.state = Pes::Payload((size > 0).then(|| (size + 6).saturating_sub(length)));
        }
        if let Pes::Payload(left) = &mut self.state {
            if let Some(left) = left {
                data = &data[..data.len().min(*left)];
                *left -= data.len();
            }
            self.payload.extend_from_slice(data);
        }
    }
}

/// Reads the elementary stream with one PID. It can only seek to its start and
/// forward.
pub struct ElementaryStream<R> {
    source: R,
    framing: Framing,
    pid: u16,
    /// Transport packets, of which those before `used` are done with.
    chunk: Vec<u8>,
    used: usize,
    /// What its payload has before this was read.
    taken: usize,
    position: u64,
    assembler: Assembler,
    damage: Arc<AtomicBool>,
}

impl<R: Read + Seek> ElementaryStream<R> {
    pub fn new(mut source: R, pid: u16) -> Result<ElementaryStream<R>> {
        let failed = |error: io::Error| Error::Io(error.to_string());
        source.rewind().map_err(failed)?;
        let mut head = Vec::new();
        let start = (&mut source).take(16 << 10);
        { start }.read_to_end(&mut head).map_err(failed)?;
        let framing = Framing::of(&head)?;
        source
            .seek(SeekFrom::Start(framing.first))
            .map_err(failed)?;
        Ok(ElementaryStream {
            source,
            framing,
            pid,
            chunk: Vec::new(),
            used: 0,
            taken: 0,
            position: 0,
            assembler: Assembler::default(),
            damage: Arc::default(),
        })
    }

    /// Becomes true when a part of the stream is found to be damaged or missing.
    pub fn damage(&self) -> Arc<AtomicBool> {
        self.damage.clone()
    }

    /// Puts the payload of the next PES packet, or what is left of this one, into
    /// `packet`. False if there is none. One that never ends is given in parts.
    pub fn next_packet(&mut self, packet: &mut Vec<u8>) -> io::Result<bool> {
        packet.clear();
        if self.taken == self.assembler.payload.len() {
            self.fill()?;
        }
        loop {
            packet.extend_from_slice(&self.assembler.payload[self.taken..]);
            self.position += (self.assembler.payload.len() - self.taken) as u64;
            self.fill()?;
            let ended = self.assembler.payload.is_empty();
            if ended || self.assembler.begins || packet.len() >= MAX_PACKET {
                return Ok(!packet.is_empty());
            }
        }
    }

    fn report(&self) {
        self.damage.store(true, Ordering::Relaxed);
    }

    /// Reads transport packets until one has something, or the file ends.
    fn fill(&mut self) -> io::Result<()> {
        self.assembler.payload.clear();
        (self.assembler.begins, self.taken) = (false, 0);
        let stride = self.framing.stride;
        while self.assembler.payload.is_empty() {
            if self.chunk.len() - self.used < stride {
                self.chunk.drain(..self.used);
                self.used = 0;
                let size = (AT_ONCE * stride - self.chunk.len()) as u64;
                let source = (&mut self.source).take(size);
                if { source }.read_to_end(&mut self.chunk)? == 0 {
                    // What is left is a part of a packet.
                    if !self.chunk.is_empty() {
                        self.report();
                    }
                    self.chunk.clear();
                    return match self.assembler.scrambled.take() {
                        // Nothing came out of it.
                        Some(error) if self.position == 0 => Err(io::Error::other(error)),
                        _ => Ok(()),
                    };
                }
                continue;
            }
            let at = self.used + self.framing.prefix;
            let Some(&[sync, second, ..]) = self.chunk.get(at..at + PACKET_SIZE) else {
                break;
            };
            if sync != SYNC_BYTE {
                // On to where packets follow each other again.
                self.report();
                self.used += 1;
                let rest = &self.chunk[self.used..];
                let prefix = self.framing.prefix;
                let is_start = |at: usize| {
                    let sync = |at: usize| rest.get(at).map_or(true, |&byte| byte == SYNC_BYTE);
                    (0..3).all(|n| sync(at + prefix + n * stride))
                };
                let next = (0..rest.len()).find(|&at| is_start(at));
                self.used += next.unwrap_or(rest.len());
                continue;
            }
            let packet = &self.chunk[at..at + PACKET_SIZE];
            self.used += stride;
            let pid = u16::from(second & 0x1f) << 8 | u16::from(packet[2]);
            if pid == self.pid {
                self.assembler.take(packet);
                if self.assembler.is_damaged {
                    self.report();
                }
            }
        }
        Ok(())
    }
}

impl<R: Read + Seek> Read for ElementaryStream<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.taken == self.assembler.payload.len() && !out.is_empty() {
            self.fill()?;
        }
        let rest = &self.assembler.payload[self.taken..];
        let count = rest.len().min(out.len());
        out[..count].copy_from_slice(&rest[..count]);
        self.taken += count;
        self.position += count as u64;
        Ok(count)
    }
}

impl<R: Read + Seek> Seek for ElementaryStream<R> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let target = match to {
            SeekFrom::Start(target) => Some(target),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
            SeekFrom::End(_) => None,
        };
        let no = || io::Error::new(io::ErrorKind::Unsupported, "the length is not known");
        let target = target.ok_or_else(no)?;
        if target < self.position {
            self.source.seek(SeekFrom::Start(self.framing.first))?;
            self.chunk.clear();
            (self.used, self.taken, self.position) = (0, 0, 0);
            self.assembler = Assembler::default();
        }
        let ahead = target - self.position;
        io::copy(&mut self.take(ahead), &mut io::sink())?;
        Ok(self.position)
    }
}

#[cfg(test)]
mod stream_tests {
    use super::tests::{packet, pat_section, pes_packet, pmt_section, psi_packet};
    use super::*;
    use std::io::Cursor;

    const PID: u16 = 0x100;

    /// Two PES packets, of 400 bytes and of 300 without a length, as many bytes of
    /// another stream between them, and the tables in front.
    fn file() -> (Vec<u8>, Vec<u8>) {
        let stream: Vec<u8> = (0..700u32).map(|n| (n * 7 + n / 256) as u8).collect();
        let mut file = Vec::new();
        file.extend(psi_packet(0, 0, &pat_section(&[(1, 0x1000)])));
        let descriptor = vec![0x6a, 1, 0];
        let pmt = pmt_section(1, PID, &[(0x06, PID, descriptor)]);
        file.extend(psi_packet(0x1000, 0, &pmt));
        let first = pes_packet(0xbd, &stream[..400], Some(90_000));
        let mut second = pes_packet(0xbd, &stream[400..], None);
        second[4..6].fill(0);
        let mut counter = 0;
        for pes in [first, second] {
            for (n, chunk) in pes.chunks(184).enumerate() {
                file.extend(packet(PID, n == 0, counter, chunk));
                file.extend(packet(PID + 1, n == 0, counter, &[9; 184]));
                counter += 1;
            }
        }
        (file, stream)
    }

    fn read(file: &[u8]) -> (Vec<u8>, bool) {
        let mut stream = ElementaryStream::new(Cursor::new(file), PID).unwrap();
        let mut out = Vec::new();
        stream.read_to_end(&mut out).unwrap();
        (out, stream.damage().load(Ordering::Relaxed))
    }

    #[test]
    fn reads_the_payloads_in_every_framing() {
        let (file, want) = file();
        let tracks = find_tracks(&mut Cursor::new(&file)).unwrap();
        assert_eq!((tracks.len(), tracks[0].codec), (1, Codec::Ac3));
        assert_eq!(read(&file), (want.clone(), false));
        let blu_ray: Vec<u8> = file
            .chunks(188)
            .flat_map(|p| [&[1; 4], p].concat())
            .collect();
        assert_eq!(read(&blu_ray), (want.clone(), false));
        let parity: Vec<u8> = file
            .chunks(188)
            .flat_map(|p| [p, &[2; 16]].concat())
            .collect();
        assert_eq!(read(&parity), (want, false));
    }

    #[test]
    fn finds_ac3_without_tables_and_at_any_place() {
        // Frames of 100 bytes, the first of which was cut off.
        let frame = [&[0x0b, 0x77, 1, 2, 3, 0x40][..], &[5; 94]].concat();
        for (version, codec) in [(8, Codec::Ac3), (16, Codec::Eac3)] {
            let mut stream = frame.repeat(4);
            stream
                .chunks_mut(100)
                .for_each(|frame| frame[5] = version << 3);
            let pes = pes_packet(0xbd, &stream[30..], None);
            let mut file = Vec::new();
            for (n, chunk) in pes.chunks(184).enumerate() {
                file.extend(packet(PID, n == 0, n as u8, chunk));
                file.extend(packet(PID + 1, n == 0, n as u8, &[9; 184]));
            }
            let tracks = find_tracks(&mut Cursor::new(&file)).unwrap();
            assert_eq!(
                (tracks.len(), tracks[0].pid, tracks[0].codec),
                (1, PID, codec)
            );
            assert!(tracks[0].is_audio());
        }
        assert_eq!(
            classify_unaligned(&[0x0b, 0x77, 0, 0, 0, 0x90].repeat(3000)),
            None
        );
        assert_eq!(classify_unaligned(&frame[..]), None);
    }

    #[test]
    fn tables_and_streams_without_end_are_looked_at_once() {
        // Each section announces other programmes, and each stream is private.
        let mut file = Vec::new();
        for n in 0..1100u16 {
            let programmes: Vec<_> = (0..30).map(|k| (1 + 20 * n + k, 0x1000)).collect();
            file.extend(psi_packet(0, n as u8 & 15, &pat_section(&programmes)));
            file.extend(packet(
                0x1100 + n,
                true,
                0,
                &pes_packet(0xbd, &[0x80; 50], None),
            ));
        }
        let framing = Framing::of(&file).unwrap();
        let tracks = tracks(&file, &framing);
        assert_eq!(tracks.len(), 1100);
        assert!(tracks.iter().all(|track| track.codec == Codec::Vp9));
    }

    #[test]
    fn seeks_back_and_forward() {
        let (file, want) = file();
        let mut stream = ElementaryStream::new(Cursor::new(&file), PID).unwrap();
        let mut some = [0; 5];
        for at in [0, 500, 3, 695] {
            stream.seek(SeekFrom::Start(at as u64)).unwrap();
            stream.read_exact(&mut some).unwrap();
            assert_eq!(some, want[at..at + 5]);
        }
        assert!(stream.seek(SeekFrom::End(0)).is_err());
    }

    #[test]
    fn gives_pes_packets_one_by_one() {
        let (file, want) = file();
        let mut stream = ElementaryStream::new(Cursor::new(&file), PID).unwrap();
        let mut packet = Vec::new();
        for _ in 0..2 {
            for part in [&want[..400], &want[400..]] {
                assert!(stream.next_packet(&mut packet).unwrap() && packet == part);
            }
            assert!(!stream.next_packet(&mut packet).unwrap());
            stream.rewind().unwrap();
        }
    }

    #[test]
    fn goes_on_after_damage() {
        let (file, want) = file();
        // The second packet of the stream is lost, or has no sync byte, or the file
        // ends in a packet.
        let at = 4 * 188;
        let without = [&file[..at], &file[at + 188..]].concat();
        let (rest, is_damaged) = read(&without);
        assert!(is_damaged && rest[..170] == want[..170] && rest.ends_with(&want[400..]));
        let mut no_sync = file.clone();
        no_sync[at] = 0;
        assert_eq!(read(&no_sync), (rest, true));
        // Without a key there is nothing.
        let mut scrambled = file.clone();
        scrambled
            .chunks_mut(188)
            .for_each(|packet| packet[3] |= 0x80);
        let mut stream = ElementaryStream::new(Cursor::new(&scrambled), PID).unwrap();
        let error = stream.read_to_end(&mut Vec::new()).unwrap_err();
        assert!(error.to_string().contains("scrambled"), "{error}");
        let inserted = [&file[..at], &[0; 77], &file[at..]].concat();
        assert_eq!(read(&inserted), (want.clone(), true));
        let (cut, is_damaged) = read(&file[..file.len() - 200]);
        assert!(is_damaged && want.starts_with(&cut));
    }
}
