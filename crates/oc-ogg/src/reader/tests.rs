use std::io::Cursor;

use super::*;

/// Pages of one stream, whose numbers and continuation follow from the packets.
struct Writer {
    serial: u32,
    sequence: u32,
    open: bool,
}

impl Writer {
    fn new(serial: u32) -> Writer {
        Writer {
            serial,
            sequence: 0,
            open: false,
        }
    }

    fn page(&mut self, segments: &[u8], data: &[u8], granule: i64, eos: bool) -> Vec<u8> {
        let page = Page {
            continued: self.open,
            bos: self.sequence == 0,
            eos,
            granulepos: granule,
            serial: self.serial,
            sequence: self.sequence,
            segments,
            data,
        };
        self.sequence += 1;
        self.open = segments.last().map_or(self.open, |&size| size == 255);
        page.to_bytes()
    }

    fn packet(&mut self, data: &[u8], granule: i64) -> Vec<u8> {
        self.page(&[data.len() as u8], data, granule, false)
    }
}

fn read(file: &[u8]) -> (Vec<(Packet, Vec<u8>)>, bool) {
    let mut reader = Reader::new(file);
    let (mut packets, mut data) = (Vec::new(), Vec::new());
    while let Some(packet) = reader.next_packet(&mut data).unwrap() {
        packets.push((packet, data.clone()));
    }
    (packets, reader.is_damaged())
}

fn contents(packets: &[(Packet, Vec<u8>)]) -> Vec<&[u8]> {
    packets.iter().map(|(_, data)| &data[..]).collect()
}

#[test]
fn the_checksum_of_a_known_page() {
    // Calculated bit by bit, apart from this code.
    let page = Writer::new(7).packet(b"abc", 0);
    assert_eq!(page[22..26], 0x651c_7a5cu32.to_le_bytes());
}

#[test]
fn packets_within_and_across_pages() {
    let mut stream = Writer::new(7);
    let mut file = stream.packet(b"head", 0);
    let long: Vec<u8> = (0..700).map(|i| i as u8).collect();
    // An empty packet, one over three pages, and one of exactly 255 bytes.
    let first = [b"x", &long[..255]].concat();
    file.extend(stream.page(&[1, 0, 255], &first, 10, false));
    file.extend(stream.page(&[255], &long[255..510], -1, false));
    let rest = [&long[510..], &[9; 255], b"end"].concat();
    file.extend(stream.page(&[190, 255, 0, 3], &rest, 40, true));
    let (packets, damaged) = read(&file);
    let expected: [&[u8]; 6] = [b"head", b"x", b"", &long, &[9; 255], b"end"];
    assert_eq!(contents(&packets), expected);
    assert!(!damaged);
    let granules: Vec<_> = packets.iter().map(|(packet, _)| packet.granule).collect();
    assert_eq!(granules, [Some(0), None, Some(10), None, None, Some(40)]);
    let first: Vec<_> = packets.iter().map(|(packet, _)| packet.first).collect();
    assert_eq!(first, [true, false, false, false, false, false]);
    assert!(packets[5].0.last && packets[..5].iter().all(|(packet, _)| !packet.last));
}

#[test]
fn streams_one_after_the_other_and_at_once() {
    let (mut a, mut b) = (Writer::new(1), Writer::new(2));
    let mut file = a.packet(b"a0", 0);
    file.extend(b.packet(b"b0", 0));
    // Parts of a packet of one stream around a page of the other.
    file.extend(a.page(&[255], &[1; 255], -1, false));
    file.extend(b.packet(b"b1", 1));
    file.extend(a.page(&[2], &[1; 2], 1, true));
    file.extend(b.page(&[2], b"b2", 2, true));
    // The same number again, as a new stream.
    file.extend(Writer::new(1).packet(b"c0", 0));
    let (packets, damaged) = read(&file);
    assert!(!damaged);
    let expected: [&[u8]; 6] = [b"a0", b"b0", b"b1", &[1; 257], b"b2", b"c0"];
    assert_eq!(contents(&packets), expected);
    let serials: Vec<_> = packets.iter().map(|(packet, _)| packet.serial).collect();
    assert_eq!(serials, [1, 2, 2, 1, 2, 1]);
    assert!(packets[5].0.first && !packets[5].0.lost);
}

#[test]
fn goes_on_after_damage() {
    let mut stream = Writer::new(7);
    let pages = [
        stream.packet(b"head", 0),
        stream.packet(b"one", 1),
        stream.page(
            &[3, 255],
            &[b"two".to_vec(), vec![5; 255]].concat(),
            2,
            false,
        ),
        stream.page(&[1, 4], b"5four", 4, false),
        stream.page(&[4], b"five", 5, true),
    ];
    let whole: [&[u8]; 6] = [
        b"head",
        b"one",
        b"two",
        &[&[5; 255][..], b"5"].concat(),
        b"four",
        b"five",
    ];
    assert_eq!(contents(&read(&pages.concat()).0), whole);

    // A page with a flipped bit: what is on it, and the packet that goes on.
    let mut file = pages.concat();
    let in_third = pages[0].len() + pages[1].len() + 100;
    file[in_third] ^= 1;
    let (packets, damaged) = read(&file);
    assert!(damaged);
    assert_eq!(
        contents(&packets),
        [b"head", b"one", b"four", b"five"] as [&[u8]; 4]
    );
    let lost: Vec<_> = packets.iter().map(|(packet, _)| packet.lost).collect();
    assert_eq!(lost, [false, false, true, false]);

    // Bytes that are not in a page, also some that start like one.
    let file = [
        &pages[0],
        &b"garbage OggS"[..],
        &pages[1],
        b"Og",
        &pages[2..].concat(),
    ]
    .concat();
    let (packets, damaged) = read(&file);
    assert!(damaged);
    assert_eq!(contents(&packets), whole);
    assert!(packets.iter().all(|(packet, _)| !packet.lost));

    // A whole page less.
    let file = [&pages[0][..], &pages[1], &pages[3], &pages[4]].concat();
    let (packets, damaged) = read(&file);
    assert!(damaged);
    assert_eq!(
        contents(&packets),
        [b"head", b"one", b"four", b"five"] as [&[u8]; 4]
    );

    // Cut off anywhere.
    let file = pages.concat();
    for end in 0..file.len() {
        let (packets, _) = read(&file[..end]);
        assert_eq!(contents(&packets), whole[..packets.len()]);
    }
}

#[test]
fn a_packet_without_an_end_is_not_held() {
    let mut stream = Writer::new(3);
    let mut file = stream.packet(b"head", 0);
    for _ in 0..20 {
        file.extend(stream.page(&[255; 255], &[1; 255 * 255], -1, false));
    }
    file.extend(stream.page(&[1, 4], b"1next", 1, false));
    let mut reader = Reader::new(&file[..]).with_largest_packet(100_000);
    let mut data = Vec::new();
    reader.next_packet(&mut data).unwrap().unwrap();
    let next = reader.next_packet(&mut data).unwrap().unwrap();
    assert!(next.lost && reader.is_damaged() && data == b"next");
    assert!(reader.next_packet(&mut data).unwrap().is_none());
}

#[test]
fn many_streams_share_the_limit() {
    const LIMIT: usize = 300_000;
    let mut streams: Vec<Writer> = (0..80).map(Writer::new).collect();
    let mut file = Vec::new();
    for round in 0..2 {
        // A large packet of each stream in turn, and then of all at once.
        for stream in &mut streams {
            file.extend(stream.page(&[255; 255], &[1; 255 * 255], -1, false));
            file.extend(stream.page(&[255; 255], &[1; 255 * 255], -1, false));
            file.extend(stream.page(&[1], &[1], round, false));
        }
        for stream in &mut streams {
            file.extend(stream.page(&[255; 255], &[1; 255 * 255], -1, false));
        }
        for stream in &mut streams {
            file.extend(stream.page(&[1], &[1], round, false));
        }
    }
    let mut reader = Reader::new(&file[..]).with_largest_packet(LIMIT);
    let (mut data, mut large) = (Vec::new(), 0);
    while reader.next_packet(&mut data).unwrap().is_some() {
        let held: usize = reader.streams.iter().map(|s| s.partial.chunks.len()).sum();
        assert_eq!(held + reader.pool.free.len(), reader.pool.allocated);
        assert!(reader.pool.allocated * CHUNK < LIMIT + CHUNK);
        assert!(reader.streams.len() <= MOST_STREAMS);
        large += (data.len() == 2 * 255 * 255 + 1) as u32;
    }
    // Those of one stream after the other fit, if it did not lose its place.
    assert!(large >= 80, "{large}");
}

#[test]
fn packets_of_one_stream_use_the_same_memory() {
    let mut stream = Writer::new(1);
    let mut file = Vec::new();
    for granule in 0..50 {
        file.extend(stream.page(&[255; 255], &[1; 255 * 255], -1, false));
        file.extend(stream.page(&[1], &[1], granule, false));
    }
    let mut reader = Reader::new(&file[..]);
    let mut data = Vec::new();
    reader.next_packet(&mut data).unwrap().unwrap();
    let (chunks, out) = (reader.pool.allocated, data.as_ptr());
    while reader.next_packet(&mut data).unwrap().is_some() {
        assert_eq!((reader.pool.allocated, data.as_ptr()), (chunks, out));
    }
}

/// Two packets that grow in turn by a little, with almost no room left: what is
/// there of them may not move.
#[test]
fn small_pages_of_two_large_packets() {
    let (mut a, mut b) = (Writer::new(1), Writer::new(2));
    let mut file = Vec::new();
    for _ in 0..1000 {
        file.extend(a.page(&[255], &[1; 255], -1, false));
        file.extend(b.page(&[255], &[2; 255], -1, false));
    }
    file.extend(a.page(&[1], &[1], 1, true));
    file.extend(b.page(&[1], &[2], 1, true));
    let mut reader = Reader::new(&file[..]).with_largest_packet(2 * 255 * 1000 + CHUNK);
    let mut places: [Vec<*const u8>; 2] = Default::default();
    while reader.next_page().unwrap() {
        if reader.segments == [1] {
            break;
        }
        assert!(reader.next_of_page(&mut Vec::new()).is_none());
        for (stream, places) in reader.streams.iter().zip(&mut places) {
            let now = stream.partial.chunks.iter().map(|chunk| chunk.as_ptr());
            let now: Vec<_> = now.collect();
            assert!(now.starts_with(places));
            *places = now;
        }
    }
    assert_eq!(reader.pool.allocated, 2 * 255_000usize.div_ceil(CHUNK));
    let (packets, damaged) = read(&file);
    assert!(!damaged);
    assert_eq!(contents(&packets), [&[1u8; 255_001][..], &[2; 255_001]]);
}

#[test]
fn the_position_at_the_end_of_a_long_file() {
    let (mut a, mut b) = (Writer::new(1), Writer::new(2));
    let mut file = [b.packet(b"b", 77), a.packet(b"a", 0)].concat();
    for granule in 1..10 {
        file.extend(a.page(&[255; 254], &[1; 254 * 255], -1, false));
        file.extend(a.page(&[1], &[1], granule, false));
    }
    file.extend(a.page(&[255], &[1; 255], -1, false));
    let mut source = Cursor::new(file);
    source.set_position(5);
    assert_eq!(last_granule(&mut source, 1).unwrap(), Some(9));
    assert_eq!(last_granule(&mut source, 2).unwrap(), Some(77));
    assert_eq!(last_granule(&mut source, 3).unwrap(), None);
    assert_eq!(source.position(), 5);
}

/// Changes, drops and doubles bytes and pages of a file, and reads it in small
/// pieces. Nothing may panic, and packets cannot come out of nothing.
#[test]
fn any_damage() {
    struct Pieces<'a>(&'a [u8], usize);
    impl Read for Pieces<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let size = self.1.min(buffer.len());
            self.0.read(&mut buffer[..size])
        }
    }
    let mut state = 0x1234_5678_9abc_def1u64;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % below as u64) as usize
    };
    let (mut a, mut b) = (Writer::new(1), Writer::new(2));
    let pages: Vec<Vec<u8>> = (0..40)
        .map(|i| {
            let stream = if i % 3 == 0 { &mut a } else { &mut b };
            let segments: Vec<u8> = (0..i % 7).map(|s| [255, 3, 0, 80][(s + i) % 4]).collect();
            let size = segments.iter().map(|&s| s as usize).sum();
            stream.page(&segments, &vec![i as u8; size], i as i64, i > 37)
        })
        .collect();
    for _ in 0..800 {
        let mut pages = pages.clone();
        for _ in 0..random(6) {
            let (from, to) = (random(pages.len()), random(pages.len()));
            match random(3) {
                0 => drop(pages.remove(from)),
                1 => pages.swap(from, to),
                _ => pages[to] = pages[from].clone(),
            }
        }
        let mut file = pages.concat();
        for _ in 0..random(8) {
            let at = random(file.len());
            match random(3) {
                0 => file[at] = random(256) as u8,
                1 => drop(file.remove(at)),
                _ => file.truncate(file.len() - random(40)),
            }
        }
        let mut reader = Reader::new(Pieces(&file, 1 + random(500))).with_largest_packet(600);
        let (mut data, mut sum) = (Vec::new(), 0);
        while reader.next_packet(&mut data).unwrap().is_some() {
            assert!(data.len() <= 600);
            sum += data.len();
        }
        assert!(sum <= file.len());
        last_granule(&mut Cursor::new(&file), 2).unwrap();
    }
}

#[test]
fn starts_in_the_middle_without_damage() {
    let (mut a, mut b) = (Writer::new(1), Writer::new(2));
    a.packet(b"head", 0);
    b.packet(b"head", 0);
    a.page(&[255], &[1; 255], -1, false);
    // The end of a packet that is not whole, then whole ones of both streams.
    let mut file = a.page(&[2, 2], b"..a1", 2, false);
    file.extend(b.packet(b"b1", 1));
    file.extend(a.packet(b"a2", 3));
    let read = |file: &[u8]| {
        let mut reader = Reader::new(file).in_the_middle();
        let (mut packets, mut data) = (Vec::new(), Vec::new());
        while let Some(packet) = reader.next_packet(&mut data).unwrap() {
            assert!(!packet.first);
            packets.push((packet.lost, data.clone()));
        }
        (packets, reader.is_damaged())
    };
    let whole = |data: &[u8]| (false, data.to_vec());
    let expected = vec![whole(b"a1"), whole(b"b1"), whole(b"a2")];
    assert_eq!(read(&file), (expected, false));
    // What is missing later is damage.
    a.packet(b"gone", 4);
    file.extend(a.packet(b"a4", 5));
    let (packets, damaged) = read(&file);
    assert_eq!(packets[3], (true, b"a4".to_vec()));
    assert!(damaged);
}
