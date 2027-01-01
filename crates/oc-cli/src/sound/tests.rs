use std::io::Cursor;
use std::path::PathBuf;

use super::packets::Place;
use super::*;

const COOKIE: [u8; 24] = [
    0, 0, 16, 0, 0, 16, 40, 10, 14, 1, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xac, 0x44,
];

/// A packet of two samples as they are: 258 and -2.
fn packet() -> Vec<u8> {
    let mut bits = oc_bitstream::BitWriter::new();
    for (value, n) in [
        (0, 19),
        (0b1001, 4),
        (2, 32),
        (258, 16),
        (0xfffe, 16),
        (7, 3),
    ] {
        bits.u(value, n);
    }
    bits.into_bytes()
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_be_bytes()).collect()
}

fn open_bytes(file: &[u8]) -> Result<Option<Track>, String> {
    open(Box::new(Cursor::new(file.to_vec())))
}

fn caf_chunk(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [name, &(body.len() as u64).to_be_bytes()[..], body].concat()
}

/// A CAF file of this format with chunks before its audio data.
fn caf(format: &[u8; 4], numbers: [u32; 5], chunks: &[Vec<u8>], data: &[u8]) -> Vec<u8> {
    let mut desc = 44100f64.to_be_bytes().to_vec();
    desc.extend(format);
    desc.extend(words(&numbers));
    let data = caf_chunk(b"data", &[&[0; 4], data].concat());
    let desc = caf_chunk(b"desc", &desc);
    [&b"caff\0\x01\0\0"[..], &desc, &chunks.concat(), &data].concat()
}

/// ALAC packets in a CAF file whose list says `frames` valid ones.
fn alac(packets: &[&[u8]], frames: u64, priming: u32) -> Vec<u8> {
    let mut table = (packets.len() as u64).to_be_bytes().to_vec();
    table.extend(frames.to_be_bytes());
    table.extend(words(&[priming, 0]));
    table.extend(packets.iter().map(|packet| packet.len() as u8));
    let chunks = [caf_chunk(b"kuki", &COOKIE), caf_chunk(b"pakt", &table)];
    caf(b"alac", [1, 0, 2, 1, 0], &chunks, &packets.concat())
}

fn path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("oc_sound_{}_{name}", std::process::id()))
}

/// What becomes of a file: the result, and the file written if there is one.
fn convert(name: &str, file: &[u8], raw: bool) -> (Result<Played, String>, Option<Vec<u8>>) {
    let path = path(name);
    let _ = std::fs::remove_file(&path);
    let result = open_bytes(file).and_then(|track| {
        let mut track = track.ok_or("not decoded packet by packet")?;
        track.write(&path, raw)
    });
    let written = std::fs::read(&path).ok();
    let _ = std::fs::remove_file(&path);
    (result, written)
}

/// The samples of a 16-bit mono file.
fn samples(file: &[u8]) -> Vec<i16> {
    let pairs = file[44..].chunks_exact(2);
    pairs
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

#[test]
fn writes_whole_files() {
    let packet = packet();
    let file = alac(&[packet.as_slice(); 3], 5, 1);
    let (played, written) = convert("whole", &file, false);
    let played = played.unwrap();
    assert!(played.is_whole());
    assert_eq!((played.frames, played.good), (5, 3));
    let written = written.unwrap();
    assert_eq!(samples(&written), [-2, 258, -2, 258, -2]);
    let wav = oc_wav::Wav::parse(&written).unwrap();
    assert_eq!((wav.sample_rate, wav.frames()), (44100, 5));

    let (played, written) = convert("raw", &alac(&[packet.as_slice(); 3], 2, 0), true);
    assert_eq!(played.unwrap().frames, 2);
    let floats = [258.0f32 / 32768.0, -2.0 / 32768.0].map(f32::to_le_bytes);
    assert_eq!(written.unwrap(), floats.concat());

    let (played, written) = convert("empty", &alac(&[], 0, 0), false);
    assert_eq!(played.unwrap().frames, 0);
    assert_eq!(oc_wav::Wav::parse(&written.unwrap()).unwrap().frames(), 0);
}

#[test]
fn a_damaged_packet_is_silence_of_its_length() {
    let good = packet();
    let bad = &good[..good.len() - 2];
    let file = alac(&[&good, bad, &good, bad, &good], 10, 0);
    let (played, written) = convert("damaged", &file, false);
    let played = played.unwrap();
    assert_eq!(
        samples(&written.unwrap()),
        [258, -2, 0, 0, 258, -2, 0, 0, 258, -2]
    );
    assert_eq!((played.frames, played.good, played.damaged), (10, 3, 2));
    assert!(!played.is_whole() && played.first_error.unwrap().starts_with("packet 1: "));
    // Also at the start, where nothing is known of the others yet.
    let (played, written) = convert("first", &alac(&[bad, &good], 4, 0), false);
    assert_eq!(samples(&written.unwrap()), [0, 0, 258, -2]);
    assert_eq!(played.unwrap().damaged, 1);
}

#[test]
fn nothing_is_written_of_what_is_no_sound() {
    let good = packet();
    let bad = &good[..good.len() - 2];
    for raw in [false, true] {
        for count in [3, 300] {
            let (played, written) = convert("none", &alac(&vec![bad; count], 6, 0), raw);
            assert!(played.unwrap_err().contains("cannot be decoded"));
            assert!(written.is_none());
        }
        // Far more than there are good ones. What came before that is a file.
        let mut most = vec![bad; 300];
        most[7] = &good;
        let (played, written) = convert("most", &alac(&most, 600, 0), raw);
        assert!(played.unwrap_err().contains("has the sound before that"));
        let written = written.unwrap();
        let size = if raw { 4 } else { 2 };
        // Seven that are silent, the good one, and silence up to the limit.
        let wave = (!raw).then(|| samples(&written));
        assert!(wave.map_or(true, |wave| wave[7 * 2..][..2] == [258, -2]));
        assert!(written.len() > 100 * 2 * size);
    }
    // Packets of no bytes do not become hours of silence.
    let empty: Vec<&[u8]> = vec![&[]; 1_000_000];
    let (played, written) = convert("no_bytes", &alac(&empty, u64::MAX, 0), true);
    assert!(played.is_err() && written.is_none());
}

/// Counts the memory of each thread, and the most it had.
struct Counted;

thread_local! {
    static MEMORY: std::cell::Cell<(isize, isize)> = const { std::cell::Cell::new((0, 0)) };
}

fn count(bytes: isize) {
    let _ = MEMORY.try_with(|memory| {
        let (now, most) = memory.get();
        memory.set((now + bytes, most.max(now + bytes)));
    });
}

unsafe impl std::alloc::GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        count(layout.size() as isize);
        std::alloc::System.alloc(layout)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: std::alloc::Layout) {
        count(-(layout.size() as isize));
        std::alloc::System.dealloc(at, layout)
    }
}

#[global_allocator]
static COUNTED: Counted = Counted;

#[test]
fn packets_before_the_first_sound_take_no_memory() {
    const MANY: usize = 1_000_000;
    let mut bits = oc_bitstream::BitWriter::new();
    for (value, n) in [(0, 19), (0b1001, 4), (0, 32), (7, 3)] {
        bits.u(value, n);
    }
    let (good, empty) = (packet(), bits.into_bytes());
    let damaged = &good[..good.len() - 2];
    let path = path("before");
    let _ = std::fs::remove_file(&path);
    let play = |first: &[u8], last: &[u8]| {
        let data = [first, last].concat();
        let place = |offset: usize, size: usize| Place {
            offset: offset as u64,
            size: size as u32,
            frames: 4096,
            trim: 0,
        };
        let mut places = vec![place(0, first.len()); MANY];
        places.extend((!last.is_empty()).then(|| place(first.len(), last.len())));
        let mut track = open_bytes(&alac(&[&good], 1 << 20, 0)).unwrap().unwrap();
        track.packets = Packets::of_places(Box::new(Cursor::new(data)), places);
        let (before, _) = MEMORY.get();
        MEMORY.set((before, before));
        let result = track.write(&path, false);
        assert!(MEMORY.get().1 - before < 1 << 20, "{:?}", MEMORY.get());
        let size = std::fs::metadata(&path).ok().map(|file| file.len());
        let _ = std::fs::remove_file(&path);
        (result, size)
    };
    for last in [&good[..], &[]] {
        // Given up after a hundred.
        let (result, size) = play(damaged, last);
        assert!(result.unwrap_err().contains("101 of 101"));
        assert_eq!(size, None);
    }
    let (result, size) = play(&empty, &good);
    let played = result.unwrap();
    assert_eq!((played.frames, played.good, size), (2, 1, Some(44 + 4)));
    let (result, size) = play(&empty, &[]);
    assert!(result.unwrap_err().contains("no sound in any"));
    assert_eq!(size, None);
}

#[test]
fn silence_before_the_first_sound_has_to_have_room() {
    let path = path("silence");
    let _ = std::fs::remove_file(&path);
    for bits in [Some(16), None] {
        let format = Format {
            channels: 2,
            sample_rate: 44100,
            bits,
            mask: 3,
        };
        let mut writer = Writer::new(&path, format, false);
        assert!(writer
            .silence(u64::MAX, 2)
            .unwrap_err()
            .contains("too long"));
        assert!(writer.silence(1 << 30, 2).unwrap_err().contains("too long"));
        assert!(!path.exists());
        writer.silence(20_000, 2).unwrap();
        writer.finish().unwrap();
        let file = std::fs::read(&path).unwrap();
        assert!(file.len() == 44 + 80_000 && file[44..].iter().all(|&byte| byte == 0));
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn packets_without_any_sound_are_an_error() {
    let mut bits = oc_bitstream::BitWriter::new();
    for (value, n) in [(0, 19), (0b1001, 4), (0, 32), (7, 3)] {
        bits.u(value, n);
    }
    let empty = bits.into_bytes();
    let (result, written) = convert("no_sound", &alac(&[&empty[..]; 3], 6, 0), false);
    assert!(result.unwrap_err().contains("any of the 3 packets"));
    assert!(written.is_none());
    // A file that says so itself is as it should be.
    let (result, written) = convert("nothing", &alac(&[&empty[..]], 0, 0), false);
    assert!(result.unwrap().frames == 0 && written.is_some());
    // One that only starts with silence of no length, too.
    let (result, _) = convert("late", &alac(&[&empty[..], &packet()], 4, 0), false);
    assert_eq!(result.unwrap().frames, 2);
}

#[test]
fn padding_is_cut_from_the_end_it_is_at() {
    let samples = [1, 2, 3, 4, 5, 6];
    let cut = |trim| trimmed(&samples, 2, trim);
    assert_eq!(
        (cut(0), cut(1), cut(-2)),
        (&samples[..], &samples[..4], &samples[4..])
    );
    assert!(cut(4).is_empty() && cut(i64::MAX).is_empty() && cut(i64::MIN).is_empty());
}

#[test]
fn sound_needs_a_sample_rate() {
    let packet = packet();
    let mut file = alac(&[&packet], 2, 0);
    let rate = file.windows(4).position(|word| word == [0, 0, 0xac, 0x44]);
    let rate = rate.unwrap();
    file[rate..rate + 4].fill(0);
    let (result, written) = convert("rate", &file, false);
    assert!(result.unwrap_err().contains("sample rate"));
    assert!(written.is_none());
}

#[test]
fn of_a_file_that_was_cut_off_the_whole_packets_are_played() {
    let packet = packet();
    let file = alac(&[packet.as_slice(); 4], 8, 0);
    for (cut, packets) in [(1, 3), (packet.len(), 3), (packet.len() + 1, 2)] {
        let (played, written) = convert("cut", &file[..file.len() - cut], false);
        let played = played.unwrap();
        assert_eq!((played.frames, played.missing), (2 * packets, 4 - packets));
        assert!(!played.is_whole());
        assert_eq!(samples(&written.unwrap()).len() as u64, 2 * packets);
    }
}

#[test]
fn packets_without_a_list_are_found_by_decoding_them() {
    let packet = packet();
    let chunks = [caf_chunk(b"kuki", &COOKIE)];
    let count = 50_000;
    let mut file = caf(b"alac", [1, 0, 2, 1, 0], &chunks, &packet.repeat(count));
    // As a recorder leaves it: the size of the data is not known, either.
    let size = file.windows(4).position(|w| w == b"data").unwrap() + 4;
    file[size..size + 8].fill(0xFF);
    let (played, written) = convert("no_list", &file, false);
    let played = played.unwrap();
    assert_eq!((played.good, played.left_out), (count as u64, true));
    assert!(samples(&written.unwrap())
        .chunks(2)
        .all(|pair| pair == [258, -2]));
    // Damage is the end: nobody knows where the next one starts.
    let middle = file.len() - 10 * packet.len();
    file[middle..middle + 3].fill(0xFF);
    let (played, _) = convert("no_list_damaged", &file, false);
    let played = played.unwrap();
    assert_eq!((played.good, played.left_out), (count as u64 - 10, true));
    assert!(played.first_error.is_some());
}

#[test]
fn samples_of_caf_files_in_the_order_of_wave_files() {
    // C L R LFE Ls Rs of 24 bits, big and little endian.
    let layout = caf_chunk(b"chan", &words(&[124 << 16 | 6, 0, 0]));
    let frame = |little: bool| -> Vec<u8> {
        let order = |value: i32| match little {
            true => value.to_le_bytes()[..3].to_vec(),
            false => value.to_be_bytes()[1..].to_vec(),
        };
        [3, 1, -2, 5, 6, 0x123456]
            .into_iter()
            .flat_map(order)
            .collect()
    };
    for little in [false, true] {
        let numbers = [if little { 2 } else { 0 }, 18, 1, 6, 24];
        let file = caf(
            b"lpcm",
            numbers,
            std::slice::from_ref(&layout),
            &frame(little).repeat(9000),
        );
        let (played, written) = convert("lpcm", &file, false);
        assert_eq!(played.unwrap().frames, 9000);
        let written = written.unwrap();
        // WAVE_FORMAT_EXTENSIBLE with the mask of 5.1.
        assert_eq!(written[40..44], 0x3fu32.to_le_bytes());
        let first: Vec<i32> = written[68..86]
            .chunks_exact(3)
            .map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8)
            .collect();
        assert_eq!(first, [1, -2, 3, 0x123456, 5, 6]);
        assert_eq!(written.len(), 68 + 18 * 9000);
    }
    // Floats, whose WAVE file has 16 bits.
    let data: Vec<u8> = [0.5f32, -0.25]
        .iter()
        .flat_map(|s| s.to_be_bytes())
        .collect();
    let (_, written) = convert("float", &caf(b"lpcm", [1, 4, 1, 1, 32], &[], &data), true);
    assert_eq!(
        written.unwrap(),
        [0.5f32, -0.25].map(f32::to_le_bytes).concat()
    );
    let file = caf(b"lpcm", [0, 4, 1, 1, 20], &[], &[0; 4]);
    assert!(open_bytes(&file)
        .err()
        .unwrap()
        .contains("samples of 20 bits in 4 bytes"));
    let file = caf(b"ima4", [0, 34, 64, 1, 0], &[], &[0; 34]);
    assert!(open_bytes(&file)
        .err()
        .unwrap()
        .contains("CAF audio format ima4"));
}

#[test]
fn adts_frames_behind_junk_and_tags() {
    // A frame of silence: one channel without any band, and the end.
    let payload = [0u8, 0, 0, 7];
    let length = payload.len() + 7;
    let header = [
        0xFF,
        0xF1,
        0x50,
        0x40,
        (length >> 3) as u8,
        (length << 5) as u8 | 0x1F,
        0xFC,
    ];
    let frame = [&header[..], &payload].concat();
    let plays = |file: &[u8]| {
        let played = convert("adts", file, false).0.unwrap();
        assert_eq!((played.frames, played.damaged), (1024 * played.good, 0));
        (played.good, played.missing, played.left_out)
    };
    let whole = frame.repeat(20);
    assert_eq!(plays(&whole), (20, 0, false));
    let id3 = [&b"ID3\x04\0\0\0\0\0\x05"[..], &[0xFF; 5], &whole].concat();
    assert_eq!(plays(&id3), (20, 0, false));
    let tagged = [&whole[..], b"TAG", &[0xFF; 125]].concat();
    assert_eq!(plays(&tagged), (20, 0, false));
    assert_eq!(plays(&whole[..whole.len() - 1]), (19, 1, false));
    let junk = [&whole[..], &[0xFF, 0xFF, 0, 9], &whole].concat();
    assert_eq!(plays(&junk), (40, 0, true));
}

#[test]
fn audio_that_is_too_long_fails_before_it_is_written() {
    let format = Format {
        channels: 1,
        sample_rate: 44100,
        bits: Some(16),
        mask: 4,
    };
    let path = path("too_long");
    let mut writer = Writer::new(&path, format, false);
    writer.written = u32::MAX as u64 - 45;
    assert!(writer.integers(&[0; 4]).is_ok());
    assert!(writer.integers(&[0; 4]).unwrap_err().contains("too long"));
    drop(writer);
    std::fs::remove_file(&path).unwrap();
    for bits in [Some(24), None] {
        let mut writer = Writer::new(&path, Format { bits, ..format }, true);
        writer.written = u64::MAX - 20;
        assert!(writer.has_room_for(5).is_ok());
        assert!(writer.floats(&[0.0; 6]).unwrap_err().contains("too long"));
        assert!(!path.exists());
    }

    // A declared length that has room in the packets, but not in a file.
    let packet = packet();
    let places = vec![
        Place {
            offset: 0,
            size: packet.len() as u32,
            frames: 4096,
            trim: 0,
        };
        600_000
    ];
    let mut track = open_bytes(&alac(&[&packet], 1 << 31, 0)).unwrap().unwrap();
    track.packets = Packets::of_places(Box::new(Cursor::new(packet)), places);
    assert!(track.write(&path, false).unwrap_err().contains("too long"));
    assert!(!path.exists());
}

#[test]
fn there_are_no_more_samples_than_packets_have_room_for() {
    let packet = packet();
    let most = |frames| {
        let file = alac(&[packet.as_slice(); 3], frames, 0);
        open_bytes(&file).unwrap().unwrap().most_frames()
    };
    assert_eq!(most(u64::MAX), 3 * 4096);
    assert_eq!(most(5), 5);
}

fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&(body.len() as u32 + 8).to_be_bytes()[..], name, body].concat()
}

/// An MP4 file with one packet and a chunk for each of these offsets.
fn mp4(chunks: &[u32]) -> Vec<u8> {
    let packet = packet();
    let count = chunks.len() as u32;
    let sizes = words(&vec![packet.len() as u32; chunks.len()]);
    let mut entry = [&[0; 6][..], &[0, 1], &[0; 8], &[0, 1, 0, 16], &[0; 8]].concat();
    entry.extend(atom(b"alac", &[&[0; 4], &COOKIE[..]].concat()));
    let stbl = [
        atom(b"stsd", &[words(&[0, 1]), atom(b"alac", &entry)].concat()),
        atom(b"stts", &words(&[0, 1, count, 2])),
        atom(b"stsz", &[words(&[0, 0, count]), sizes].concat()),
        atom(b"stco", &[words(&[0, count]), words(chunks)].concat()),
        atom(b"stsc", &words(&[0, 1, 1, 1, 1])),
    ];
    let mdia = [
        atom(b"mdhd", &words(&[0, 0, 0, 44100, count * 2, 0])),
        atom(b"hdlr", &[&[0; 8][..], b"soun", &[0; 12]].concat()),
        atom(b"minf", &atom(b"stbl", &stbl.concat())),
    ];
    let trak = atom(b"trak", &atom(b"mdia", &mdia.concat()));
    // The packet is at 24, behind `ftyp` and the header of `mdat`.
    let ftyp = atom(b"ftyp", b"M4A \0\0\0\0");
    [ftyp, atom(b"mdat", &packet), atom(b"moov", &trak)].concat()
}

#[test]
fn samples_of_an_mp4_track_are_no_larger_than_the_file() {
    let (played, written) = convert("mp4", &mp4(&[24]), false);
    assert_eq!(played.unwrap().frames, 2);
    assert_eq!(samples(&written.unwrap()), [258, -2]);
    // Chunks may share data as long as that stays within the size.
    let (played, _) = convert("mp4_shared", &mp4(&[24; 4]), false);
    assert_eq!(played.unwrap().frames, 8);
    let error = open_bytes(&mp4(&[24; 300])).err().unwrap();
    assert!(error.contains("larger than the file"), "{error}");
    // One that is not in the file is silence between others, and missing after
    // them.
    let (played, written) = convert("mp4_gap", &mp4(&[24, 900_000, 24]), false);
    assert_eq!(played.unwrap().damaged, 1);
    assert_eq!(samples(&written.unwrap()), [258, -2, 0, 0, 258, -2]);
    let (played, _) = convert("mp4_end", &mp4(&[24, 24, 900_000]), false);
    let played = played.unwrap();
    assert_eq!((played.frames, played.missing, played.damaged), (4, 1, 0));
}

#[test]
fn matroska_packets() {
    let packet = packet();
    let tracks = [oc_mkv::mux::MuxTrack {
        number: 1,
        kind: oc_mkv::TrackKind::Audio,
        codec_id: "A_ALAC",
        codec_private: &COOKIE,
        width: 0,
        height: 0,
        sample_rate: 44100.0,
        channels: 1,
        bit_depth: 16,
        default_duration_ns: 0,
    }];
    let sample = |pts_ns| oc_mkv::mux::MuxSample {
        track_number: 1,
        pts_ns,
        data: &packet,
        keyframe: true,
    };
    let file = oc_mkv::mux::mux(&tracks, &[sample(0), sample(1_000_000)]);
    let (played, written) = convert("mkv", &file, false);
    assert!(played.unwrap().is_whole());
    assert_eq!(samples(&written.unwrap()), [258, -2, 258, -2]);
    let (played, _) = convert("mkv_cut", &file[..file.len() - 40], false);
    assert!(!played.unwrap().is_whole());
}

#[test]
fn edits_cut_only_what_they_can_tell_apart() {
    let edit = |media_time, segment_duration| oc_mp4::Edit {
        segment_duration,
        media_time,
        ..Default::default()
    };
    let pause = edit(-1, 100);
    let track = |scale: u32, start, duration| oc_mp4::Track {
        timescale: scale,
        stts: vec![(188, 4096 * scale / 48000)],
        edit_list: vec![pause, edit(start, duration)],
        ..Default::default()
    };
    let presented = track::presented;
    let check = |start, duration, ticks| presented(&track(48000, start, duration), ticks, 48000);
    // 770048 samples; the movie counts 80 of them at a time.
    assert_eq!(check(0, 9600, 600), (0, Some(768000)));
    assert_eq!(check(0, 9625, 600), (0, Some(770048)));
    assert_eq!(check(0, 9626, 600), (0, Some(770048)));
    assert_eq!(check(100, 0, 600), (100, Some(769948)));
    assert_eq!(check(1024, 5000, 48000), (1024, Some(5000)));
    assert_eq!(check(0, 770047, 48000), (0, Some(770047)));
    assert_eq!(check(i64::MAX, 5000, 48000), (770048, Some(0)));
    assert_eq!(check(0, u64::MAX, 1), (0, Some(770048)));
    // A track that does not count in samples does not know its last one.
    assert_eq!(presented(&track(48000, 0, 0), 600, 96000).1, None);
    let coarse = presented(&track(24000, 50, 9600), 600, 48000);
    assert_eq!(coarse, (100, Some(768000)));
}

/// Example 2 of RFC 9639, D.2: frames of 16 and 3 stereo samples.
const FLAC: &[u8] = include_bytes!("../../../oc-flac/tests/data/rfc9639_example_2.flac");
const FLAC_FRAMES: [std::ops::Range<usize>; 2] = [136..204, 204..227];

/// The sample values after the header of a WAVE file with two channels.
fn flac_samples(name: &str) -> Vec<i16> {
    samples(&convert(name, FLAC, false).1.unwrap())
}

#[test]
fn flac_files_are_checked_against_their_sum() {
    let (played, written) = convert("flac", FLAC, false);
    let played = played.unwrap();
    assert!(played.is_whole() && played.checksum == Some(true));
    assert_eq!((played.frames, played.good), (19, 2));
    let all = samples(&written.unwrap());
    assert_eq!((all.len(), &all[..4]), (38, &[10372, 6070, 18041, 10545][..]));

    let mut file = FLAC.to_vec();
    file[30] ^= 1;
    let (played, _) = convert("flac_sum", &file, false);
    let played = played.unwrap();
    assert!(!played.is_whole() && played.checksum == Some(false));
    // Without a sum there is nothing to say.
    file[26..42].fill(0);
    let (played, _) = convert("flac_no_sum", &file, false);
    let played = played.unwrap();
    assert!(played.is_whole() && played.checksum.is_none());

    // No signature, and something in front.
    let start = [&[7; 9], &FLAC[136..]].concat();
    let (played, written) = convert("flac_start", &start, false);
    assert!(played.unwrap().is_whole());
    assert_eq!(samples(&written.unwrap()), all);
}

#[test]
fn flac_frames_that_are_missing() {
    let all = flac_samples("flac_want1");
    // The first frame says what the second does not start with.
    let mut file = FLAC.to_vec();
    file[150] ^= 1;
    let (played, written) = convert("flac_first", &file, false);
    let played = played.unwrap();
    assert_eq!((played.frames, played.damaged, played.missing), (19, 1, 0));
    assert!(played.first_error.unwrap().starts_with("byte 136: "));
    assert_eq!(samples(&written.unwrap()), [&[0; 32], &all[32..]].concat());

    let (played, written) = convert("flac_cut", &FLAC[..220], false);
    let played = played.unwrap();
    assert_eq!((played.frames, played.missing), (16, 1));
    assert!(!played.is_whole());
    assert_eq!(samples(&written.unwrap()), all[..32]);

    let (played, written) = convert("flac_none", &FLAC[..150], false);
    assert!(played.is_err() && written.is_none());
}

/// A WAVE file has one format.
#[test]
fn a_flac_stream_that_changes_ends_with_an_error() {
    let mono = include_bytes!("../../../oc-flac/tests/data/rfc9639_example_3.flac");
    let (played, written) = convert("flac_mono", &[FLAC, &mono[42..]].concat(), false);
    let error = played.unwrap_err();
    assert!(error.contains("from 2 to 1 channels"), "{error}");
    assert_eq!(samples(&written.unwrap()), flac_samples("flac_want2"));
}

#[test]
fn flac_packets_in_containers() {
    let all = flac_samples("flac_want3");
    let blocks = &FLAC[4..136];
    let packets = FLAC_FRAMES.map(|range| &FLAC[range]);

    let page = |number: u32, bos, eos, serial, data: &[u8]| {
        let segments = vec![255; data.len() / 255];
        let segments = [&segments[..], &[(data.len() % 255) as u8]].concat();
        oc_ogg::Page {
            continued: false,
            bos,
            eos,
            granulepos: 0,
            serial,
            sequence: number,
            segments: &segments,
            data,
        }
        .to_bytes()
    };
    let first = [b"\x7fFLAC\x01\0\0\0", &FLAC[..42]].concat();
    let ogg = |serial| {
        [
            page(0, true, false, serial, &first),
            // Another stream between the two.
            page(0, true, false, 99, b"something else"),
            page(1, false, false, serial, &FLAC[68..130]),
            page(2, false, false, serial, packets[0]),
            page(1, false, true, 99, &[0xff; 20]),
            page(3, false, true, serial, packets[1]),
        ]
        .concat()
    };
    let (played, written) = convert("flac_ogg", &ogg(1), false);
    let played = played.unwrap();
    assert!(played.is_whole() && played.checksum == Some(true));
    assert_eq!(samples(&written.unwrap()), all);
    // Two streams, one after the other.
    let (played, written) = convert("flac_chain", &[ogg(1), ogg(2)].concat(), false);
    assert_eq!(played.unwrap().good, 4);
    assert_eq!(samples(&written.unwrap()), [&all[..], &all].concat());
    let cut = ogg(1);
    let (played, _) = convert("flac_ogg_cut", &cut[..cut.len() - 60], false);
    assert!(!played.unwrap().is_whole());

    let mut table = words(&[0, 2, 0, 19, 0, 0]);
    table.extend([68, 16, 23, 3]);
    let box_ = atom(b"dfLa", &[&[0; 4], blocks].concat());
    for cookie in [box_, Vec::new()] {
        let chunks = [caf_chunk(b"kuki", &cookie), caf_chunk(b"pakt", &table)];
        let file = caf(b"flac", [0, 0, 0, 2, 0], &chunks, &packets.concat());
        let (played, written) = convert("flac_caf", &file, false);
        let played = played.unwrap();
        assert!(played.is_whole() && played.checksum.is_some() != cookie.is_empty());
        assert_eq!(samples(&written.unwrap()), all);
    }

    let tracks = [oc_mkv::mux::MuxTrack {
        number: 1,
        kind: oc_mkv::TrackKind::Audio,
        codec_id: "A_FLAC",
        codec_private: &FLAC[..136],
        width: 0,
        height: 0,
        sample_rate: 44100.0,
        channels: 2,
        bit_depth: 16,
        default_duration_ns: 0,
    }];
    let sample = |number: usize| oc_mkv::mux::MuxSample {
        track_number: 1,
        pts_ns: 362_812 * number as i64,
        data: packets[number],
        keyframe: true,
    };
    let file = oc_mkv::mux::mux(&tracks, &[sample(0), sample(1)]);
    let (played, written) = convert("flac_mkv", &file, false);
    assert_eq!(played.unwrap().checksum, Some(true));
    assert_eq!(samples(&written.unwrap()), all);
}
