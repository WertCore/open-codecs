//! Fragmented files, compressed movie headers and files that end early.

use oc_mp4::{parse, Movie, Track};

fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&(body.len() as u32 + 8).to_be_bytes()[..], name, body].concat()
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_be_bytes()).collect()
}

/// A track without samples, and what its fragments leave out.
fn track(id: u32, defaults: [u32; 3]) -> (Vec<u8>, Vec<u8>) {
    let stbl = [
        atom(b"stts", &words(&[0, 0])),
        atom(b"stsc", &words(&[0, 0])),
        atom(b"stsz", &words(&[0, 0, 0])),
        atom(b"stco", &words(&[0, 0])),
    ];
    let mdia = [
        atom(b"mdhd", &words(&[0, 0, 0, 1000, 0, 0])),
        atom(b"minf", &atom(b"stbl", &stbl.concat())),
    ];
    let trak = [
        atom(
            b"tkhd",
            &words(&[[0, 0, 0, id].as_slice(), &[0; 17]].concat()),
        ),
        atom(b"mdia", &mdia.concat()),
    ];
    let trex = [0, id, 1, defaults[0], defaults[1], defaults[2]];
    (atom(b"trak", &trak.concat()), atom(b"trex", &words(&trex)))
}

fn moov(tracks: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
    let (traks, trexes): (Vec<_>, Vec<_>) = tracks.iter().cloned().unzip();
    let mvhd = atom(b"mvhd", &words(&[0, 0, 0, 500, 0]));
    let mvex = atom(b"mvex", &trexes.concat());
    atom(b"moov", &[mvhd, traks.concat(), mvex].concat())
}

/// A `traf`: the flags of `tfhd` with its fields, a time, and runs with flags
/// and everything after the count.
fn traf(tfhd: &[u32], time: Option<u32>, runs: &[&[u32]]) -> Vec<u8> {
    let mut out = atom(b"tfhd", &words(tfhd));
    out.extend(time.map_or(Vec::new(), |time| atom(b"tfdt", &words(&[0, time]))));
    out.extend(runs.iter().flat_map(|run| atom(b"trun", &words(run))));
    atom(b"traf", &out)
}

fn moof(trafs: &[Vec<u8>]) -> Vec<u8> {
    atom(b"moof", &[atom(b"mfhd", &[0; 8]), trafs.concat()].concat())
}

fn mdat(len: usize) -> Vec<u8> {
    atom(b"mdat", &vec![1; len])
}

fn times(track: &Track) -> Vec<(u32, u32)> {
    track.stts.clone()
}

const NOT_SYNC: u32 = 0x1_0000;

#[test]
fn runs_with_all_kinds_of_fields_and_offsets() {
    let moov = moov(&[track(1, [10, 4, NOT_SYNC]), track(2, [20, 6, 0])]);
    let start = moov.len() as u64;
    // Offsets from the `moof`, by 8.8.7.1 as it is the first. The first sample
    // has flags of its own. The next run follows, with every field.
    let first = |data: u32| {
        moof(&[
            traf(
                &[0, 1],
                Some(0),
                &[
                    &[5, 3, data, 0],
                    &[0xF00, 2, 11, 5, 0, 7, 12, 6, NOT_SYNC, (-3i32) as u32],
                ],
            ),
            // No offset and no flag for the `moof`: after the data before.
            traf(&[0, 2], Some(0), &[&[0, 2]]),
        ])
    };
    let data = first(0).len() as u32 + 8;
    let head = [moov, first(data), mdat(23 + 12)].concat();
    let second = head.len() as u64;
    // From the `moof` for both, with new defaults for the second track, sizes
    // alone, and a gap of 100 before the first.
    let make = |data: u32| {
        moof(&[
            traf(&[0x2_0000, 1], Some(53 + 100), &[&[0x201, 2, data, 9, 8]]),
            traf(&[0x2_0038, 2, 30, 7, NOT_SYNC], None, &[&[1, 2, data + 17]]),
        ])
    };
    let file = [head, make(make(0).len() as u32 + 8), mdat(17 + 14)].concat();
    let movie = parse(&file).unwrap();
    let (one, two) = (&movie.tracks[0], &movie.tracks[1]);

    let data = start + u64::from(data);
    let later = second + make(0).len() as u64 + 8;
    let places = |from: u64, sizes: &[u32]| {
        let mut at = from;
        let place = |&size: &u32| {
            at += u64::from(size);
            (at - u64::from(size), size)
        };
        sizes.iter().map(place).collect::<Vec<_>>()
    };
    let want = [places(data, &[4, 4, 4, 5, 6]), places(later, &[9, 8])].concat();
    assert_eq!(one.sample_table(), want);
    let want = [places(data + 23, &[6, 6]), places(later + 17, &[7, 7])].concat();
    assert_eq!(two.sample_table(), want);

    assert_eq!(times(one), [(3, 10), (1, 11), (1, 112), (2, 10)]);
    assert_eq!(times(two), [(2, 20), (2, 30)]);
    assert_eq!(one.ctts, [(3, 0), (1, 7), (1, -3), (2, 0)]);
    assert!(two.ctts.is_empty());
    let sync = |track: &Track| {
        (0..track.sample_count() as u32)
            .map(|i| track.is_sync(i))
            .collect::<Vec<_>>()
    };
    assert_eq!(sync(one), [true, false, false, true, false, false, false]);
    assert_eq!(sync(two), [true, true, false, false]);
    assert_eq!((one.duration, two.duration), (173, 100));
    // 173 of 1000 in a movie that counts 500.
    assert_eq!((movie.duration, one.start, one.missing), (87, 0, 0));
}

#[test]
fn a_piece_from_the_middle_starts_late() {
    let moov = moov(&[track(1, [10, 1, NOT_SYNC])]);
    let run = moof(&[traf(&[0x2_0000, 1], Some(5000), &[&[1, 3, 0]])]);
    let movie = parse(&[moov, run, mdat(3)].concat()).unwrap();
    let track = &movie.tracks[0];
    assert_eq!(
        (track.start, track.duration, times(track)),
        (5000, 30, vec![(3, 10)])
    );
    assert!(!track.is_sync(0), "a file can have no sync sample at all");
}

#[test]
fn a_file_that_ends_early_has_its_whole_samples() {
    let moov = moov(&[track(1, [10, 10, 0]), track(2, [10, 10, 0])]);
    let piece = |data: u32| {
        moof(&[
            traf(&[0x2_0000, 1], None, &[&[0x801, 3, data, 1, 2, 3]]),
            traf(&[0x2_0000, 2], None, &[&[1, 3, data + 30]]),
        ])
    };
    let piece = [piece(piece(0).len() as u32 + 8), mdat(60)].concat();
    let file = [moov, piece.repeat(3)].concat();
    let counts = |file: &[u8]| -> Vec<(usize, usize, u64, usize)> {
        let movie = parse(file).unwrap();
        let count = |track: &Track| {
            let offsets = track.ctts.iter().map(|run| run.0 as usize).sum();
            (
                track.sample_count(),
                track.missing,
                track.sum_stts(),
                offsets,
            )
        };
        movie.tracks.iter().map(count).collect()
    };
    assert_eq!(counts(&file), [(9, 0, 90, 9), (9, 0, 90, 0)]);
    // In the last data, in front of the last header, and in it.
    assert_eq!(
        counts(&file[..file.len() - 1]),
        [(9, 0, 90, 9), (8, 1, 80, 0)]
    );
    assert_eq!(
        counts(&file[..file.len() - 41]),
        [(7, 2, 70, 7), (6, 3, 60, 0)]
    );
    let before = file.len() - piece.len();
    assert_eq!(counts(&file[..before]), [(6, 0, 60, 6), (6, 0, 60, 0)]);
    assert_eq!(counts(&file[..before + 50]), [(6, 0, 60, 6), (6, 0, 60, 0)]);
    for cut in 0..file.len() {
        let _ = parse(&file[..cut]);
    }
}

#[test]
fn a_missing_header_is_named() {
    let error = |file: &[u8]| parse(file).unwrap_err().to_string();
    let ftyp = atom(b"ftyp", b"isom\0\0\0\0");
    let moov = moov(&[track(1, [10, 10, 0])]);
    assert!(error(&[&ftyp[..], &mdat(50)].concat()).contains("no movie header"));
    let mut cut = mdat(50);
    cut[..4].copy_from_slice(&1_000_000u32.to_be_bytes());
    assert!(error(&[&ftyp[..], &cut].concat()).contains("no movie header"));
    let file = [&ftyp[..], &mdat(50), &moov].concat();
    assert!(error(&file[..file.len() - 1]).contains("ends in its movie header"));
    assert!(parse(&file).is_ok());
    // A still image has none.
    assert!(parse(&[&ftyp[..], &atom(b"meta", &[0; 4]), &mdat(50)].concat()).is_ok());
}

/// Counts of samples that no data stands behind share the room of the file.
#[test]
fn runs_without_fields_take_from_the_same_room() {
    let moov = moov(&[track(1, [1, 1, 0]), track(2, [1, 0, 0])]);
    let run = [u32::MAX, 1, 0].map(|count| vec![0, count]);
    let runs: Vec<&[u32]> = run.iter().map(|run| run.as_slice()).collect();
    let piece = moof(&[traf(&[0, 1], None, &runs), traf(&[0, 2], None, &runs)]);
    let file = [moov, piece.repeat(4000)].concat();
    let samples = |movie: &Movie| -> usize { movie.tracks.iter().map(|t| t.stsz.len()).sum() };
    let movie = parse(&file).unwrap();
    assert!(samples(&movie) <= 10_000_000, "{}", samples(&movie));
    // A time that is far off makes one sample long, and no more of them.
    let far = moof(&[traf(&[0, 1], Some(u32::MAX), &[&[0, 1]])]);
    let movie = parse(&[moov_of_one(), far.repeat(100)].concat()).unwrap();
    assert!(movie.tracks[0].stts.len() <= 200);
}

fn moov_of_one() -> Vec<u8> {
    moov(&[track(1, [1, 1, 0])])
}

/// A movie header as old versions of QuickTime compressed it, but for the
/// compression: the data is one stored block.
#[test]
fn compressed_movie_headers() {
    let plain = moov(&[track(7, [1, 1, 0])]);
    let len = plain.len() as u16;
    let stored = [
        &[0x78, 0x01, 1][..],
        &len.to_le_bytes(),
        &(!len).to_le_bytes(),
        &plain,
        &[0; 4],
    ];
    let file = |method: &[u8; 4], size: u32, inner: &[u8]| {
        let cmvd = [&size.to_be_bytes()[..], inner].concat();
        let cmov = [atom(b"dcom", method), atom(b"cmvd", &cmvd)].concat();
        atom(b"moov", &atom(b"cmov", &cmov))
    };
    let stored = stored.concat();
    let size = plain.len() as u32;
    let movie = parse(&file(b"zlib", size, &stored)).unwrap();
    assert_eq!((movie.timescale, movie.tracks[0].id), (500, 7));
    let error = |file: Vec<u8>| parse(&file).unwrap_err().to_string();
    assert!(error(file(b"adec", size, &stored)).contains("not compressed with zlib"));
    assert!(error(file(b"zlib", size - 1, &stored)).contains("longer than"));
    assert!(error(file(b"zlib", u32::MAX, &stored)).contains("over 64 MB"));
    assert!(error(file(b"zlib", size, &stored[..40])).contains("truncated"));
    // 300 MB of zeros, whatever size is declared.
    let mut zeros = vec![0x78, 0xda, 0xec, 0xc1, 1, 1, 0, 0, 0, 0x80, 0x90, 0xfe];
    zeros.extend([0xaf, 0xee, 0x08, 0x0a]);
    zeros.resize(300_000, 0);
    for size in [size, 64 << 20] {
        assert!(error(file(b"zlib", size, &zeros)).contains("longer than"));
    }
    // One in the other is not unpacked any further.
    let twice = file(b"zlib", size, &stored);
    let len = twice.len() as u16;
    let stored = [
        &[0x78, 0x01, 1][..],
        &len.to_le_bytes(),
        &(!len).to_le_bytes(),
        &twice,
        &[0; 4],
    ];
    assert!(parse(&file(b"zlib", len.into(), &stored.concat()))
        .unwrap()
        .tracks
        .is_empty());
}
