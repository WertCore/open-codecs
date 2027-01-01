//! Sample tables that claim more than they or the file have, and edit lists.

use oc_mp4::{parse, Edit, Movie};

fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&(body.len() as u32 + 8).to_be_bytes()[..], name, body].concat()
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_be_bytes()).collect()
}

fn trak(tables: &[(&[u8; 4], &[u32])]) -> Vec<u8> {
    let tables: Vec<_> = tables
        .iter()
        .map(|(name, body)| atom(name, &words(body)))
        .collect();
    let minf = atom(b"minf", &atom(b"stbl", &tables.concat()));
    atom(b"trak", &atom(b"mdia", &minf))
}

fn samples(movie: &Movie) -> usize {
    movie.tracks.iter().map(|track| track.stsz.len()).sum()
}

#[test]
fn tables_are_no_longer_than_their_boxes() {
    let huge = u32::MAX;
    let track = trak(&[
        (b"stts", &[0, huge, 3, 1024]),
        (b"ctts", &[0, huge]),
        (b"stsz", &[0, 0, huge, 10, 20]),
        (b"stco", &[0, huge, 48, 60]),
        (b"stsc", &[0, huge, 1, huge, 1]),
        (b"stss", &[0, huge, 1]),
    ]);
    let movie = parse(&atom(b"moov", &track)).unwrap();
    let track = &movie.tracks[0];
    assert_eq!(track.stts, [(3, 1024)]);
    assert_eq!(track.stsz, [10, 20]);
    assert_eq!(track.stco, [48, 60]);
    assert_eq!(track.stsc, [(1, huge, 1)]);
    assert_eq!(track.stss, [1]);
    assert!(track.ctts.is_empty());
    assert_eq!(track.sample_table(), [(48, 10), (58, 20)]);
}

#[test]
fn all_tracks_share_the_room_for_samples_of_one_size() {
    // Each track alone has as many samples as the file has bytes.
    let track = trak(&[(b"stsz", &[0, 1, u32::MAX])]);
    let file = atom(b"moov", &track.repeat(3000));
    let movie = parse(&file).unwrap();
    assert_eq!(movie.tracks.len(), 1000);
    assert_eq!(samples(&movie), 10_000_000);
    // The first tracks have what the file has room for, the last nothing.
    assert_eq!(movie.tracks[0].stsz.len(), file.len());
    assert!(movie.tracks[999].stsz.is_empty());

    let track = trak(&[(b"stsz", &[0, 100, u32::MAX])]);
    let file = atom(b"moov", &track.repeat(3000));
    assert_eq!(samples(&parse(&file).unwrap()), 1000 * (file.len() / 100));
}

#[test]
fn all_movie_boxes_share_it_too() {
    let track = trak(&[(b"stsz", &[0, 1, u32::MAX])]);
    // Many tracks, many movie boxes, and both.
    for (tracks, movies) in [(3000, 1), (1, 3000), (60, 60)] {
        let file = atom(b"moov", &track.repeat(tracks)).repeat(movies);
        let movie = parse(&file).unwrap();
        // Only the first movie box counts.
        assert_eq!(movie.tracks.len(), tracks.min(1000));
        let first = file.len().min(10_000_000);
        assert_eq!(movie.tracks[0].stsz.len(), first);
        assert_eq!(samples(&movie), (tracks.min(1000) * first).min(10_000_000));
        assert_eq!(movie.top_level.len(), movies);
    }
    let first = atom(b"moov", &trak(&[(b"stsz", &[0, 0, 1, 7])]));
    let other = atom(b"moov", &trak(&[(b"stsz", &[0, 0, 1, 9])]));
    let movie = parse(&[first, other].concat()).unwrap();
    assert_eq!(movie.tracks[0].stsz, [7]);
}

#[test]
fn a_child_does_not_reach_past_its_parent() {
    // Every track says its tables go on to the end of the file, where the
    // only real one is.
    let sizes = atom(b"stsz", &words(&[0, 0, 1000]));
    let stbl = atom(b"stbl", &[sizes, words(&[7; 1000])].concat());
    let mut inner = stbl[..24].to_vec();
    inner[8..12].copy_from_slice(&1_000_000u32.to_be_bytes());
    let liar = atom(b"trak", &atom(b"mdia", &atom(b"minf", &inner)));
    let file = atom(b"moov", &[liar.repeat(900), stbl].concat());
    let movie = parse(&file).unwrap();
    assert_eq!((movie.tracks.len(), samples(&movie)), (0, 0));

    // A size of 64 bits that is small in its lower half.
    let mut wide = [&1u32.to_be_bytes()[..], b"trak"].concat();
    wide.extend(((1u64 << 32) + 16).to_be_bytes());
    assert!(parse(&atom(b"moov", &wide)).unwrap().tracks.is_empty());
}

#[test]
fn lists_of_boxes_and_brands_end() {
    let file = atom(b"free", &[]).repeat(1_000_100);
    assert_eq!(parse(&file).unwrap().top_level.len(), 1_000_000);
    let file = atom(b"ftyp", &[b' '; 9000]).repeat(3);
    assert_eq!(parse(&file).unwrap().compatible_brands.len(), 1000);
}

#[test]
fn long_raw_audio_keeps_all_samples() {
    // Forty seconds of 16-bit stereo, a second to a chunk.
    let (rate, seconds) = (48000u32, 40);
    let count = rate * seconds;
    let media = vec![0; 4 * count as usize];
    let chunks: Vec<u32> = (0..seconds).map(|second| 8 + second * rate * 4).collect();
    let stco = [&[0, seconds], &chunks[..]].concat();
    let track = trak(&[
        (b"stts", &[0, 1, count, 1]),
        (b"stsz", &[0, 4, count]),
        (b"stsc", &[0, 1, 1, rate, 1]),
        (b"stco", &stco),
    ]);
    let file = [atom(b"mdat", &media), atom(b"moov", &track)].concat();
    let track = &parse(&file).unwrap().tracks[0];
    assert_eq!(track.sample_count(), count as usize);
    assert_eq!(track.constant_samples, count as u64);
    let table = track.sample_table();
    assert_eq!(table.len(), count as usize);
    assert_eq!(table.last(), Some(&(4 + 4 * count as u64, 4)));
}

#[test]
fn edit_lists_of_both_versions() {
    let edits = |body: &[u32]| {
        let trak = trak(&[]);
        let edts = atom(b"edts", &atom(b"elst", &words(body)));
        let moov = atom(
            b"moov",
            &atom(b"trak", &[edts, trak[8..].to_vec()].concat()),
        );
        parse(&moov).unwrap().tracks[0].edit_list.clone()
    };
    let edit = |segment_duration, media_time| Edit {
        segment_duration,
        media_time,
        rate_integer: 1,
        rate_fraction: 0,
    };
    let one = 1 << 16;
    let want = [edit(50, -1), edit(9000, 1024)];
    let none = u32::MAX;
    assert_eq!(edits(&[0, 2, 50, none, one, 9000, 1024, one]), want);
    let long = [1 << 24, 2, 0, 50, none, none, one, 0, 9000, 0, 1024, one];
    assert_eq!(edits(&long), want);
    assert!(edits(&[0, none]).is_empty());
}
