use std::io::Cursor;
use std::path::PathBuf;

use oc_ogg::Page;

use super::opus::{ts, MAPPING};
use super::packets::Source;
use super::pages::{find, headers};
use super::{open, part_path, Played, Track};

const STEREO: &[u8] = include_bytes!("../../../oc-opus/tests/data/stereo.opus");
const MONO: &[u8] = include_bytes!("../../../oc-opus/tests/data/mono_fec.opus");
const VORBIS: &[u8] = include_bytes!("../../../oc-vorbis/tests/data/short.ogg");
/// Both files have 0.9 seconds.
const FRAMES: usize = 43_200;

fn pages(mut file: &[u8]) -> Vec<Page<'_>> {
    let mut pages = Vec::new();
    while !file.is_empty() {
        let (page, size) = Page::parse(file).unwrap();
        pages.push(page);
        file = &file[size..];
    }
    pages
}

fn join(pages: &[Page<'_>]) -> Vec<u8> {
    pages.iter().flat_map(Page::to_bytes).collect()
}

fn path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("oc_opus_{}_{name}.f32", std::process::id()))
}

/// What a file becomes, and the samples of each part.
pub(super) fn play_file(name: &str, file: Vec<u8>) -> Result<(Played, Vec<Vec<f32>>), String> {
    let track = open(Box::new(Cursor::new(file)))?;
    play_track(name, track.ok_or("no codec that is known")?)
}

fn play_track(name: &str, mut track: Track) -> Result<(Played, Vec<Vec<f32>>), String> {
    let path = path(name);
    let played = track.write(&path, true)?;
    let parts = (1..=played.parts).map(|part| {
        let path = match part {
            1 => path.clone(),
            part => part_path(&path, part),
        };
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let samples = bytes.chunks_exact(4);
        samples
            .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
            .collect()
    });
    let parts = parts.collect();
    Ok((played, parts))
}

#[test]
fn streams_one_after_the_other() {
    let (played, stereo) = play_file("stereo", STEREO.to_vec()).unwrap();
    assert!(played.is_whole());
    assert_eq!(stereo[0].len(), 2 * FRAMES);
    let (_, mono) = play_file("mono", MONO.to_vec()).unwrap();
    assert_eq!(mono[0].len(), FRAMES);

    let (played, parts) = play_file("same", [STEREO, STEREO].concat()).unwrap();
    assert!(played.is_whole());
    assert_eq!(parts, [[&stereo[0][..], &stereo[0]].concat()]);

    let chain = [STEREO, MONO, MONO, STEREO].concat();
    let (played, parts) = play_file("other", chain).unwrap();
    assert!(played.is_whole());
    assert_eq!((played.parts, played.frames), (3, 4 * FRAMES as u64));
    assert_eq!(parts[0], stereo[0]);
    assert_eq!(parts[1], [&mono[0][..], &mono[0]].concat());
    assert_eq!(parts[2], stereo[0]);
}

#[test]
fn vorbis_is_read_the_same_way() {
    let (played, whole) = play_file("vorbis", VORBIS.to_vec()).unwrap();
    assert!(played.is_whole());
    let decoded = oc_vorbis::decode_ogg(VORBIS).unwrap();
    assert_eq!(whole[0], decoded.wave_ordered_samples());

    let chain = [VORBIS, VORBIS, STEREO, VORBIS].concat();
    let (_, parts) = play_file("vorbis_chain", chain).unwrap();
    // Streams of another codec are left out.
    assert_eq!(parts, [[&whole[0][..], &whole[0], &whole[0]].concat()]);

    let pages = pages(VORBIS);
    let sound = pages.iter().position(|page| page.granulepos > 0).unwrap();
    for missing in sound..pages.len() - 1 {
        let mut pages = pages.clone();
        pages.remove(missing);
        let (played, parts) = play_file("vorbis_gap", join(&pages)).unwrap();
        assert!(played.left_out);
        assert_eq!(parts[0].len(), whole[0].len());
        // The last page does not say where it starts, only where it ends.
        if missing + 1 < pages.len() {
            let end = whole[0].len() - 500;
            assert!(parts[0][end..] == whole[0][end..], "{missing}");
        }
    }
}

#[test]
fn another_stream_between_the_pages() {
    let (_, expected) = play_file("alone", STEREO.to_vec()).unwrap();
    let pages = pages(STEREO);
    let mut file = Vec::new();
    for (number, page) in pages.iter().enumerate() {
        let other = Page {
            continued: false,
            bos: number == 0,
            eos: false,
            granulepos: 0,
            serial: page.serial ^ 1,
            sequence: number as u32,
            segments: &[7],
            data: b"unknown",
        };
        let parts = [other.to_bytes(), page.to_bytes()];
        file.extend(parts.concat());
    }
    let (_, parts) = play_file("between", file).unwrap();
    assert_eq!(parts, expected);
}

#[test]
fn a_page_that_is_not_there() {
    let files = [("gap2", STEREO, 2), ("gap1", MONO, 1)];
    for ((name, file, channels), missing) in
        files.into_iter().flat_map(|f| [(f, 2), (f, 3), (f, 5)])
    {
        let (_, whole) = play_file(name, file.to_vec()).unwrap();
        let mut pages = pages(file);
        pages.remove(missing);
        let (played, parts) = play_file(name, join(&pages)).unwrap();
        assert!(played.left_out && played.damaged == 0);
        // The sound after the gap is where it was.
        assert_eq!(parts[0].len(), FRAMES * channels);
        if missing == 5 {
            // Nothing but the last page is left, too little for CELT to get going.
            continue;
        }
        let end = parts[0].len() - 2000;
        let error: f32 = (end..parts[0].len())
            .map(|n| (parts[0][n] - whole[0][n]).powi(2))
            .sum();
        let power: f32 = whole[0][end..].iter().map(|s| s * s).sum();
        assert!(error < 0.05 * power, "{name}: {error} of {power}");
    }
}

#[test]
fn a_last_page_that_ends_in_the_middle() {
    let mut pages = pages(STEREO);
    let last = pages.last_mut().unwrap();
    last.granulepos -= 2000;
    let (played, parts) = play_file("end", join(&pages)).unwrap();
    assert!(played.is_whole());
    assert_eq!(parts[0].len(), 2 * (FRAMES - 2000));
}

/// A track of a transport stream with these PES packets.
fn transport(config: &[u8], packets: &[Vec<u8>]) -> Track {
    let descriptors = [&[0x7F, config.len() as u8 + 1, 0x80], config].concat();
    let (mut file, mut counter) = (Vec::new(), 0);
    for data in packets {
        let [high, low] = ((data.len() + 3) as u16).to_be_bytes();
        let packet = [&[0, 0, 1, 0xBD, high, low, 0x80, 0, 0], &data[..]].concat();
        for (n, part) in packet.chunks(184).enumerate() {
            let start = if n == 0 { 0x41 } else { 0x01 };
            let stuffing = 184 - part.len();
            let adaptation = if stuffing > 0 { 0x30 } else { 0x10 };
            file.extend([0x47, start, 0, adaptation | counter]);
            let fill = [&[stuffing.saturating_sub(1) as u8, 0][..], &[0xFF; 182]].concat();
            file.extend(&fill[..stuffing]);
            file.extend(part);
            counter = (counter + 1) & 15;
        }
    }
    let source: Box<dyn Source> = Box::new(Cursor::new(file));
    let stream = oc_ts::ElementaryStream::new(source, 0x100).unwrap();
    ts(stream, &descriptors).unwrap()
}

#[test]
fn access_units_and_their_trims() {
    let mut source: Box<dyn Source> = Box::new(Cursor::new(STEREO));
    let (serial, _) = find(&mut source, MAPPING.starts).unwrap().unwrap();
    let mut packets = headers(&mut source, serial, usize::MAX).unwrap();
    packets.drain(..2);
    let count = packets.len();
    let units = packets.iter().enumerate().map(|(number, packet)| {
        let (start, end) = match number {
            0 => (312, 0),
            _ if number + 1 == count => (0, count * 960 - 312 - FRAMES),
            _ => (0, 0),
        };
        let mut unit = vec![0x7F, 0xF8];
        unit.extend(vec![255; packet.len() / 255]);
        unit.push((packet.len() % 255) as u8);
        unit.extend((start as u16).to_be_bytes());
        unit.extend((end as u16).to_be_bytes());
        unit.extend(packet);
        unit
    });
    let units: Vec<_> = units.collect();
    let (_, expected) = play_file("as_ogg", STEREO.to_vec()).unwrap();
    let together = transport(&[2], &[units.concat()]);
    let (played, parts) = play_track("units", together).unwrap();
    assert!(played.is_whole());
    assert_eq!(parts, expected);

    // A unit that is cut off is silence of the length of the one before.
    let mut cut = units.clone();
    cut[5].truncate(20);
    let (played, parts) = play_track("cut", transport(&[2], &cut)).unwrap();
    assert_eq!((played.damaged, parts[0].len()), (1, 2 * FRAMES));
}

/// 255 channels of a stream that says nothing for 120 ms in two bytes.
#[test]
fn much_sound_in_a_small_file_is_not_held() {
    let config = [&[0x81, 255, 255][..], &[0; 33]].concat();
    let silence = vec![0x0B, 6];
    let mut track = transport(&config, &vec![silence.clone(); 2000]);
    assert_eq!((track.channels, track.length), (255, Some(2000 * 5760)));
    // Known before anything is written.
    let path = path("large");
    let error = track.write(&path, false).unwrap_err();
    assert!(error.contains("too long"), "{error}");
    assert!(!path.exists());
}

/// Damaged files may not become anything, but nothing may panic or go on for ever.
#[test]
fn any_damage() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % below as u64) as usize
    };
    let (stereo, mono) = (pages(STEREO), pages(MONO));
    for _ in 0..60 {
        let mut pages: Vec<Page<'_>> = [&stereo[..], &mono, &stereo].concat();
        let mut data: Vec<Vec<u8>> = pages.iter().map(|page| page.data.to_vec()).collect();
        for _ in 0..random(5) {
            let (a, b) = (random(pages.len()), random(pages.len()));
            match random(6) {
                0 => pages.swap(a, b),
                1 => pages[a].granulepos = random(usize::MAX) as i64,
                2 => pages[a].eos ^= true,
                3 => pages[a].bos ^= true,
                4 => pages[a].serial = pages[b].serial,
                // Its checksum will be right again.
                _ => {
                    let at = random(data[a].len());
                    data[a][at] = random(256) as u8;
                }
            }
        }
        let pages = pages
            .iter()
            .zip(&data)
            .filter(|(page, data)| page.data.len() == data.len());
        let bytes = pages.map(|(page, data)| Page { data, ..*page }.to_bytes());
        let mut file = bytes.collect::<Vec<_>>().concat();
        if random(3) == 0 {
            file.truncate(random(file.len()));
        }
        if let Ok((played, parts)) = play_file("damage", file) {
            let frames: u64 = played.frames;
            assert!(frames < 30 * 48_000, "{frames}");
            assert!(parts.iter().flatten().all(|sample| sample.is_finite()));
        }
    }
}

#[test]
fn as_loud_as_the_tags_say() {
    use super::Codec;
    use oc_opus::Loudness;

    let comments = b"OpusTags\0\0\0\0\x01\0\0\0\x15\0\0\0R128_TRACK_GAIN=-1541";
    let segments = [comments.len() as u8];
    let mut file = pages(STEREO);
    (file[1].segments, file[1].data) = (&segments, comments);
    let file: Vec<u8> = file.iter().flat_map(|page| page.to_bytes()).collect();
    let play = |name, loudness| {
        let mut track = open(Box::new(Cursor::new(file.clone()))).unwrap().unwrap();
        if let (Codec::Opus(opus), Some(loudness)) = (&mut track.codec, loudness) {
            opus.set_loudness(loudness);
        }
        play_track(name, track).unwrap().1.remove(0)
    };
    let (_, expected) = play_file("loud", STEREO.to_vec()).unwrap();
    assert_eq!(play("loud_not", None), expected[0]);
    // There is none for the album.
    let album = play("loud_album", Some(Loudness::Album));
    assert_eq!(play("loud_track", Some(Loudness::Track)), album);
    for (&quiet, &sample) in album.iter().zip(&expected[0]) {
        assert!((quiet - sample * 0.500_03).abs() < 1e-5);
    }
}
