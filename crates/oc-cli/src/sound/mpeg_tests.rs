use super::ogg_tests::play_file;

const SHORT: &[u8] = include_bytes!("../../../oc-mp3/tests/data/short.mp3");

/// The frames of a file without the one that has facts in place of sound.
fn frames() -> Vec<&'static [u8]> {
    let frames = oc_mp3::frames(SHORT);
    let sound = frames.iter().filter(|f| !oc_mp3::is_metadata_frame(f));
    sound
        .map(|f| &SHORT[f.offset..f.offset + f.header.frame_len])
        .collect()
}

/// A frame of silence: 44.1 kHz with two channels, or with one.
fn silent(mono: bool) -> Vec<u8> {
    let mut frame = vec![0; 417];
    let mode = if mono { 0xC4 } else { 0x04 };
    frame[..4].copy_from_slice(&[0xFF, 0xFB, 0x90, mode]);
    frame
}

/// A chunk of RIFF.
fn chunk(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let pad = &[0][..body.len() % 2];
    [name, &(body.len() as u32).to_le_bytes()[..], body, pad].concat()
}

/// An AVI file with sound of this format in these chunks.
fn avi(format: &[u8], chunks: &[&[u8]]) -> Vec<u8> {
    let mut header = vec![0; 48];
    header[..4].copy_from_slice(b"auds");
    header[20] = 1;
    header[24] = 1;
    let strl = [
        b"strl",
        &chunk(b"strh", &header)[..],
        &chunk(b"strf", format),
    ]
    .concat();
    let hdrl = [
        b"hdrl",
        &chunk(b"avih", &[0; 56])[..],
        &chunk(b"LIST", &strl),
    ]
    .concat();
    let chunks = chunks.iter().flat_map(|data| chunk(b"00wb", data));
    let movi = [&b"movi"[..], &chunks.collect::<Vec<u8>>()].concat();
    let riff = [b"AVI ", &chunk(b"LIST", &hdrl)[..], &chunk(b"LIST", &movi)].concat();
    chunk(b"RIFF", &riff)
}

fn wave_format(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
    let block = channels * bits / 8;
    let mut format = [tag, channels].map(u16::to_le_bytes).concat();
    format.extend(
        [rate, rate * u32::from(block)]
            .map(u32::to_le_bytes)
            .concat(),
    );
    format.extend([block, bits, 0].map(u16::to_le_bytes).concat());
    format
}

#[test]
fn the_same_as_all_at_once() {
    let expected = oc_mp3::decode(SHORT).unwrap();
    assert!(expected.trimmed().len() < expected.samples.len());
    assert!(expected.samples.iter().any(|sample| sample.abs() > 0.2));
    let (played, parts) = play_file("mp3", SHORT.to_vec()).unwrap();
    assert!(played.is_whole());
    assert_eq!(parts, [expected.trimmed()]);

    // Tags around it, and one that is larger than what is read at once.
    let mut file = b"ID3\x04\0\0\0\x06\0\0".to_vec();
    file.resize(10 + (6 << 14), 0xFF);
    file.extend(SHORT);
    file.extend([&b"TAG"[..], &[0xFF; 125]].concat());
    let (played, tagged) = play_file("mp3_tags", file).unwrap();
    assert!(played.is_whole());
    assert_eq!(tagged, parts);

    // AVI cuts it anywhere.
    let pieces: Vec<&[u8]> = SHORT.chunks(101).collect();
    let file = avi(&wave_format(0x55, 1, 22050, 0), &pieces);
    let (played, in_avi) = play_file("mp3_avi", file).unwrap();
    assert!(played.is_whole());
    assert_eq!(in_avi, parts);
}

#[test]
fn what_is_damaged_stays_as_long() {
    let frames = frames();
    let all = oc_mp3::decode(&frames.concat()).unwrap().samples;
    // Bytes between the frames, which are no frame.
    let junk = frames.join(&[0xFF, 0xFB, 0][..]);
    assert_eq!(play_file("mp3_junk", junk).unwrap().1, [&all[..]]);

    // Without the first frame, those that need its data are silence.
    let (played, parts) = play_file("mp3_cut", frames[3..].concat()).unwrap();
    let length = all.len() / frames.len();
    assert!(played.damaged > 0 && played.first_error.is_some());
    assert_eq!(parts[0].len(), (frames.len() - 3) * length);
    let silence = played.damaged as usize * length;
    assert!(parts[0][..silence].iter().all(|&sample| sample == 0.0));
    // The next one has nothing to overlap with.
    let same = silence + 2 * length;
    assert_eq!(parts[0][same..], all[3 * length + same..]);

    // The last one is not all there.
    let bytes = frames.concat();
    let (played, parts) = play_file("mp3_end", bytes[..bytes.len() - 9].to_vec()).unwrap();
    assert_eq!(parts[0].len(), all.len());
    assert!(played.good + 1 >= frames.len() as u64);
}

#[test]
fn another_format_is_another_file() {
    let (stereo, mono) = (silent(false), silent(true));
    let file = [stereo.repeat(3), mono.repeat(4), stereo.repeat(2)].concat();
    let (played, parts) = play_file("mp3_formats", file).unwrap();
    assert_eq!((played.parts, played.frames), (3, 9 * 1152));
    let lengths = parts.iter().map(|part| part.len() / 1152);
    assert_eq!(lengths.collect::<Vec<_>>(), [6, 4, 4]);
    // One header that says something else is none.
    let file = [stereo.repeat(3), mono, stereo.repeat(3)].concat();
    let (played, parts) = play_file("mp3_one", file).unwrap();
    assert_eq!((played.parts, parts[0].len()), (1, 6 * 2 * 1152));
}

#[test]
fn what_is_no_sound_is_not_played() {
    let mut state = 1u32;
    let noise = (0..300_000).map(|_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    });
    let error = play_file("noise", noise.collect()).unwrap_err();
    assert!(error.contains("no codec"), "{error}");
    let file = avi(&wave_format(0x55, 1, 22050, 0), &[&[0; 5000]]);
    let error = play_file("mp3_none", file).unwrap_err();
    assert!(error.contains("no MPEG audio"), "{error}");
}

#[test]
fn samples_in_avi() {
    let samples: Vec<u8> = (0..60u8).collect();
    // Chunks that end within a sample.
    let pieces: Vec<&[u8]> = samples.chunks(7).collect();
    let (played, parts) = play_file("pcm_avi", avi(&wave_format(1, 2, 8000, 24), &pieces)).unwrap();
    assert!(played.is_whole());
    let expected = samples.chunks(3).map(|s| {
        let value = i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8;
        value as f32 / 8_388_608.0
    });
    assert_eq!(parts, [expected.collect::<Vec<_>>()]);
    let file = avi(&wave_format(2, 2, 8000, 4), &pieces);
    let error = play_file("adpcm_avi", file).unwrap_err();
    assert!(error.contains("ADPCM"), "{error}");
}
