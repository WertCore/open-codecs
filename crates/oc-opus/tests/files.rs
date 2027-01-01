//! Small files of every mode against what libopus decodes, of which every 37th sample
//! is kept in `tests/data`, and sound that is lost.

use oc_opus::{is_head, Decoder, Head, StreamDecoder};

/// The packets of an Ogg file, and the samples to play.
fn open(mut file: &[u8]) -> (Head, Vec<Vec<u8>>, usize) {
    let (mut packets, mut end) = (Vec::new(), 0);
    while !file.is_empty() {
        end = u64::from_le_bytes(file[6..14].try_into().unwrap()) as usize;
        let (segments, mut body) = file[27..].split_at(usize::from(file[26]));
        // No packet of these files goes on over pages.
        let mut packet = Vec::new();
        for &size in segments {
            packet.extend_from_slice(&body[..usize::from(size)]);
            body = &body[usize::from(size)..];
            if size < 255 {
                packets.push(std::mem::take(&mut packet));
            }
        }
        file = body;
    }
    assert!(is_head(&packets[0]));
    let head = Head::parse(&packets[0]).unwrap();
    let skip = usize::from(head.pre_skip);
    (head, packets.split_off(2), end - skip)
}

fn decode(head: &Head, packets: &[Vec<u8>], length: usize) -> Vec<f32> {
    let mut decoder = Decoder::new(head.clone());
    let mut out = Vec::new();
    for packet in packets {
        decoder.decode(packet, &mut out).unwrap();
        assert!(!decoder.is_damaged());
    }
    out.drain(..usize::from(head.pre_skip) * head.channels);
    out.truncate(length * head.channels);
    out
}

/// The largest difference, and the power of all of them as a part of the sound's.
fn compare(file: &[u8], reference: &[u8]) -> (f32, f64) {
    let (head, packets, length) = open(file);
    let ours = decode(&head, &packets, length);
    let reference = reference.chunks_exact(4);
    let reference = reference.map(|s| f32::from_le_bytes(s.try_into().unwrap()));
    assert_eq!(reference.len(), ours.len().div_ceil(37));
    let (mut largest, mut error, mut power) = (0f32, 0f64, 0f64);
    for (reference, &ours) in reference.zip(ours.iter().step_by(37)) {
        largest = largest.max((reference - ours).abs());
        error += f64::from(reference - ours).powi(2);
        power += f64::from(reference).powi(2);
    }
    (largest, error / power)
}

#[test]
fn celt_is_the_same_but_for_rounding() {
    let file = include_bytes!("data/celt.opus");
    let (largest, _) = compare(file, include_bytes!("data/celt.f32"));
    assert!(largest < 5e-7, "{largest}");
}

/// The filter from the rate of SILK to 48 kHz is our own.
#[test]
fn silk_and_hybrid_sound_the_same() {
    let files: [(&[u8], &[u8]); 2] = [
        (
            include_bytes!("data/stereo.opus"),
            include_bytes!("data/stereo.f32"),
        ),
        (
            include_bytes!("data/mono_fec.opus"),
            include_bytes!("data/mono_fec.f32"),
        ),
    ];
    for (file, reference) in files {
        let (largest, error) = compare(file, reference);
        assert!(largest < 3e-3 && error < 1e-4, "{largest} {error}");
    }
}

#[test]
fn copies_of_lost_frames_are_better_than_what_is_made_up() {
    let (_, packets, _) = open(include_bytes!("data/mono_fec.opus"));
    let (mut with_copies, mut made_up, mut power) = (0.0, 0.0, 0.0);
    for lost in 5..packets.len() - 1 {
        let mut decoders = [0; 3].map(|_| StreamDecoder::new(1));
        let mut out = [vec![], vec![], vec![]];
        for (decoder, out) in decoders.iter_mut().zip(&mut out) {
            for packet in &packets[..lost] {
                decoder.decode(packet, out).unwrap();
            }
            out.clear();
        }
        let next = &packets[lost + 1];
        decoders[0].decode(&packets[lost], &mut out[0]).unwrap();
        decoders[1].recover(960, next, &mut out[1]);
        decoders[2].conceal(960, &mut out[2]);
        let error = |out: &[f32], expected: &[f32]| -> f32 {
            assert_eq!(out.len(), expected.len());
            out.iter().zip(expected).map(|(a, b)| (a - b).powi(2)).sum()
        };
        with_copies += error(&out[1], &out[0]);
        made_up += error(&out[2], &out[0]);
        power += out[0].iter().map(|s| s * s).sum::<f32>();
    }
    assert!(with_copies < 0.5 * made_up, "{with_copies} {made_up}");
    assert!(with_copies < 0.3 * power, "{with_copies} {power}");
}

/// What is made up goes on without a step, and gets quiet.
#[test]
fn lost_sound_fades_out() {
    for file in [
        &include_bytes!("data/celt.opus")[..],
        include_bytes!("data/stereo.opus"),
        include_bytes!("data/mono_fec.opus"),
    ] {
        let (_, packets, _) = open(file);
        for channels in [1, 2] {
            for end in [3, packets.len() / 2, packets.len() - 2] {
                let mut decoder = StreamDecoder::new(channels);
                let mut out = Vec::new();
                for packet in &packets[..end] {
                    decoder.decode(packet, &mut out).unwrap();
                }
                let start = out.len();
                decoder.conceal(96_000, &mut out);
                assert_eq!(out.len(), start + 96_000 * channels);
                let before = start.saturating_sub(1920).max(channels);
                let step = |from: usize, to: usize| {
                    let steps = (from..to).map(|n| (out[n] - out[n - channels]).abs());
                    steps.fold(0.0, f32::max)
                };
                let usual = step(before, start);
                let here = step(start, start + 20 * channels);
                assert!(here < 2.0 * usual + 0.002, "{here} {usual}");
                let loudest = |part: &[f32]| part.iter().fold(0f32, |a, b| a.max(b.abs()));
                let before = loudest(&out[before..start]);
                assert!(loudest(&out[start..]) < 1.5 * before + 0.002);
                assert!(loudest(&out[out.len() - 4800..]) < 0.01 * before + 1e-4);
                // And decoding goes on.
                decoder.decode(&packets[end], &mut out).unwrap();
            }
        }
    }
}
