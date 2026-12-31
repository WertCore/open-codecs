//! Decodes streams of random frames with and without vector instructions and
//! with several threads. What they give was also compared with the decoder
//! that did one sample at a time, from which the sum at the end is.

mod common;

use common::Random;
use oc_vp8::{DecoderState, Picture};

type Outcome = Vec<Result<(u32, u32, u64), String>>;

fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(0x100_0000_01b3)
}

fn summary(picture: Picture) -> (u32, u32, u64) {
    let mut hash = 1;
    for plane in 0..3 {
        let (width, height) = picture.plane_size(plane);
        for row in picture.samples(plane).chunks(picture.stride(plane)).take(height) {
            hash = row[..width].iter().fold(hash, |hash, &v| mix(hash, v.into()));
        }
    }
    (picture.width, picture.height, hash)
}

fn decode(packets: &[Vec<u8>], threads: usize, scalar: bool) -> Outcome {
    let mut state = DecoderState::with_threads(threads);
    if scalar {
        state.set_scalar();
    }
    let mut out = Vec::new();
    for packet in packets {
        out.extend(state.decode_packet(packet).transpose());
    }
    out.extend(state.flush());
    out.into_iter()
        .map(|result| result.map(summary).map_err(|error| error.to_string()))
        .collect()
}

#[test]
fn random_frames_decode_the_same_in_every_way() {
    let (mut pictures, mut sum) = (0, 1);
    for seed in 1..=300 {
        let packets = common::stream(&mut Random(seed), seed % 8 == 0);
        let one = decode(&packets, 1, false);
        for (threads, scalar) in [(1, true), (2, false), (5, true), (8, false)] {
            let other = decode(&packets, threads, scalar);
            assert_eq!(other, one, "seed {seed}, {threads} threads, scalar: {scalar}");
        }
        for (_, _, hash) in one.iter().flatten() {
            pictures += 1;
            sum = mix(sum, *hash);
        }
        assert!(one.iter().all(Result::is_ok), "seed {seed}: {one:?}");
    }
    assert_eq!((pictures, sum), (924, 1_275_809_847_069_352_876));
}

#[test]
fn damaged_packets_cost_the_same_frames_in_every_way() {
    let mut errors = 0;
    for seed in 1..=300 {
        let random = &mut Random(seed);
        let mut packets = common::stream(random, false);
        for _ in 0..3 {
            let at = random.below(packets.len() as u32) as usize;
            let packet = &mut packets[at];
            // The size of a key frame is left alone, as a large one takes long.
            let place = random.below(packet.len() as u32) as usize;
            match random.below(3) {
                0 => packet.truncate(place),
                _ if (6..10).contains(&place) => {}
                _ => packet[place] = random.below(256) as u8,
            }
            if packet.is_empty() {
                packets.remove(at);
            }
            if packets.is_empty() {
                break;
            }
        }
        let one = decode(&packets, 1, false);
        errors += one.iter().filter(|result| result.is_err()).count();
        for (threads, scalar) in [(1, true), (3, false)] {
            let other = decode(&packets, threads, scalar);
            assert_eq!(other, one, "seed {seed}, {threads} threads, scalar: {scalar}");
        }
    }
    assert!(errors > 50, "{errors}");
}
