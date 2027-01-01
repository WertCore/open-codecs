//! Decodes streams of random frames with and without vector instructions and
//! with several threads.

mod common;

use common::{decode, mix, stream, Random};

/// The sum is that of the pictures that libvpx gives. Its seeds are free of two
/// things that it does differently; see `docs/details.md`.
#[test]
fn complete_streams_give_the_pictures_of_libvpx() {
    let (mut pictures, mut sum) = (0, 1);
    for seed in 200..480 {
        let packets = stream(&mut Random(seed), true);
        for (_, _, hash) in decode(&packets, 1, false).into_iter().map(Result::unwrap) {
            pictures += 1;
            sum = mix(sum, hash);
        }
    }
    assert_eq!((pictures, sum), (860, 0x7691_c4ef_e1dd_522c));
}

#[test]
fn random_frames_decode_the_same_in_every_way() {
    for seed in 1..=300 {
        let packets = stream(&mut Random(seed), seed % 8 == 0);
        let one = decode(&packets, 1, false);
        assert!(one.iter().all(Result::is_ok), "seed {seed}: {one:?}");
        for (threads, scalar) in [(1, true), (2, false), (5, true), (8, false)] {
            let other = decode(&packets, threads, scalar);
            assert_eq!(other, one, "seed {seed}, {threads} threads, scalar: {scalar}");
        }
    }
}

#[test]
fn damaged_packets_cost_the_same_frames_in_every_way() {
    let mut errors = 0;
    for seed in 1..=300 {
        let random = &mut Random(seed);
        let mut packets = stream(random, false);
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
