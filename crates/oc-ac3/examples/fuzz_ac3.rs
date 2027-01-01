//! Decodes damaged streams, see `oc_fuzz`. Check sums are ignored for half of them,
//! because nearly all damage ends there.

use oc_ac3::stream::{find_unit, Found};
use oc_ac3::{Compression, Decoder, Description, Downmix, Options};
use oc_fuzz::{Outcome, Random};

fn damage(stream: &[u8], random: &mut Random) -> Vec<u8> {
    let mut data = stream.to_vec();
    // Most of what decides about the rest is at the start of a frame.
    let within = random.pick(&[16, 64, 300, usize::MAX]);
    let start = random.below(data.len());
    for _ in 0..=random.below(8) {
        random.hit(&mut data[start..], within);
    }
    if random.below(4) == 0 {
        let at = random.below(data.len());
        let end = (at + random.below(64)).min(data.len());
        data.drain(at..end);
    }
    // The first byte says how to decode it.
    data.insert(0, random.below(256) as u8);
    data
}

fn decode(data: &[u8], _threads: usize) -> Outcome {
    let (how, mut data) = (usize::from(data[0]), &data[1..]);
    let mut decoder = Decoder::new(Options {
        verify: how & 1 != 0,
        dither: how & 2 != 0,
        programme: 0,
        associated: (how & 16 != 0).then_some(1),
        normalize_dialogue: how & 4 != 0,
        compression: [Compression::Off, Compression::Line, Compression::Heavy][how / 8 % 3],
        downmix: [
            Downmix::Off,
            Downmix::Auto,
            Downmix::Stereo,
            Downmix::Matrix,
        ][how / 32 % 4],
    });
    let mut outcome = Outcome::default();
    let mut samples = Vec::new();
    while let Found::Unit(unit) = find_unit(data, true) {
        assert!(!unit.is_empty());
        let packet = &data[unit.start..unit.end.min(data.len())];
        let description = Description::of(packet);
        samples.clear();
        match decoder.decode(packet, &mut samples) {
            Ok(sound) => {
                assert_eq!(samples.len(), sound.samples * sound.speakers.len());
                assert!(samples.iter().all(|sample| sample.is_finite()));
                // A mix leaves out the frames with more channels, whatever they are.
                if let Ok(description) = description {
                    assert_eq!(description.samples, sound.samples);
                }
                let halves = samples.iter().map(|sample| sample.to_bits());
                let halves = halves.flat_map(|bits| [bits as u16, (bits >> 16) as u16]);
                outcome.pictures.push(oc_fuzz::hash(0, halves));
            }
            Err(error) => {
                assert!(samples.is_empty());
                outcome.errors.push(error.to_string());
            }
        }
        data = &data[unit.end.min(data.len())..];
    }
    outcome
}

fn main() {
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "ac3", damage, decode);
}
