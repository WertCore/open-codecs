//! Damages HEVC streams and decodes them; see `oc-fuzz` for the options.

use oc_fuzz::nal::{damage, Kind};
use oc_fuzz::{hash, Outcome};
use oc_hevc::nal::split_annex_b;
use oc_hevc::{DecodedFrame, Decoder, Stored};

fn kind(unit: &[u8]) -> Kind {
    match unit[0] >> 1 & 63 {
        0..=9 | 16..=21 => Kind::Slice,
        32..=34 => Kind::ParameterSet,
        _ => Kind::Other,
    }
}

fn decode(stream: &[u8], threads: usize) -> Outcome {
    let mut decoder = Decoder::with_threads(threads);
    let mut outcome = Outcome::default();
    let mut take = |result: oc_hevc::Result<DecodedFrame>| match result {
        Ok(frame) => {
            let start = frame.poc() as u64;
            let picture = (0..3).fold(start, |so_far, c| match frame.samples(c) {
                Stored::Bytes(samples) => hash(so_far, samples.iter().map(|&v| v as u16)),
                Stored::Words(samples) => hash(so_far, samples.iter().copied()),
            });
            outcome.pictures.push(picture);
        }
        // One thread reports every slice, and several the first error of a
        // picture, so only whether there was any can be compared.
        Err(_) => outcome.errors = vec!["damaged".to_string()],
    };
    for unit in split_annex_b(stream) {
        if let Some(result) = decoder.decode_frame(unit).transpose() {
            take(result);
        }
    }
    let mut rest = decoder.flush();
    while let Some(result) = rest.next_frame() {
        take(result);
    }
    outcome
}

fn main() {
    let damage = |stream: &[u8], random: &mut _| damage(stream, 2, kind, random);
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "265", damage, decode);
}
