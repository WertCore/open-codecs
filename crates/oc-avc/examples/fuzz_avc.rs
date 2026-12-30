//! Damages H.264 streams and decodes them; see `oc-fuzz` for the options.

use oc_avc::nal::split_annex_b;
use oc_avc::{Decoder, Picture};
use oc_fuzz::nal::{damage, Kind};
use oc_fuzz::{hash, Outcome};

fn kind(unit: &[u8]) -> Kind {
    match unit[0] & 31 {
        1 | 5 => Kind::Slice,
        7 | 8 => Kind::ParameterSet,
        _ => Kind::Other,
    }
}

fn decode(stream: &[u8], threads: usize) -> Outcome {
    let mut decoder = Decoder::with_threads(threads);
    let mut outcome = Outcome::default();
    let mut take = |result: oc_avc::Result<Picture>| match result {
        Ok(picture) => {
            let planes = [&picture.y, &picture.u, &picture.v];
            let samples = planes.into_iter().flat_map(|plane| plane.data.iter().map(|&v| v as u16));
            outcome.pictures.push(hash(picture.poc as u64, samples));
        }
        Err(error) => outcome.errors.push(error.to_string()),
    };
    for unit in split_annex_b(stream) {
        if let Some(result) = decoder.decode_nal(unit).transpose() {
            take(result);
        }
    }
    decoder.flush().into_iter().for_each(&mut take);
    // Those of headers come at once and those of pictures with their picture.
    outcome.errors.sort();
    outcome
}

fn main() {
    let damage = |stream: &[u8], random: &mut _| damage(stream, 1, kind, random);
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "264", damage, decode);
}
