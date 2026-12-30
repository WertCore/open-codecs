//! Damages AV1 streams and decodes them; see `oc-fuzz` for the options.

use oc_av1::obu::parse_obus;
use oc_av1::{Decoder, Output, Result};
use oc_fuzz::{hash, Outcome, Random};

/// A third of the streams are hit near their start, where the sequence header
/// and the first frame header are.
fn damage(stream: &[u8], random: &mut Random) -> Vec<u8> {
    let mut stream = stream.to_vec();
    let within = random.pick(&[60, usize::MAX, usize::MAX]);
    for _ in 0..1 + random.below(6) {
        random.hit(&mut stream, within);
    }
    stream
}

fn decode(stream: &[u8], threads: usize) -> Outcome {
    let mut outcome = Outcome::default();
    let obus = match parse_obus(stream) {
        Ok(obus) => obus,
        Err(error) => {
            outcome.errors.push(error.to_string());
            return outcome;
        }
    };
    let mut take = |result: Result<Output>| match result {
        Ok(output) => {
            let picture = output.to_shown().picture;
            let size = (picture.width << 32 | picture.height) as u64;
            let samples = picture.planes.iter().flatten().copied();
            outcome.pictures.push(hash(size, samples));
        }
        // Which pictures came before the error matters as well.
        Err(error) => {
            let at = outcome.pictures.len();
            outcome.errors.push(format!("{at}: {error}"));
        }
    };
    let mut decoder = Decoder::with_threads(threads);
    for obu in &obus {
        if let Some(result) = decoder.decode_output(obu).transpose() {
            take(result);
        }
    }
    while let Some(result) = decoder.finish().transpose() {
        take(result);
    }
    outcome
}

fn main() {
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "obu", damage, decode);
}
