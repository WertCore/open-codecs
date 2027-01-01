//! Damages CAF files of Apple Lossless and decodes them; see `oc-fuzz` for the
//! options. In place of more threads, the second decoder uses no vector code.

use oc_alac::{Config, Decoder};
use oc_fuzz::{hash, Outcome, Random};

fn damage(file: &[u8], random: &mut Random) -> Vec<u8> {
    let mut file = file.to_vec();
    if random.below(4) == 0 {
        // The description, the cookie and the packet table.
        random.hit(&mut file, 250);
    }
    for _ in 0..random.below(6) {
        let whole = file.len();
        random.hit(&mut file, whole);
    }
    // Packets start after the header of the last chunk; aim at their headers.
    if let Some(data) = file.windows(4).position(|name| name == b"data") {
        for _ in 0..random.below(4) {
            random.hit(&mut file[data..], 80);
        }
    }
    if random.below(8) == 0 {
        file.truncate(random.below(file.len()));
    }
    file
}

fn decode(file: &[u8], threads: usize) -> Outcome {
    let mut outcome = Outcome::default();
    let file = match oc_caf::File::parse(file) {
        Ok(file) => file,
        Err(error) => {
            outcome.errors.push(error.to_string());
            return outcome;
        }
    };
    let config = match Config::parse(&file.cookie) {
        Ok(config) => config,
        Err(error) => {
            outcome.errors.push(error.to_string());
            return outcome;
        }
    };
    let mut decoder = if threads == 1 {
        Decoder::new(config)
    } else {
        Decoder::scalar(config)
    };
    let mut samples = Vec::new();
    for packet in &file.packets {
        samples.clear();
        match decoder.decode_packet(packet.data, &mut samples) {
            Ok(count) => {
                let halves = samples.iter().flat_map(|&s| [s as u16, (s >> 16) as u16]);
                outcome.pictures.push(hash(count as u64, halves));
            }
            Err(error) => outcome.errors.push(error.to_string()),
        }
    }
    outcome
}

fn main() {
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "caf", damage, decode);
}
