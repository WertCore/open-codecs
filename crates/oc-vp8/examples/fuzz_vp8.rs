//! Damages VP8 packets and decodes them; see `oc-fuzz` for the options. The
//! streams are IVF files, or single packets like the one in `tests/data`.

use oc_fuzz::{hash, Outcome, Random};
use oc_vp8::{DecoderState, Picture};

/// Bytes before a packet in an IVF file, of which the first four are its size.
const HEADER: usize = 12;

/// Where the packets of a stream are.
fn packets(stream: &[u8]) -> Vec<std::ops::Range<usize>> {
    if !stream.starts_with(b"DKIF") {
        return std::iter::once(0..stream.len()).collect();
    }
    let mut out = Vec::new();
    let mut at = 32;
    while at + HEADER <= stream.len() {
        let size = u32::from_le_bytes(stream[at..at + 4].try_into().unwrap()) as usize;
        let start = at + HEADER;
        at = start.saturating_add(size).min(stream.len());
        out.push(start..at);
    }
    out
}

fn damage(stream: &[u8], random: &mut Random) -> Vec<u8> {
    let mut out = stream.to_vec();
    let packets = packets(stream);
    // Seldom a frame size, as a large one takes long.
    let sizes = random.below(50) == 0;
    for _ in 0..1 + random.below(6) {
        let packet = packets[random.below(packets.len())].clone();
        let old = out[packet.clone()].to_vec();
        // Most of what can go wrong is in the headers.
        let within = random.pick(&[3, 30, 200, usize::MAX]);
        random.hit(&mut out[packet.clone()], within);
        if !sizes && old.len() >= 10 {
            out[packet.start + 6..packet.start + 10].copy_from_slice(&old[6..10]);
        }
    }
    if random.below(10) == 0 {
        out.truncate(random.below(out.len() + 1));
    }
    out
}

fn decode(stream: &[u8], threads: usize) -> Outcome {
    let mut decoder = DecoderState::with_threads(threads);
    // The outcomes with several threads are without vectors at times.
    if threads == 3 {
        decoder.set_scalar();
    }
    let mut outcome = Outcome::default();
    let mut take = |result: oc_vp8::Result<Picture>| match result {
        Ok(picture) => {
            let samples = (0..3).flat_map(|plane| picture.samples(plane));
            let size = (picture.width as u64) << 32 | picture.height as u64;
            outcome.pictures.push(hash(size, samples.map(|&v| v as u16)));
        }
        Err(error) => outcome.errors.push(error.to_string()),
    };
    for packet in packets(stream) {
        if let Some(result) = decoder.decode_packet(&stream[packet]).transpose() {
            take(result);
        }
    }
    decoder.flush().into_iter().for_each(&mut take);
    outcome
}

fn main() {
    oc_fuzz::run(env!("CARGO_MANIFEST_DIR"), "ivf", damage, decode);
}
