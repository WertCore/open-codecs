//! Whole files against what other decoders make of them, as floats.

fn compare(file: &[u8], reference: &[u8], channels: usize) {
    let pcm = oc_vorbis::decode_ogg(file).unwrap();
    let reference = reference.chunks_exact(4);
    let reference = reference.map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()));
    let reference: Vec<f32> = reference.collect();
    assert_eq!(
        (pcm.channels, pcm.samples.len()),
        (channels, reference.len())
    );
    let loudest = reference.iter().fold(0.0, |most: f32, s| most.max(s.abs()));
    assert!(loudest > 0.1);
    for (at, (ours, theirs)) in pcm.samples.iter().zip(&reference).enumerate() {
        assert!((ours - theirs).abs() < 1e-6, "{at}: {ours} and {theirs}");
    }
}

/// By FFmpeg's encoder, which writes magnitudes of zero with an angle.
#[test]
fn a_magnitude_of_zero() {
    compare(
        include_bytes!("data/zero_magnitude.ogg"),
        include_bytes!("data/zero_magnitude.f32"),
        2,
    );
}

/// By a writer of our own: floor 0, residue 2 and codebooks with lookup type 2, which no
/// encoder of today writes. The bits of the packets are random.
#[test]
fn floor_0_and_explicit_vectors() {
    compare(
        include_bytes!("data/floor0.ogg"),
        include_bytes!("data/floor0.f32"),
        1,
    );
}
