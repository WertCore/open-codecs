//! Header/slice-table parsing tests over synthetic frames laid out
//! exactly like the oracle (`prores_ks`) frames they mirror.

use oc_prores::{decode_frame, parse_frame, Chroma, Error};

/// Build one frame: `header_size` 148 (matrices) or 20 (none),
/// `slices` slice sizes (each slice headed by `slice_header_byte`
/// then filled with `0xA5`). Bytes 23/24 (transfer/matrix) are
/// written as 2 (unspecified), like `prores_ks` does.
fn frame(
    width: u16,
    height: u16,
    chroma_byte: u8,
    colour_primaries: u8,
    alpha_type: u8,
    header_size: usize,
    slices: &[usize],
    slice_header_byte: u8,
) -> Vec<u8> {
    let table = 8 + header_size;
    let total = 8 + 2 * slices.len() + slices.iter().sum::<usize>();
    let frame_size = table + total;
    let mut f = vec![0u8; frame_size];
    f[0..4].copy_from_slice(&(frame_size as u32).to_be_bytes());
    f[4..8].copy_from_slice(b"icpf");
    f[8..10].copy_from_slice(&(header_size as u16).to_be_bytes());
    f[12..16].copy_from_slice(b"Lavc");
    f[16..18].copy_from_slice(&width.to_be_bytes());
    f[18..20].copy_from_slice(&height.to_be_bytes());
    f[20] = chroma_byte;
    f[22] = colour_primaries;
    f[23] = 2;
    f[24] = 2;
    f[25] = alpha_type;
    if header_size >= 148 {
        for (i, v) in f[28..156].iter_mut().enumerate() {
            *v = (i % 251) as u8;
        }
    }
    f[table] = 0x40;
    f[table + 1..table + 5].copy_from_slice(&(total as u32).to_be_bytes());
    f[table + 5..table + 7].copy_from_slice(&(slices.len() as u16).to_be_bytes());
    let mut off = table + 8 + 2 * slices.len();
    for (i, &size) in slices.iter().enumerate() {
        f[table + 8 + 2 * i..table + 10 + 2 * i].copy_from_slice(&(size as u16).to_be_bytes());
        f[off] = slice_header_byte;
        for b in &mut f[off + 1..off + size] {
            *b = 0xA5;
        }
        off += size;
    }
    f
}

#[test]
fn parses_422_header_with_matrices_and_slices() {
    let data = frame(64, 48, 0x80, 2, 0, 148, &[15, 15, 15], 0x30);
    let h = parse_frame(&data).unwrap();
    assert_eq!(h.frame_size, data.len());
    assert_eq!(h.header_size, 148);
    assert_eq!(&h.vendor, b"Lavc");
    assert_eq!((h.width, h.height), (64, 48));
    assert_eq!(h.chroma, Chroma::Yuv422);
    assert_eq!(h.bit_depth, 10);
    assert!(!h.interlaced);
    assert_eq!(h.aspect_ratio, 0);
    assert_eq!(h.colour_primaries, 2);
    assert_eq!(h.transfer_characteristics, 2);
    assert_eq!(h.matrix_coefficients, 2);
    assert_eq!(h.header_word_at_10, 0);
    assert_eq!(h.byte_27, 0);
    assert!(!h.has_alpha());
    assert!(h.has_matrices());
    assert_eq!(h.luma_matrix.unwrap()[0], 0);
    assert_eq!(h.luma_matrix.unwrap()[1], 1);
    assert_eq!(h.chroma_matrix.unwrap()[0], 64);
    assert_eq!(h.slices.len(), 3);
    assert_eq!(h.slices[0].size, 15);
    assert_eq!(h.slices[0].offset, 156 + 8 + 6);
    assert_eq!(h.slices[0].header_byte, 0x30);
    assert_eq!(h.slices[2].offset + h.slices[2].size, h.frame_size);
}

#[test]
fn parses_444_alpha_header() {
    let data = frame(32, 16, 0xc0, 2, 2, 148, &[20], 0x40);
    let h = parse_frame(&data).unwrap();
    assert_eq!(h.chroma, Chroma::Yuv444);
    assert!(h.has_alpha());
    assert_eq!(h.alpha_channel_type, 2);
    assert_eq!(h.slices.len(), 1);
    // Alpha slices carry header byte 0x40 in oracle streams
    // (0x30 for non-alpha); the parser records it without assuming.
    assert_eq!(h.slices[0].header_byte, 0x40);
}

#[test]
fn parses_header_without_matrices() {
    let data = frame(16, 16, 0x80, 2, 0, 20, &[12], 0x30);
    let h = parse_frame(&data).unwrap();
    assert!(!h.has_matrices());
    assert_eq!(h.slices.len(), 1);
    assert_eq!(h.slices[0].offset, 28 + 8 + 2);
}

#[test]
fn decode_rejects_missing_matrices_by_name() {
    let data = frame(16, 16, 0x80, 2, 0, 20, &[12], 0x30);
    match decode_frame(&data) {
        Err(Error::Unsupported(m)) => {
            assert!(m.contains("quantization matrices are not embedded"), "{m}")
        }
        other => panic!("expected named matrices rejection, got {other:?}"),
    }
}

#[test]
fn decode_rejects_coefficients_by_name() {
    let data = frame(64, 48, 0x80, 2, 0, 148, &[15, 15, 15], 0x30);
    match decode_frame(&data) {
        Err(Error::Unsupported(m)) => {
            assert!(m.contains("coefficient decoding is not yet implemented"), "{m}")
        }
        other => panic!("expected named coefficient rejection, got {other:?}"),
    }
}

#[test]
fn rejects_unknown_chroma_by_name() {
    // Chroma code 1 (0x40) covers layouts outside 4:2:2/4:4:4, RAW included.
    let data = frame(16, 16, 0x40, 2, 0, 148, &[12], 0x30);
    match parse_frame(&data) {
        Err(Error::Unsupported(m)) => assert!(m.contains("chroma format code 1"), "{m}"),
        other => panic!("expected named chroma rejection, got {other:?}"),
    }
}

#[test]
fn colour_description_bytes_are_stored_not_rejected() {
    // Bytes 22/23/24 are colourPrimaries/transfer/matrix (2,2,2 =
    // unspecified in `prores_ks` streams). Valid enum values such
    // as 1 (BT.709), 4, 5, 6, 8 (film) and 9 (BT.2020) must parse;
    // rejection happens later, at the coefficient stage.
    for primaries in [1u8, 4, 5, 6, 8, 9] {
        let data = frame(16, 16, 0x80, primaries, 0, 148, &[12], 0x30);
        let h = parse_frame(&data).unwrap();
        assert_eq!(h.colour_primaries, primaries);
        assert_eq!(h.transfer_characteristics, 2);
        assert_eq!(h.matrix_coefficients, 2);
        assert_eq!(h.bit_depth, 10);
        match decode_frame(&data) {
            Err(Error::Unsupported(m)) => {
                assert!(m.contains("coefficient decoding is not yet implemented"), "{m}")
            }
            other => panic!("expected named coefficient rejection, got {other:?}"),
        }
    }
    // Transfer/matrix variants parse and store as well.
    let mut data = frame(16, 16, 0x80, 1, 0, 148, &[12], 0x30);
    data[23] = 8;
    data[24] = 9;
    let h = parse_frame(&data).unwrap();
    assert_eq!(
        (h.colour_primaries, h.transfer_characteristics, h.matrix_coefficients),
        (1, 8, 9)
    );
}

#[test]
fn unresolved_header_fields_are_stored_not_rejected() {
    // Bytes 10-11 (u16) and byte 27 affect oracle decoding under
    // mutation; their semantics are for the coefficient stage.
    // Any value parses and is stored.
    let mut data = frame(16, 16, 0x80, 2, 0, 148, &[12], 0x30);
    data[10] = 0;
    data[11] = 1;
    data[21] = 3;
    data[27] = 3;
    let h = parse_frame(&data).unwrap();
    assert_eq!(h.header_word_at_10, 1);
    assert_eq!(h.aspect_ratio, 3);
    assert_eq!(h.byte_27, 3);
}

#[test]
fn rejects_interlaced_by_name() {
    // Byte 20 bit 2 (0x84 = interlaced 4:2:2 in oracle probes).
    let data = frame(16, 16, 0x84, 2, 0, 148, &[12], 0x30);
    match parse_frame(&data) {
        Err(Error::Unsupported(m)) => assert!(m.contains("interlaced"), "{m}"),
        other => panic!("expected named interlace rejection, got {other:?}"),
    }
}

#[test]
fn rejects_midrange_header_size_by_name() {
    // Only 20 (no matrices) or >= 148 (matrices) are valid.
    let data = frame(16, 16, 0x80, 2, 0, 100, &[12], 0x30);
    match parse_frame(&data) {
        Err(Error::Unsupported(m)) => assert!(m.contains("frame header size 100"), "{m}"),
        other => panic!("expected named header-size rejection, got {other:?}"),
    }
}

#[test]
fn rejects_bad_tag_truncation_and_table_mismatch() {
    let mut data = frame(16, 16, 0x80, 2, 0, 148, &[12], 0x30);
    data[4] = b'x';
    assert!(matches!(
        parse_frame(&data),
        Err(Error::Invalid("missing 'icpf' frame identifier"))
    ));

    let data = frame(16, 16, 0x80, 2, 0, 148, &[12], 0x30);
    assert_eq!(parse_frame(&data[..40]), Err(Error::UnexpectedEof));

    let mut data = frame(16, 16, 0x80, 2, 0, 148, &[12, 12], 0x30);
    // Corrupt the first slice size so the table no longer sums up.
    data[164] = 0xFF;
    match parse_frame(&data) {
        Err(Error::Decode(m)) => assert!(m.contains("slice"), "{m}"),
        other => panic!("expected slice table rejection, got {other:?}"),
    }
}
