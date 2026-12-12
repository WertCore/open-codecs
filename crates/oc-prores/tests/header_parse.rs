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
    // Synthetic frames have byte 27 = 0, selecting profile-default
    // matrices; decoding rejects by name (the embedded matrices
    // in the synthetic frame are not selected).
    let data = frame(64, 48, 0x80, 2, 0, 148, &[15, 15, 15], 0x30);
    match decode_frame(&data) {
        Err(Error::Unsupported(m)) => {
            assert!(m.contains("quantization matrices are not embedded"), "{m}")
        }
        other => panic!("expected named coefficient rejection, got {other:?}"),
    }
}

/// Build a minimal valid 16x16 4:2:2 frame carrying one solid
/// (DC-only) slice: all-zero DC coefficients, matrices of 4s,
/// byte 27 = 3 (embedded matrices selected).
fn solid_frame() -> Vec<u8> {
    let yseg = [0x82u8, 0x30]; // DCabs ue5(0), diff ue3(0), diffs ue0(0) x2
    let cseg = [0x82u8, 0x00]; // DCabs ue5(0), diff ue3(0)
    let mut slice = vec![0x30u8, 4];
    slice.extend_from_slice(&(yseg.len() as u16).to_be_bytes());
    slice.extend_from_slice(&(cseg.len() as u16).to_be_bytes());
    slice.extend_from_slice(&yseg);
    slice.extend_from_slice(&cseg);
    slice.extend_from_slice(&cseg);
    let total = 8 + 2 + slice.len();
    let frame_size = 156 + total;
    let mut f = vec![0u8; frame_size];
    f[0..4].copy_from_slice(&(frame_size as u32).to_be_bytes());
    f[4..8].copy_from_slice(b"icpf");
    f[8..10].copy_from_slice(&148u16.to_be_bytes());
    f[12..16].copy_from_slice(b"Lavc");
    f[16..18].copy_from_slice(&16u16.to_be_bytes());
    f[18..20].copy_from_slice(&16u16.to_be_bytes());
    f[20] = 0x80;
    f[22] = 2;
    f[23] = 2;
    f[24] = 2;
    f[27] = 3;
    for b in &mut f[28..156] {
        *b = 4;
    }
    let table = 156;
    f[table] = 0x40;
    f[table + 1..table + 5].copy_from_slice(&(total as u32).to_be_bytes());
    f[table + 5..table + 7].copy_from_slice(&1u16.to_be_bytes());
    f[table + 7] = 0x30;
    f[table + 8..table + 10].copy_from_slice(&(slice.len() as u16).to_be_bytes());
    f[table + 10..].copy_from_slice(&slice);
    f
}

#[test]
fn decodes_solid_frame_to_midgrey_planes() {
    let data = solid_frame();
    let decoded = decode_frame(&data).unwrap();
    assert_eq!(decoded.planes.len(), 3);
    assert_eq!(decoded.planes[0].len(), 256);
    assert!(decoded.planes[0].iter().all(|&v| v == 512));
    assert_eq!(decoded.planes[1].len(), 128);
    assert!(decoded.planes[1].iter().all(|&v| v == 512));
    assert!(decoded.planes[2].iter().all(|&v| v == 512));
}

#[test]
fn decode_rejects_version_two_by_name() {
    let mut data = solid_frame();
    data[10..12].copy_from_slice(&2u16.to_be_bytes());
    match decode_frame(&data) {
        Err(Error::Unsupported(m)) => assert!(m.contains("version 2"), "{m}"),
        other => panic!("expected named version rejection, got {other:?}"),
    }
}

#[test]
fn decode_truncated_segment_errors_not_panics() {
    // Cutting the slice data short must be a named error, never a
    // panic or silently zero-filled success.
    let mut data = solid_frame();
    data.truncate(data.len() - 4);
    assert!(decode_frame(&data).is_err());
    // Truncating inside the Y segment bits.
    let mut data = solid_frame();
    data[166] = 0xFF;
    data.truncate(170);
    assert!(decode_frame(&data).is_err());
}

/// Insert one byte into a solid frame's slice (at `at` offset
/// within the frame), adjusting frame size, slice-table total,
/// slice size, and (for inserts at/before the Y segment end)
/// lenY consistently. Returns the mutated frame.
fn mutate_insert(frame: &[u8], at: usize, byte: u8) -> Vec<u8> {
    let mut data = frame.to_vec();
    data.insert(at, byte);
    let frame_size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) + 1;
    data[0..4].copy_from_slice(&frame_size.to_be_bytes());
    let table = 156usize;
    let total = u32::from_be_bytes([data[table + 1], data[table + 2], data[table + 3], data[table + 4]]) + 1;
    data[table + 1..table + 5].copy_from_slice(&total.to_be_bytes());
    let slice_size = u16::from_be_bytes([data[table + 8], data[table + 9]]) + 1;
    data[table + 8..table + 10].copy_from_slice(&slice_size.to_be_bytes());
    data
}

#[test]
fn appended_zero_byte_at_slice_end_accepted() {
    // Oracle-decoder behaviour (probed): extra zero bytes at the
    // end of a segment are accepted with identical pixels.
    let base = solid_frame();
    let mut data = mutate_insert(&base, base.len(), 0x00);
    let decoded = decode_frame(&data).unwrap();
    assert!(decoded.planes[0].iter().all(|&v| v == 512));
    // Inserted zero byte at the end of the Y segment (lenY + 1).
    let y_end = 166 + 6 + 2;
    data = mutate_insert(&base, y_end, 0x00);
    let len_y = u16::from_be_bytes([data[168], data[169]]) + 1;
    data[168..170].copy_from_slice(&len_y.to_be_bytes());
    let decoded = decode_frame(&data).unwrap();
    assert!(decoded.planes[0].iter().all(|&v| v == 512));
}

#[test]
fn appended_ff_byte_at_slice_end_rejected() {
    // Oracle-decoder behaviour (probed): a nonzero extra byte at
    // the end of the Cr segment is rejected by the oracle; our
    // decoder must reject it too (excess after terminating run /
    // non-padding tail), never exit 0 with pixels.
    let base = solid_frame();
    let data = mutate_insert(&base, base.len(), 0xFF);
    match decode_frame(&data) {
        Err(Error::Decode(m)) => {
            assert!(m.contains("excess") || m.contains("truncated"), "{m}")
        }
        other => panic!("expected excess/truncated rejection, got {other:?}"),
    }
}

#[test]
fn decode_mutation_sweep_no_panics() {
    // Single-byte mutations of a valid solid frame must never panic;
    // each either decodes or returns a named error.
    let base = solid_frame();
    for off in (0..base.len()).step_by(7) {
        for xor in [0xFFu8, 0x55, 0x01] {
            let mut data = base.clone();
            data[off] ^= xor;
            let _ = decode_frame(&data);
        }
    }
}

/// Minimal bit writer for crafted segment bits in tests.
struct BitWriter {
    bytes: Vec<u8>,
    nbits: usize,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter { bytes: Vec::new(), nbits: 0 }
    }
    fn bit(&mut self, b: u32) {
        if self.nbits % 8 == 0 {
            self.bytes.push(0);
        }
        if b == 1 {
            let i = self.bytes.len() - 1;
            self.bytes[i] |= 1 << (7 - (self.nbits % 8));
        }
        self.nbits += 1;
    }
    fn bits(&mut self, v: u32, n: usize) {
        for i in (0..n).rev() {
            self.bit((v >> i) & 1);
        }
    }
    /// Exp-Golomb order-k code for `code_num`.
    fn ue(&mut self, k: usize, code_num: u32) {
        if code_num == 0 {
            self.bit(1);
            self.bits(0, k);
            return;
        }
        let mut z = 0usize;
        while (1u32 << (z + 1 + k)) - (1u32 << k) <= code_num {
            z += 1;
        }
        for _ in 0..z {
            self.bit(0);
        }
        self.bit(1);
        self.bits(code_num - ((1u32 << (z + k)) - (1u32 << k)), z + k);
    }
    /// Exp-Golomb order -1 code (level D magnitude-1 part).
    fn ue_neg1(&mut self, n: u32) {
        if n == 0 {
            self.bit(1);
            return;
        }
        let z = 32 - n.leading_zeros() as usize;
        for _ in 0..z {
            self.bit(0);
        }
        self.bit(1);
        if z > 1 {
            self.bits(n - (1u32 << (z - 1)), z - 1);
        }
    }
    fn se(&mut self, k: usize, v: i32) {
        let cn = if v >= 0 { 2 * v as u32 } else { (-2 * v - 1) as u32 };
        self.ue(k, cn);
    }
    fn finish(mut self) -> Vec<u8> {
        // Pad final byte with zeros and append one zero byte
        // (segment length accounting in tests uses len as-is).
        if self.nbits % 8 != 0 {
            self.bytes.push(0);
        }
        self.bytes.push(0);
        self.bytes
    }
}

/// Build a 16x16 one-slice frame with custom Y segment bits,
/// byte1 quantiser, chroma byte (0x80 = 422, 0xC0 = 444), and
/// zero DC Cb/Cr segments of the matching block count.
fn frame_with_ybits(ybits: Vec<u8>, byte1: u8, chroma_byte: u8) -> Vec<u8> {
    let mut cbits = BitWriter::new();
    cbits.se(5, 0);
    cbits.se(3, 0);
    if chroma_byte == 0xC0 {
        cbits.se(0, 0);
        cbits.se(0, 0);
    }
    let cseg = cbits.finish();
    let mut slice = vec![0x30u8, byte1];
    slice.extend_from_slice(&(ybits.len() as u16).to_be_bytes());
    slice.extend_from_slice(&(cseg.len() as u16).to_be_bytes());
    slice.extend_from_slice(&ybits);
    slice.extend_from_slice(&cseg);
    slice.extend_from_slice(&cseg);
    let total = 8 + 2 + slice.len();
    let frame_size = 156 + total;
    let mut f = vec![0u8; frame_size];
    f[0..4].copy_from_slice(&(frame_size as u32).to_be_bytes());
    f[4..8].copy_from_slice(b"icpf");
    f[8..10].copy_from_slice(&148u16.to_be_bytes());
    f[12..16].copy_from_slice(b"Lavc");
    f[16..18].copy_from_slice(&16u16.to_be_bytes());
    f[18..20].copy_from_slice(&16u16.to_be_bytes());
    f[20] = chroma_byte;
    f[22] = 2;
    f[23] = 2;
    f[24] = 2;
    f[27] = 3;
    for b in &mut f[28..156] {
        *b = 4;
    }
    let table = 156;
    f[table] = 0x40;
    f[table + 1..table + 5].copy_from_slice(&(total as u32).to_be_bytes());
    f[table + 5..table + 7].copy_from_slice(&1u16.to_be_bytes());
    f[table + 7] = 0x30;
    f[table + 8..table + 10].copy_from_slice(&(slice.len() as u16).to_be_bytes());
    f[table + 10..].copy_from_slice(&slice);
    f
}

fn dc4_zero_bits() -> BitWriter {
    let mut w = BitWriter::new();
    w.se(5, 0);
    w.se(3, 0);
    w.se(0, 0);
    w.se(0, 0);
    w
}

#[test]
fn dequant_wraps_signed16_fused() {
    // Fused dequant input x = coeff*matrix*byte1 wraps to
    // signed 16-bit (oracle probes: coeff 8193 at matrix 4,
    // x=32772, decodes identically to coeff -8191, x=-32764;
    // coeff 16384, x=65536, decodes as 0).
    let frame_with_coeff = |c: i32| {
        let mut w = dc4_zero_bits();
        if c != 0 {
            w.ue(0, 0); // run 0: first AC code at scan 1, block 0
            w.ue_neg1(c.unsigned_abs() - 1);
            w.bit(if c < 0 { 1 } else { 0 });
        }
        frame_with_ybits(w.finish(), 1, 0x80)
    };
    let a = decode_frame(&frame_with_coeff(8193)).unwrap();
    let b = decode_frame(&frame_with_coeff(-8191)).unwrap();
    assert_eq!(a.planes, b.planes);
    let z = decode_frame(&frame_with_coeff(16384)).unwrap();
    let solid = decode_frame(&frame_with_coeff(0)).unwrap();
    assert_eq!(z.planes, solid.planes);
}

#[test]
fn dither_dc_checkerboard_4444() {
    // 4444 oracle DC response is a dither checkerboard: with
    // F=2 (DC coeff 2, byte1=1, matrix 4), dev12 = 1 and
    // out = (2048 + 1 + d[y%2][x%2]) >> 2 with d = [[1,2],[3,0]]
    // gives 513 exactly at odd rows / even cols, 512 elsewhere.
    let mut w = BitWriter::new();
    w.se(5, 2);
    w.se(3, -2);
    // diff for block 2: prevdiff=-2 -> magnitude-2 family code
    // for diff 0: z=0, trail bit 0, sign bit 0.
    w.bit(1);
    w.bit(0);
    w.bit(0);
    w.se(0, 0); // block 3 diff (prevdiff 0 -> order 0)
    let data = frame_with_ybits(w.finish(), 1, 0xC0);
    let decoded = decode_frame(&data).unwrap();
    let y = &decoded.planes[0];
    for yy in 0..8 {
        for xx in 0..8 {
            let want = if yy % 2 == 1 && xx % 2 == 0 { 513 } else { 512 };
            assert_eq!(y[yy * 16 + xx], want, "pixel ({xx},{yy})");
        }
    }
}

#[test]
fn dither_dc1_checkerboard_4444() {
    // DC input x=4 (DC coeff 1, byte1=1, matrix 4) gives
    // dev12 = 0 under the fused model, so the whole block is
    // flat 512 (no dither checkerboard) -- discriminates the
    // fused input from a rounded-F input, which would also
    // give dev12=0 here but differs at x=5 (DC grid, round-16
    // probes: x=5 gives dev12=1).
    let mut w = BitWriter::new();
    w.se(5, 1);
    w.se(3, -1); // block 1 diff -1 (first diff always order 3)
    w.se(1, 0); // block 2 diff 0 (prevdiff -1, order 1)
    w.se(0, 0); // block 3 diff 0 (prevdiff 0, order 0)
    let data = frame_with_ybits(w.finish(), 1, 0xC0);
    let decoded = decode_frame(&data).unwrap();
    assert!(decoded.planes[0].iter().all(|&v| v == 512));
}

#[test]
fn pure_1_1_50_4444() {
    // Single coefficient (u,v)=(1,1) with fused input x=200
    // (coeff 50, byte1=1, matrix 4). Expected dev12 pattern is
    // the oracle 12-bit readout for this crafted stream
    // (round-16 probe data), converted by the dither formula.
    let mut w = dc4_zero_bits();
    w.ue(0, 8); // run to scan 3 = (1,1), block 0
    w.ue_neg1(49);
    w.bit(0); // positive level
    let data = frame_with_ybits(w.finish(), 1, 0xC0);
    let decoded = decode_frame(&data).unwrap();
    let dev12: [i64; 64] = [
        48, 41, 27, 10, -10, -27, -41, -48,
        41, 35, 23, 8, -8, -23, -35, -41,
        27, 23, 15, 5, -6, -16, -23, -27,
        10, 8, 5, 2, -2, -6, -8, -10,
        -10, -8, -6, -2, 2, 5, 8, 10,
        -27, -23, -16, -6, 5, 15, 23, 27,
        -41, -35, -23, -8, 8, 23, 35, 41,
        -48, -41, -27, -10, 10, 27, 41, 48,
    ];
    const DITHER: [[i64; 2]; 2] = [[1, 2], [3, 0]];
    let y = &decoded.planes[0];
    for yy in 0..8 {
        for xx in 0..8 {
            let want =
                ((2048 + dev12[yy * 8 + xx] + DITHER[yy % 2][xx % 2]) >> 2).clamp(1, 1023) as u16;
            assert_eq!(y[yy * 16 + xx], want, "pixel ({xx},{yy})");
        }
    }
}

#[test]
fn decode_rejects_alpha_by_name() {
    let mut data = solid_frame();
    data[25] = 1;
    match decode_frame(&data) {
        Err(Error::Unsupported(m)) => assert!(m.contains("alpha"), "{m}"),
        other => panic!("expected named alpha rejection, got {other:?}"),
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
                assert!(m.contains("quantization matrices are not embedded"), "{m}")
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
