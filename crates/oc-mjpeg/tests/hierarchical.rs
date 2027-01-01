//! Hierarchical frames (T.81 Annex J) with Huffman coding. No other program is
//! known that writes them, so these come from the encoder in `support`; the
//! ones with arithmetic coding are in `src/hierarchy.rs`.

mod support;

use oc_mjpeg::{decode, Picture, Process};
use support::{category, encode, magnitude_bits, pattern, segment, written, BitWriter, Codes, FrameSpec, Random, TableSpec};

/// Symbols 0 to 255: 200 codes of eight bits and 56 of nine.
fn every_symbol() -> TableSpec {
    let mut counts = [0; 16];
    (counts[7], counts[8]) = (200, 56);
    TableSpec { counts, symbols: (0..=255).collect() }
}

fn image(size: (u16, u16), precision: u8, components: u8, parts: &[&[u8]]) -> Vec<u8> {
    let mut header = vec![precision];
    header.extend(size.1.to_be_bytes());
    header.extend(size.0.to_be_bytes());
    header.push(components);
    header.extend((1..=components).flat_map(|id| [id, 0x11, 0]));
    let mut out = vec![0xFF, 0xD8];
    segment(&mut out, 0xDE, &header);
    parts.iter().for_each(|part| out.extend(*part));
    out.extend([0xFF, 0xD9]);
    out
}

/// What is between the start and the end of the image.
fn frame(data: &[u8]) -> &[u8] {
    &data[2..data.len() - 2]
}

fn row(picture: &Picture, n: usize, y: usize) -> Vec<i32> {
    picture.planes[n].row(y).iter().map(|&sample| sample.into()).collect()
}

/// A second frame of the size of the first, with differences of every size.
fn differences(process: u8) -> FrameSpec {
    let mut random = Random(9);
    let mut spec = FrameSpec::new(40, 24, &[(1, 1); 3], 50);
    spec.process = process;
    spec.jfif = None;
    spec.dc_tables = vec![every_symbol(); 2];
    spec.ac_tables = vec![every_symbol(); 2];
    spec.quant_tables = vec![[1; 64]; 2];
    let mut value = |bits: u64| {
        let size = 1i32 << random.below(bits + 1);
        (random.below(2 * size as u64) as i32 - size) as i16
    };
    for (n, block) in spec.coefficients.iter_mut().flatten().enumerate() {
        block[0] = value(10);
        for at in (n % 5..64).step_by(1 + n % 17).filter(|&at| at != 0) {
            block[at] = value(if n % 6 == 0 { 10 } else { 3 });
        }
    }
    // Table J.2: one bit more than in any other frame.
    spec.coefficients[0][3][7] = 2047;
    spec
}

#[test]
fn dct_frames_add_to_the_samples() {
    let mut first = pattern(40, 24, &[(1, 1); 3], 3);
    first.jfif = None;
    let first = encode(&first);
    let alone = decode(&first).unwrap();
    for (process, restart_interval) in [(0xC5, 0), (0xC5, 4), (0xC6, 0), (0xC6, 7)] {
        let mut second = differences(process);
        second.restart_interval = restart_interval;
        let data = image((40, 24), 8, 3, &[frame(&first), frame(&encode(&second))]);
        let picture = decode(&data).unwrap();
        assert_eq!((picture.process, picture.hierarchical), (Process::Baseline, true));
        for n in 0..3 {
            for y in 0..24 {
                let (sums, references) = (row(&picture, n, y), row(&alone, n, y));
                for (x, (sum, reference)) in sums.into_iter().zip(references).enumerate() {
                    let block = second.coefficients[n][y / 8 * 5 + x / 8].map(i32::from);
                    // Ties go up, and double precision can be a little below them.
                    let difference = (written(&block, x % 8, y % 8) + 0.5 + 1e-9).floor() as i32;
                    assert_eq!(sum, (reference + difference).clamp(0, 255), "{process:x}: {n}, {x}, {y}");
                }
            }
        }
    }
}

#[test]
fn a_lossless_frame_can_be_the_last() {
    let mut first = pattern(40, 24, &[(1, 1); 3], 3);
    first.jfif = None;
    let first = encode(&first);
    let alone = decode(&first).unwrap();
    let mut random = Random(4);
    let target: Vec<Vec<i32>> = (0..3).map(|_| (0..40 * 24).map(|_| random.below(256) as i32).collect()).collect();
    // SOF7, one scan for each component.
    let (mut second, mut header) = (Vec::new(), vec![8, 0, 24, 0, 40, 3]);
    header.extend([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    segment(&mut second, 0xC7, &header);
    let codes = Codes::of(&every_symbol());
    let table = every_symbol();
    segment(&mut second, 0xC4, &[&[0][..], &table.counts, &table.symbols].concat());
    for (n, target) in target.iter().enumerate() {
        segment(&mut second, 0xDA, &[1, n as u8 + 1, 0, 0, 0, 0]);
        let mut writer = BitWriter::new();
        for (y, line) in target.chunks(40).enumerate() {
            for (sample, reference) in line.iter().zip(row(&alone, n, y)) {
                let size = category(sample - reference);
                let (code, length) = codes.of_symbol(size as u8);
                writer.write(code.into(), length.into());
                writer.write(magnitude_bits(sample - reference), size);
            }
        }
        writer.finish();
        second.extend(writer.bytes);
    }
    let picture = decode(&image((40, 24), 8, 3, &[frame(&first), &second])).unwrap();
    for (n, target) in target.iter().enumerate() {
        for (y, line) in target.chunks(40).enumerate() {
            assert_eq!(row(&picture, n, y), line, "{n}, {y}");
        }
    }
}
