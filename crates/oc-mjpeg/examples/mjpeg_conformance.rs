//! Holds the decoder to the compliance data of ITU-T T.83 (JPEG) and T.87
//! (JPEG-LS), which are not in this repository:
//!
//! * `T83_data_files.zip` of
//!   <https://www.itu.int/wftp3/Public/t/testsignal/SpeImage/T83/v1994_11/>
//! * `jlsimgV100.zip`, inside the software of
//!   <https://www.itu.int/rec/T-REC-T.87-199806-I/en>
//!
//! ```text
//! cargo run --release -p oc-mjpeg --example mjpeg_conformance -- <directory>...
//! ```
//!
//! Lossless streams must give the source samples, nearly lossless ones come as
//! close as they state. For the others T.83 transforms the decoded samples
//! again and allows each quantized coefficient to be one off its reference.
//! Here none may be.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use oc_mjpeg::{Decoder, Picture, Process};

/// Every stream of T.83 that there are data for.
const STREAMS: [&str; 20] = [
    "A1", "B2", "C1", "C2", "D1", "D2", "E1", "E2", "F1", "F2", "G1", "H1", "J1", "K1", "L1", "N1", "O1", "O2", "P1",
    "P2",
];

/// Those of T.87: the stream, its source, and the error it can have.
const LS_STREAMS: [(&str, &[&str], u16); 12] = [
    ("T8C0E0", &["TEST8R", "TEST8G", "TEST8B"], 0),
    ("T8C1E0", &["TEST8R", "TEST8G", "TEST8B"], 0),
    ("T8C2E0", &["TEST8R", "TEST8G", "TEST8B"], 0),
    ("T8C0E3", &["TEST8R", "TEST8G", "TEST8B"], 3),
    ("T8C1E3", &["TEST8R", "TEST8G", "TEST8B"], 3),
    ("T8C2E3", &["TEST8R", "TEST8G", "TEST8B"], 3),
    ("T8SSE0", &["TEST8R", "TEST8GR4", "TEST8BS2"], 0),
    ("T8SSE3", &["TEST8R", "TEST8GR4", "TEST8BS2"], 3),
    ("T8NDE0", &["TEST8BS2"], 0),
    ("T8NDE3", &["TEST8BS2"], 3),
    ("T16E0", &["TEST16"], 0),
    ("T16E3", &["TEST16"], 3),
];

type Files = BTreeMap<String, PathBuf>;

/// Every file under `directory` by its name. T.83 has the same one in several.
fn find(directory: &Path, files: &mut Files) -> std::io::Result<()> {
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            find(&path, files)?;
        } else if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
            files.insert(name.to_uppercase(), path.clone());
        }
    }
    Ok(())
}

fn read(files: &Files, name: &str) -> Result<Vec<u8>, String> {
    let path = files.get(name).ok_or(format!("{name} is missing"))?;
    std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))
}

fn samples(picture: &Picture, n: usize) -> Vec<u16> {
    let plane = &picture.planes[n];
    let rows = 0..plane.height();
    match plane.bits() {
        0..=8 => rows.flat_map(|y| plane.row(y).iter().map(|&sample| sample.into())).collect(),
        _ => rows.flat_map(|y| plane.wide_row(y)).copied().collect(),
    }
}

/// The largest difference.
fn furthest(ours: &[u16], theirs: &[u16]) -> Result<u16, String> {
    if ours.len() != theirs.len() {
        return Err(format!("{} samples instead of {}", ours.len(), theirs.len()));
    }
    Ok(ours.iter().zip(theirs).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0))
}

/// The quantization steps of each component in zig-zag order, from the
/// segments before the first scan.
fn steps(data: &[u8]) -> Vec<Vec<u16>> {
    let (mut tables, mut of) = (vec![Vec::new(); 4], Vec::new());
    let mut at = 0;
    while data[at + 1] != 0xDA {
        if data[at] != 0xFF || matches!(data[at + 1], 0xD8 | 0xD9 | 0xFF) {
            at += if data[at..at + 2] == [0xFF, 0xFF] || data[at] != 0xFF { 1 } else { 2 };
            continue;
        }
        let length = usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
        let mut segment = &data[at + 4..at + 2 + length];
        match data[at + 1] {
            0xDB => {
                while let [head, rest @ ..] = segment {
                    let size = 1 + usize::from(head >> 4);
                    let (table, rest) = rest.split_at(64 * size);
                    let step = |bytes: &[u8]| bytes.iter().fold(0, |value, &byte| value << 8 | u16::from(byte));
                    tables[usize::from(head & 15)] = table.chunks(size).map(step).collect();
                    segment = rest;
                }
            }
            0xC4 | 0xC8 | 0xCC => {}
            0xC0..=0xCF => of = segment[6..].chunks(3).map(|component| usize::from(component[2])).collect(),
            _ => {}
        }
        at += 2 + length;
    }
    of.into_iter().map(|number: usize| tables[number].clone()).collect()
}

/// The largest difference of a quantized coefficient, of the blocks that are
/// whole in the picture. `reference` has every block, its coefficients in
/// zig-zag order.
fn furthest_coefficient(picture: &Picture, n: usize, steps: &[u16], reference: &[i16]) -> i32 {
    let (width, height) = (picture.planes[n].width(), picture.planes[n].height());
    let samples = samples(picture, n);
    let middle = f64::from(1u32 << (picture.precision - 1));
    let cosine = |u: usize, x: usize| {
        let scale = if u == 0 { 0.125f64.sqrt() } else { 0.5 };
        scale * ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos()
    };
    let mut order: Vec<(usize, usize)> = (0..64).map(|k| (k / 8, k % 8)).collect();
    order.sort_by_key(|&(v, u)| (u + v, if (u + v) % 2 == 0 { u } else { v }));
    let mut furthest = 0;
    for (by, bx) in (0..height / 8).flat_map(|by| (0..width / 8).map(move |bx| (by, bx))) {
        let block = &reference[64 * (by * width.div_ceil(8) + bx)..][..64];
        for (k, &(v, u)) in order.iter().enumerate() {
            let mut sum = 0.0;
            for (y, x) in (0..8).flat_map(|y| (0..8).map(move |x| (y, x))) {
                let sample = f64::from(samples[(by * 8 + y) * width + bx * 8 + x]) - middle;
                sum += cosine(v, y) * cosine(u, x) * sample;
            }
            let quantized = (sum / f64::from(steps[k])).round() as i32;
            furthest = furthest.max((quantized - i32::from(block[k])).abs());
        }
    }
    furthest
}

fn check_t83(files: &Files, name: &str) -> Result<String, String> {
    let mut decoder = Decoder::new();
    // B1 has the tables of B2.
    let tables = if name == "B2" { read(files, "B1.JPG")? } else { Vec::new() };
    if !tables.is_empty() {
        decoder.prepare(&tables).map_err(|error| format!("B1: {error}"))?;
    }
    let data = read(files, &format!("{name}.JPG"))?;
    let picture = decoder.decode(&data).map_err(|error| error.to_string())?;
    let steps = steps(&[tables, data].concat());
    let bits = picture.precision;
    for (n, steps) in steps.iter().enumerate() {
        // B2 has most of them more than once.
        let letter = match (picture.planes[n].width(), picture.planes[n].height()) {
            (85, 65) => "A",
            (85, 129) => "B",
            (255, 65) => "C",
            (85, 257) => "D",
            size => return Err(format!("component {n} is {size:?}")),
        };
        if picture.process == Process::Lossless {
            let source = read(files, &format!("{letter}{bits}.SRC"))?;
            let source: Vec<u16> = match bits {
                0..=8 => source.iter().map(|&byte| byte.into()).collect(),
                _ => source.chunks_exact(2).map(|pair| u16::from_be_bytes([pair[0], pair[1]])).collect(),
            };
            match furthest(&samples(&picture, n), &source)? {
                0 => {}
                error => return Err(format!("component {n} is {error} off")),
            }
        } else {
            let reference = read(files, &format!("DREF_{letter}{bits}.DCT"))?;
            let reference: Vec<i16> =
                reference.chunks_exact(2).map(|pair| i16::from_be_bytes([pair[0], pair[1]])).collect();
            match furthest_coefficient(&picture, n, steps, &reference) {
                0 => {}
                error => return Err(format!("a coefficient of component {n} is {error} off")),
            }
        }
    }
    Ok(format!("{}, {bits} bits, {} components", picture.process.marker(picture.arithmetic), picture.planes.len()))
}

/// The samples of a PGM file.
fn read_pgm(files: &Files, name: &str) -> Result<Vec<u16>, String> {
    let data = read(files, &format!("{name}.PGM"))?;
    let header = data.iter().enumerate().filter(|(_, &byte)| byte == b'\n').nth(2);
    let samples = &data[header.ok_or(format!("{name}: no header"))?.0 + 1..];
    Ok(match name {
        "TEST16" => samples.chunks_exact(2).map(|pair| u16::from_be_bytes([pair[0], pair[1]])).collect(),
        _ => samples.iter().map(|&byte| byte.into()).collect(),
    })
}

fn check_t87(files: &Files, (name, sources, allowed): (&str, &[&str], u16)) -> Result<String, String> {
    let data = read(files, &format!("{name}.JLS"))?;
    let picture = Decoder::new().decode(&data).map_err(|error| error.to_string())?;
    if picture.planes.len() != sources.len() {
        return Err(format!("{} components", picture.planes.len()));
    }
    for (n, source) in sources.iter().enumerate() {
        let error = furthest(&samples(&picture, n), &read_pgm(files, source)?)?;
        if error > allowed {
            return Err(format!("component {n} is {error} off"));
        }
    }
    Ok(format!("{} bits, {} components, error up to {allowed}", picture.precision, sources.len()))
}

fn main() -> ExitCode {
    let mut files = Files::new();
    let directories: Vec<String> = std::env::args().skip(1).collect();
    if directories.is_empty() {
        eprintln!("usage: mjpeg_conformance <directory>...");
        return ExitCode::from(2);
    }
    for directory in &directories {
        if let Err(error) = find(Path::new(directory), &mut files) {
            eprintln!("mjpeg_conformance: {directory}: {error}");
            return ExitCode::from(2);
        }
    }
    let t83 = STREAMS.iter().map(|name| (*name, check_t83(&files, name)));
    let t87 = LS_STREAMS.iter().map(|stream| (stream.0, check_t87(&files, *stream)));
    let mut failed = 0;
    for (name, result) in t83.chain(t87) {
        match result {
            Ok(what) => println!("PASS {name}: {what}"),
            Err(error) => {
                failed += 1;
                println!("FAIL {name}: {error}");
            }
        }
    }
    println!("{} passed, {failed} failed", STREAMS.len() + LS_STREAMS.len() - failed);
    ExitCode::from(u8::from(failed > 0))
}
