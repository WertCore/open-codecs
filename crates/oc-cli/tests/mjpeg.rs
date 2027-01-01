//! What `ocmjpegdecode` writes. The images are those of `oc-mjpeg`, whose
//! `tests/processes.rs` describes the picture in them.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The lossless frames with their depth and point transform: SOF3, SOF11 and
/// JPEG-LS.
const LOSSLESS: [(&str, u8, u32); 10] = [
    ("lossless_1_8", 8, 0),
    ("lossless_2_16", 16, 0),
    ("lossless_3_2", 2, 0),
    ("lossless_4_12", 12, 0),
    ("lossless_5_5", 5, 0),
    ("lossless_6_10", 10, 0),
    ("lossless_7_8", 8, 2),
    ("lossless_arithmetic_8", 8, 0),
    ("lossless_arithmetic_16", 16, 0),
    ("jpegls_8", 8, 0),
];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../oc-mjpeg/tests").join(name)
}

/// A directory of its own for each test.
struct Work(PathBuf);

impl Work {
    fn new(name: &str) -> Work {
        let path = std::env::temp_dir().join(format!("ocmjpegdecode-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Work(path)
    }

    /// Decodes to a file of this name, and gives what is in it.
    fn decode(&self, input: &Path, name: &str, options: &[&str]) -> (Output, Option<Vec<u8>>) {
        let output = self.0.join(name);
        let _ = std::fs::remove_file(&output);
        let mut command = Command::new(env!("CARGO_BIN_EXE_ocmjpegdecode"));
        let result = command.arg(input).arg(&output).args(options).output().unwrap();
        (result, std::fs::read(output).ok())
    }

    fn decoded(&self, input: &Path, name: &str, options: &[&str]) -> Vec<u8> {
        let (result, data) = self.decode(input, name, options);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        data.unwrap()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn source(x: usize, y: usize, c: usize, bits: u8, transform: u32) -> u16 {
    let largest = (1usize << bits) - 1;
    let value = ((x * (5 + c) + y * 3) ^ ((x * y * (c + 1)) >> 3)) & 0xFFFF;
    let scale = if largest >= 255 { largest / 255 } else { 1 };
    (((value * scale) & largest) >> transform << transform) as u16
}

/// The source as an image, the high byte of a sample first.
fn image(kind: &str, components: usize, bits: u8, transform: u32) -> Vec<u8> {
    let mut out = format!("{kind}\n37 26\n{}\n", (1u32 << bits) - 1).into_bytes();
    for (y, x) in (0..26).flat_map(|y| (0..37).map(move |x| (y, x))) {
        for c in 0..components {
            out.extend(&source(x, y, c, bits, transform).to_be_bytes()[usize::from(bits <= 8)..]);
        }
    }
    out
}

/// And as planes, the low byte first.
fn planes(components: usize, bits: u8, transform: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for c in 0..components {
        for (y, x) in (0..26).flat_map(|y| (0..37).map(move |x| (y, x))) {
            out.extend(&source(x, y, c, bits, transform).to_le_bytes()[..1 + usize::from(bits > 8)]);
        }
    }
    out
}

#[test]
fn lossless_frames_come_out_as_they_went_in() {
    let work = Work::new("lossless");
    for (name, bits, transform) in LOSSLESS {
        let input = fixture(&format!("processes/{name}.jpg"));
        for threads in ["1", "4"] {
            let options = ["--threads", threads];
            assert!(work.decoded(&input, "out.ppm", &options) == image("P6", 3, bits, transform), "{name}");
        }
        assert!(work.decoded(&input, "out.raw", &["--planes"]) == planes(3, bits, transform), "{name}");
    }
    let grey = fixture("processes/jpegls_16.jpg");
    assert!(work.decoded(&grey, "out.PGM", &[]) == image("P5", 1, 16, 0));
    assert!(work.decoded(&grey, "out.raw", &["--planes"]) == planes(1, 16, 0));
    assert!(work.decoded(&grey, "out.yuv", &[]) == planes(1, 16, 0));
}

/// In `.yuv` the colours are converted, which is said once.
#[test]
fn a_conversion_of_lossless_samples_is_reported() {
    let work = Work::new("report");
    let note = "has a lossless process";
    let said = |input: &Path, name: &str| {
        let (result, _) = work.decode(input, name, &[]);
        assert!(result.status.success());
        String::from_utf8(result.stderr).unwrap().matches(note).count()
    };
    for (name, ..) in LOSSLESS {
        let input = fixture(&format!("processes/{name}.jpg"));
        assert_eq!((said(&input, "out.yuv"), said(&input, "out.ppm")), (1, 0), "{name}");
    }
    for name in ["jpegls_16", "baseline", "rgb"] {
        assert_eq!(said(&fixture(&format!("processes/{name}.jpg")), "out.yuv"), 0, "{name}");
    }
    let image = std::fs::read(fixture("processes/lossless_1_8.jpg")).unwrap();
    let stream = work.0.join("two.mjpeg");
    std::fs::write(&stream, [&image[..], &image].concat()).unwrap();
    assert_eq!(said(&stream, "out.yuv"), 1);
    // Images in one file follow each other.
    assert_eq!(work.decoded(&stream, "out.ppm", &[]), image_twice());
}

fn image_twice() -> Vec<u8> {
    image("P6", 3, 8, 0).repeat(2)
}

#[test]
fn ycbcr_is_converted_as_jfif_has_it() {
    let work = Work::new("jfif");
    for name in ["baseline", "sequential_12"] {
        let input = fixture(&format!("processes/{name}.jpg"));
        let picture = oc_mjpeg::decode(&std::fs::read(&input).unwrap()).unwrap();
        let (width, height, bits) = (picture.width, picture.height, picture.precision);
        let wide = bits > 8;
        let largest = (1u32 << bits) - 1;
        let header = format!("P6\n{width} {height}\n{largest}\n");
        let data = work.decoded(&input, "out.ppm", &[]);
        assert!(data.starts_with(header.as_bytes()));
        let samples: Vec<u16> = match wide {
            true => data[header.len()..].chunks(2).map(|pair| u16::from_be_bytes([pair[0], pair[1]])).collect(),
            false => data[header.len()..].iter().map(|&byte| byte.into()).collect(),
        };
        assert_eq!(samples.len(), 3 * width * height);
        for (at, pixel) in samples.chunks(3).enumerate() {
            let (x, y) = (at % width, at / width);
            let part = |n: usize| {
                let plane = &picture.planes[n];
                let (x, y) = (x * plane.width() / width, y * plane.height() / height);
                f64::from(if wide { plane.wide_row(y)[x] } else { plane.row(y)[x].into() })
            };
            let middle = f64::from(1u32 << (bits - 1));
            let (luma, cb, cr) = (part(0), part(1) - middle, part(2) - middle);
            let expected = [luma + 1.402 * cr, luma - 0.344136 * cb - 0.714136 * cr, luma + 1.772 * cb];
            for (&sample, expected) in pixel.iter().zip(expected) {
                let expected = expected.clamp(0.0, largest.into());
                assert!((f64::from(sample) - expected).abs() <= 0.5001, "{name}: {x}, {y}: {sample}, {expected}");
            }
        }
    }
}

#[test]
fn what_a_format_cannot_have_is_refused_and_leaves_no_file() {
    let work = Work::new("refused");
    let colour = fixture("processes/lossless_1_8.jpg");
    let two = fixture("exotic/twocomponents.jpg");
    for (input, name, options, why, code) in [
        (&colour, "out.pgm", &[][..], "not greyscale", 1),
        (&two, "out.ppm", &[], "nothing says the colours", 1),
        (&two, "out.yuv", &[], "nothing says the colours", 1),
        (&colour, "out.ppm", &["--planes"], "without a header", 2),
    ] {
        let (result, data) = work.decode(input, name, options);
        assert_eq!(result.status.code(), Some(code), "{name}");
        assert!(String::from_utf8(result.stderr).unwrap().contains(why), "{name}");
        assert!(data.is_none(), "{name}");
    }
    // The components of any picture have a place, and are described.
    let (result, data) = work.decode(&two, "out.raw", &["--planes"]);
    let picture = oc_mjpeg::decode(&std::fs::read(&two).unwrap()).unwrap();
    let expected: Vec<u8> = picture.planes.iter().flat_map(|plane| plane.to_packed()).collect();
    assert_eq!(data.unwrap(), expected);
    assert!(String::from_utf8(result.stdout).unwrap().starts_with("2 planes of 8 bits: "));
}
