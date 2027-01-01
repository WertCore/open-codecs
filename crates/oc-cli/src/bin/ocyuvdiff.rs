//! ocyuvdiff: compare two raw YUV files sample by sample.
//!
//! The chroma format defaults to 4:2:0; pass 422, 444 or 440 as the
//! seventh argument (after the frame count) for the other sampling
//! layouts, or 400 for greyscale, which has no chroma planes.
//!
//! Both files are streamed in fixed-size chunks, so multi-megapixel frames
//! (tens of megabytes per plane) never have to be resident at once.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

const CHUNK: usize = 1 << 16;

fn usage() -> ! {
    eprintln!(
        "usage: ocyuvdiff <a.yuv> <b.yuv> <bit_depth> [width height [frames [chroma]]]"
    );
    std::process::exit(2);
}

#[derive(Default)]
struct Acc {
    differing: usize,
    max: u32,
    sum_sq: f64,
    first: Option<(usize, usize, u32, u32)>,
}

impl Acc {
    fn add(&mut self, index: usize, width: usize, a: u32, b: u32) {
        let d = a.abs_diff(b);
        if d == 0 {
            return;
        }
        self.differing += 1;
        self.max = self.max.max(d);
        self.sum_sq += (d as f64) * (d as f64);
        if self.first.is_none() {
            self.first = Some((index % width, index / width, a, b));
        }
    }

    fn merge(&mut self, other: &Acc) {
        self.differing += other.differing;
        self.max = self.max.max(other.max);
        self.sum_sq += other.sum_sq;
        if self.first.is_none() {
            self.first = other.first;
        }
    }
}

/// Reads `n` samples from `reader` into `buf`.
fn read_samples<R: Read>(reader: &mut R, buf: &mut [u32], wide: bool) -> std::io::Result<()> {
    let mut raw = vec![0u8; buf.len() * if wide { 2 } else { 1 }];
    reader.read_exact(&mut raw)?;
    if wide {
        for (i, out) in buf.iter_mut().enumerate() {
            *out = raw[2 * i] as u32 | (raw[2 * i + 1] as u32) << 8;
        }
    } else {
        for (i, out) in buf.iter_mut().enumerate() {
            *out = raw[i] as u32;
        }
    }
    Ok(())
}

/// Compares `n` samples of one plane starting at sample offset `start`.
fn compare_plane(
    a: &mut BufReader<File>,
    b: &mut BufReader<File>,
    start: usize,
    n: usize,
    width: usize,
    wide: bool,
) -> std::io::Result<Acc> {
    let stride = if wide { 2u64 } else { 1u64 };
    a.seek(SeekFrom::Start(start as u64 * stride))?;
    b.seek(SeekFrom::Start(start as u64 * stride))?;
    let mut sa = vec![0u32; CHUNK];
    let mut sb = vec![0u32; CHUNK];
    let mut acc = Acc::default();
    let mut done = 0usize;
    while done < n {
        let take = (n - done).min(CHUNK);
        read_samples(a, &mut sa[..take], wide)?;
        read_samples(b, &mut sb[..take], wide)?;
        for i in 0..take {
            acc.add(done + i, width, sa[i], sb[i]);
        }
        done += take;
    }
    Ok(acc)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        usage();
    }
    let depth: u32 = args[3].parse().expect("bit depth");
    let wide = depth > 8;
    let fa = File::open(&args[1]).expect("open a");
    let fb = File::open(&args[2]).expect("open b");
    let len_a = fa.metadata().expect("stat a").len() as usize;
    let len_b = fb.metadata().expect("stat b").len() as usize;
    if len_a != len_b {
        println!("size mismatch: {} vs {} bytes", len_a, len_b);
        std::process::exit(1);
    }
    let bytes_per_sample = if wide { 2 } else { 1 };
    let total = len_a / bytes_per_sample;
    let mut a = BufReader::with_capacity(1 << 20, fa);
    let mut b = BufReader::with_capacity(1 << 20, fb);

    let (w, h) = if args.len() >= 6 {
        (
            args[4].parse::<usize>().expect("width"),
            args[5].parse::<usize>().expect("height"),
        )
    } else {
        let px = total * 2 / 3;
        let side = (px as f64).sqrt() as usize;
        (side, side)
    };
    let frames: usize = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(1);
    let (cw, ch) = match args.get(7).map(|s| s.as_str()) {
        Some("444") => (w, h),
        Some("422") => (w.div_ceil(2), h),
        Some("440") => (w, h.div_ceil(2)),
        Some("400") => (0, 0),
        _ => (w.div_ceil(2), h.div_ceil(2)),
    };
    let (y_size, c_size) = (w * h, cw * ch);
    let frame_size = y_size + 2 * c_size;

    let mut global = Acc::default();
    let mut compared = 0usize;
    let mut details: Vec<String> = Vec::new();
    for f in 0..frames {
        let base = f * frame_size;
        if base + frame_size > total {
            break;
        }
        let planes = [
            ("Y", base, y_size, w, h),
            ("U", base + y_size, c_size, cw, ch),
            ("V", base + y_size + c_size, c_size, cw, ch),
        ];
        let mut counts = Vec::new();
        for (name, off, n, pw, ph) in planes {
            // A greyscale frame has no chroma planes to speak of.
            if n == 0 {
                counts.push(0);
                continue;
            }
            let acc = compare_plane(&mut a, &mut b, off, n, pw, wide).expect("read plane");
            match acc.first {
                Some((x, y, va, vb)) => details.push(format!(
                    "  {:<2} {}x{} differing {} max {} first at ({},{}) {} vs {}",
                    name, pw, ph, acc.differing, acc.max, x, y, va, vb
                )),
                None => details.push(format!(
                    "  {:<2} {}x{} differing 0",
                    name, pw, ph
                )),
            }
            counts.push(acc.differing);
            global.merge(&acc);
        }
        compared += frame_size;
        if frames > 1 {
            details.push(format!(
                "frame {}: Y {} U {} V {}",
                f, counts[0], counts[1], counts[2]
            ));
        }
    }

    let peak = ((1u64 << depth) - 1) as f64;
    let mse = if compared == 0 { 0.0 } else { global.sum_sq / compared as f64 };
    let psnr = if mse == 0.0 { 99.0 } else { 10.0 * (peak * peak / mse).log10() };
    println!(
        "samples {}  differing {}  max {}  mse {:.6}  psnr {:.2} dB",
        compared, global.differing, global.max, mse, psnr
    );
    for line in &details {
        println!("{}", line);
    }
    if let Some((x, y, va, vb)) = global.first {
        println!("first difference at ({},{}): {} vs {}", x, y, va, vb);
    }
    if global.differing != 0 {
        std::process::exit(1);
    }
}
