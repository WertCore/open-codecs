//! ocyuvdiff: compare two raw YUV420 files sample by sample.

use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: ocyuvdiff <a.yuv> <b.yuv> <bit_depth> [width height]");
        std::process::exit(2);
    }
    let depth: u32 = args[3].parse().expect("bit depth");
    let a = fs::read(&args[1]).expect("read a");
    let b = fs::read(&args[2]).expect("read b");
    if a.len() != b.len() {
        println!("size mismatch: {} vs {} bytes", a.len(), b.len());
        std::process::exit(1);
    }
    let (sa, sb): (Vec<i32>, Vec<i32>) = if depth <= 8 {
        (
            a.iter().map(|v| *v as i32).collect(),
            b.iter().map(|v| *v as i32).collect(),
        )
    } else {
        (
            a.chunks_exact(2).map(|c| c[0] as i32 | (c[1] as i32) << 8).collect(),
            b.chunks_exact(2).map(|c| c[0] as i32 | (c[1] as i32) << 8).collect(),
        )
    };
    let mut diffs = 0usize;
    let mut max = 0i32;
    let mut sum = 0f64;
    let mut first = None;
    for (i, (x, y)) in sa.iter().zip(sb.iter()).enumerate() {
        let d = (x - y).abs();
        if d != 0 {
            diffs += 1;
            if first.is_none() {
                first = Some((i, *x, *y));
            }
        }
        max = max.max(d);
        sum += (d * d) as f64;
    }
    let peak = ((1i64 << depth) - 1) as f64;
    let mse = sum / sa.len() as f64;
    let psnr = if mse == 0.0 { 99.0 } else { 10.0 * (peak * peak / mse).log10() };
    println!("samples {}  differing {}  max {}  mse {:.6}  psnr {:.2} dB", sa.len(), diffs, max, mse, psnr);
    if let Some((i, x, y)) = first {
        println!("first difference at sample {}: {} vs {}", i, x, y);
    }
    if args.len() >= 6 {
        let w: usize = args[4].parse().expect("width");
        let h: usize = args[5].parse().expect("height");
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let planes = [
            ("Y", 0usize, w, h),
            ("U", w * h, cw, ch),
            ("V", w * h + cw * ch, cw, ch),
        ];
        for (name, off, pw, ph) in planes {
            let mut n = 0usize;
            let mut mx = 0i32;
            let mut fst = None;
            for y in 0..ph {
                for x in 0..pw {
                    let i = off + y * pw + x;
                    let d = (sa[i] - sb[i]).abs();
                    if d != 0 {
                        n += 1;
                        mx = mx.max(d);
                        if fst.is_none() {
                            fst = Some((x, y, sa[i], sb[i]));
                        }
                    }
                }
            }
            match fst {
                Some((x, y, va, vb)) => println!(
                    "  {} {}x{} differing {} max {} first at ({},{}) {} vs {}",
                    name, pw, ph, n, mx, x, y, va, vb
                ),
                None => println!("  {} {}x{} differing 0", name, pw, ph),
            }
        }
    }
}