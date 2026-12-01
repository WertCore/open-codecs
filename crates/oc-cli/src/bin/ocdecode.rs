//! ocdecode: decode the HEVC video track of an MP4 file to raw YUV.

use std::fs::File;
use std::io::{BufWriter, Write};

use oc_hevc::Decoder;

fn usage() -> ! {
    eprintln!("usage: ocdecode <input.mp4> <output.yuv> [--frames N] [--verbose]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let mut frames: usize = usize::MAX;
    let mut verbose = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                frames = args[i + 1].parse().expect("bad frame count");
                i += 2;
            }
            "--verbose" => {
                verbose = true;
                i += 1;
            }
            other => panic!("unknown option {}", other),
        }
    }

    let movie = oc_mp4::open(&args[1]).expect("cannot open mp4");
    let track = movie.video_track().expect("no video track");
    let entry = track.sample_entry.clone().expect("no sample entry");
    let table = track.sample_table();
    let mut file = File::open(&args[1]).expect("open failed");
    let mut out = BufWriter::new(File::create(&args[2]).expect("create failed"));

    let mut decoder = Decoder::new();
    if let Some(hvcc) = &entry.hvc_c {
        for (nal_type, _complete, nalus) in &hvcc.arrays {
            for nal in nalus {
                if let Err(e) = decoder.decode_nal(nal) {
                    eprintln!("parameter set array {} ({} bytes): {}", nal_type, nal.len(), e);
                    std::process::exit(1);
                }
            }
        }
    }

    let mut written = 0usize;
    let mut complete = true;
    'samples: for (idx, &(offset, size)) in table.iter().enumerate() {
        let data = oc_mp4::read_at(&mut file, offset, size as usize).expect("read sample");
        let nals = oc_mp4::sample_nals(&data, &entry);
        for nal in nals {
            let pic = match decoder.decode_nal(&nal) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("sample {}: {}", idx, e);
                    std::process::exit(1);
                }
            };
            if let Some(pic) = pic {
                write_picture(&mut out, &pic, &mut written, verbose);
                // --frames counts displayed pictures, like most decoders.
                if written >= frames {
                    complete = false;
                    break 'samples;
                }
            }
        }
    }
    if complete {
        for pic in decoder.flush() {
            write_picture(&mut out, &pic, &mut written, verbose);
        }
    }
    out.flush().expect("flush");
    eprintln!("decoded {} pictures", written);
}

fn write_picture<W: Write>(out: &mut W, pic: &oc_hevc::picture::Picture, written: &mut usize, verbose: bool) {
    let cw = pic.visible_width.div_ceil(2);
    let ch = pic.visible_height.div_ceil(2);
    write_plane(out, &pic.y, pic.visible_width, pic.visible_height, pic.bit_depth);
    write_plane(out, &pic.u, cw, ch, pic.bit_depth);
    write_plane(out, &pic.v, cw, ch, pic.bit_depth);
    *written += 1;
    if verbose {
        eprintln!("picture {} poc {} size {}x{}", *written, pic.poc, pic.width, pic.height);
    }
}

fn write_plane<W: Write>(
    out: &mut W,
    plane: &oc_hevc::picture::Plane,
    width: usize,
    height: usize,
    bit_depth: u32,
) {
    let mut bytes = Vec::with_capacity(width * height * 2);
    for y in 0..height {
        let row = &plane.data[y * plane.width..y * plane.width + width];
        if bit_depth <= 8 {
            bytes.extend(row.iter().map(|v| *v as u8));
        } else {
            for v in row {
                bytes.push(*v as u8);
                bytes.push((*v >> 8) as u8);
            }
        }
    }
    out.write_all(&bytes).expect("write");
}
