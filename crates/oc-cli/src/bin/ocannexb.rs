//! ocannexb: rewrites the HEVC track of an MP4 file as an Annex-B stream.
//!
//! Useful for feeding other decoders (or the scaling list patcher) without
//! relying on external tools to extract the elementary stream.

use std::fs::File;
use std::io::Write;

use oc_cli::output::check_paths;

fn usage() -> ! {
    eprintln!("usage: ocannexb <input.mp4> <output.hevc>");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        usage();
    }
    if let Err(e) = check_paths(&args[1], &args[2]) {
        eprintln!("{}: {}", args[1], e);
        std::process::exit(1);
    }
    let movie = match oc_mp4::open(&args[1]) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot open {}: {}", args[1], e);
            std::process::exit(1);
        }
    };
    let track = match movie.video_track() {
        Some(t) => t,
        None => {
            eprintln!("no video track");
            std::process::exit(1);
        }
    };
    let entry = match track.sample_entry.clone() {
        Some(e) => e,
        None => {
            eprintln!("no sample entry");
            std::process::exit(1);
        }
    };
    let table = track.sample_table();
    if table.is_empty() {
        eprintln!("{}: the video track has no samples", args[1]);
        std::process::exit(1);
    }
    let mut file = File::open(&args[1]).expect("open failed");
    let read = |file: &mut File, index: usize| {
        let (offset, size) = table[index];
        oc_mp4::read_at(file, offset, size as usize).unwrap_or_else(|e| {
            if index > 0 {
                eprintln!("{}: has the {} sample(s) before the error", args[2], index);
            }
            eprintln!("sample {}: {}", index, e);
            std::process::exit(1);
        })
    };
    let first = read(&mut file, 0);
    let mut out = File::create(&args[2]).expect("create failed");

    // Parameter sets first, the same order the MP4 sample entry lists them.
    if let Some(hvcc) = &entry.hvc_c {
        for (_nal_type, _complete, nalus) in &hvcc.arrays {
            for nal in nalus {
                out.write_all(&[0, 0, 0, 1]).unwrap();
                out.write_all(nal).unwrap();
            }
        }
    }
    for index in 0..table.len() {
        let later;
        let data = if index == 0 {
            &first
        } else {
            later = read(&mut file, index);
            &later
        };
        for nal in oc_mp4::sample_nals(data, &entry) {
            out.write_all(&[0, 0, 0, 1]).unwrap();
            out.write_all(&nal).unwrap();
        }
    }
    eprintln!("wrote {} samples to {}", table.len(), args[2]);
}