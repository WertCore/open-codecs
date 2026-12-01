//! ocbitdump: dump the bits of the parameter sets found in an MP4 file.

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: ocbitdump <input.mp4>");
        std::process::exit(2);
    }
    let movie = oc_mp4::open(&args[1]).expect("cannot open mp4");
    let track = movie.video_track().expect("no video track");
    let entry = track.sample_entry.clone().expect("no sample entry");
    let hvcc = match &entry.hvc_c {
        Some(h) => h,
        None => {
            eprintln!("no hvcC");
            return;
        }
    };
    for (nal_type, _complete, nalus) in &hvcc.arrays {
        for nal in nalus {
            println!("NAL type {} ({} bytes):", nal_type, nal.len());
            let hex: Vec<String> = nal.iter().map(|b| format!("{:02x}", b)).collect();
            println!("  {}", hex.join(" "));
            let rbsp = oc_hevc::bitreader::ebsp_to_rbsp(nal);
            let mut bits = String::new();
            for (i, b) in rbsp.iter().enumerate().skip(2) {
                for k in (0..8).rev() {
                    bits.push(if (b >> k) & 1 != 0 { '1' } else { '0' });
                }
                let _ = i;
            }
            for chunk in bits.as_bytes().chunks(8) {
                println!("  {}", std::str::from_utf8(chunk).unwrap());
            }
        }
    }
}
