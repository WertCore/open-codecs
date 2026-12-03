use std::env;
use std::fs;

use oc_heif::Image;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: decode_heic <input.heic> [out.png] [out.rgb]");
        std::process::exit(2);
    }
    let image: Image = oc_heif::decode_file(std::path::Path::new(&args[1])).expect("decode");
    eprintln!("{}x{}", image.width, image.height);
    if args.len() >= 3 {
        fs::write(&args[2], image.to_png()).expect("write png");
    }
    if args.len() >= 4 {
        fs::write(&args[3], &image.rgb).expect("write rgb");
    }
}