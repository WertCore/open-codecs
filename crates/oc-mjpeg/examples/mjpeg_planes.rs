//! Writes the components of a JPEG still as they are coded, one after the
//! other, without upsampling or a conversion of colours: a byte for each
//! sample of up to eight bits, and two, the low one first, for more.
//!
//! ```text
//! cargo run -p oc-mjpeg --example mjpeg_planes -- <in.jpg> <out>
//! ```

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        eprintln!("usage: mjpeg_planes <in.jpg> <out>");
        return ExitCode::from(2);
    };
    let picture = std::fs::read(input)
        .map_err(|error| error.to_string())
        .and_then(|data| oc_mjpeg::decode(&data).map_err(|error| error.to_string()));
    let written = picture.and_then(|picture| {
        let sizes: Vec<_> = picture.planes.iter().map(|plane| (plane.width(), plane.height())).collect();
        let process = picture.process.marker(picture.arithmetic);
        println!("{process} {} bits {:?} {sizes:?}", picture.precision, picture.colour);
        let planes: Vec<u8> = picture.planes.iter().flat_map(|plane| plane.to_packed()).collect();
        std::fs::write(output, planes).map_err(|error| error.to_string())
    });
    match written {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mjpeg_planes: {input}: {error}");
            ExitCode::FAILURE
        }
    }
}
