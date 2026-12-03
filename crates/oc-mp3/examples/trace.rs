//! Decode a few frames with the `debug-traces` feature on, writing the
//! intermediate buffers next to the executable.

fn main() {
    let path = std::env::args().nth(1).expect("usage: trace <file.mp3> [frames]");
    let limit: u64 = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(6);
    let data = std::fs::read(path).expect("read input");
    let mut decoder = oc_mp3::Decoder::new();
    for frame in oc_mp3::frames(&data) {
        let end = frame.offset + frame.header.frame_len;
        if let Err(error) = decoder.decode_frame(&data[frame.offset..end]) {
            eprintln!("frame {}: {error}", decoder.decoded_frames());
        }
        if decoder.decoded_frames() >= limit {
            break;
        }
    }
    eprintln!("decoded {} frames", decoder.decoded_frames());
}
