//! Decode a low-overhead AV1 stream to a raw YUV file (all shown frames).
//!
//! Usage: `cargo run -p oc-av1 --example decode -- <file.obu> <out.yuv>`

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: decode <file.obu> <out.yuv>");
    let out = args.next().expect("usage: decode <file.obu> <out.yuv>");
    let data = std::fs::read(&path).expect("read input");
    let obus = oc_av1::obu::parse_obus(&data).unwrap_or_else(|e| {
        eprintln!("decode error: {e}");
        std::process::exit(1);
    });
    let mut seq = None;
    let mut state = oc_av1::DecoderState::new();
    let mut buf: Vec<u8> = Vec::new();
    for obu in &obus {
        match obu.obu_type {
            oc_av1::ObuType::SequenceHeader => {
                seq = Some(oc_av1::sequence::parse_sequence_header(obu.payload).unwrap_or_else(|e| {
                    eprintln!("decode error: {e}");
                    std::process::exit(1);
                }));
            }
            oc_av1::ObuType::Frame | oc_av1::ObuType::FrameHeader => {
                let s = seq.as_ref().unwrap_or_else(|| {
                    eprintln!("decode error: sequence header first");
                    std::process::exit(1);
                });
                if let Some(slot) = oc_av1::frame::peek_show_existing(s, obu.payload) {
                    let img = state.display_frame(slot).unwrap_or_else(|| {
                        eprintln!("decode error: show_existing_frame with no stored frame");
                        std::process::exit(1);
                    });
                    emit(&mut buf, s, &img);
                    println!(
                        "show_existing slot={} {}x{} depth={} planes={}",
                        slot,
                        img.width,
                        img.height,
                        s.color.bit_depth,
                        s.color.num_planes
                    );
                    continue;
                }
                let ctx = state.ref_context();
                let hdr = oc_av1::frame::parse_uncompressed_header_with_refs(
                    s,
                    obu.payload,
                    obu.temporal_id,
                    obu.spatial_id,
                    &ctx,
                )
                .unwrap_or_else(|e| {
                    eprintln!("decode error: {e}");
                    std::process::exit(1);
                });
                let img = oc_av1::decode_frame_with_state(s, &hdr, obu.payload, &mut state)
                    .unwrap_or_else(|e| {
                        eprintln!("decode error: {e}");
                        std::process::exit(1);
                    });
                if hdr.show_frame {
                    emit(&mut buf, s, &img);
                }
                println!(
                    "decoded {}x{} depth={} planes={} show={}",
                    img.width,
                    img.height,
                    s.color.bit_depth,
                    s.color.num_planes,
                    hdr.show_frame
                );
            }
            _ => {}
        }
    }
    std::fs::write(&out, &buf).expect("write output");
    println!("wrote {} bytes -> {}", buf.len(), out);
}

fn emit(buf: &mut Vec<u8>, s: &oc_av1::sequence::SequenceHeader, img: &oc_av1::Decoded) {
    let depth = s.color.bit_depth;
    let subx = if s.color.subsampling_x { 1 } else { 0 };
    let suby = if s.color.subsampling_y { 1 } else { 0 };
    if depth == 8 {
        for p in 0..s.color.num_planes {
            let sx = if p > 0 { subx } else { 0 };
            let sy = if p > 0 { suby } else { 0 };
            let pw = (img.width + (1 << sx) - 1) >> sx;
            let ph = (img.height + (1 << sy) - 1) >> sy;
            for row in 0..ph {
                let start = row * pw;
                buf.extend(img.planes[p][start..start + pw].iter().map(|&v| v as u8));
            }
        }
    } else {
        for p in 0..s.color.num_planes {
            let sx = if p > 0 { subx } else { 0 };
            let sy = if p > 0 { suby } else { 0 };
            let pw = (img.width + (1 << sx) - 1) >> sx;
            let ph = (img.height + (1 << sy) - 1) >> sy;
            for row in 0..ph {
                let start = row * pw;
                for &v in &img.planes[p][start..start + pw] {
                    buf.extend_from_slice(&(v as u16).to_le_bytes());
                }
            }
        }
    }
}
