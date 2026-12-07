//! In-process decoder benchmark for performance regression checks.
//!
//! Usage: `cargo run --release -p oc-av1 --example bench -- <file.obu> <iterations>`

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: bench <file.obu> <iterations>");
    let iters: usize = args.next().expect("iterations").parse().expect("number");
    let data = std::fs::read(&path).expect("read input");
    let obus = oc_av1::obu::parse_obus(&data).expect("parse OBUs");
    let seq = obus
        .iter()
        .find_map(|o| {
            if o.obu_type == oc_av1::ObuType::SequenceHeader {
                oc_av1::sequence::parse_sequence_header(o.payload).ok()
            } else {
                None
            }
        })
        .expect("sequence header");

    let run = |state: &mut oc_av1::DecoderState| -> u64 {
        let mut sum: u64 = 0;
        for obu in &obus {
            match obu.obu_type {
                oc_av1::ObuType::Frame | oc_av1::ObuType::FrameHeader => {
                    if oc_av1::frame::peek_show_existing(&seq, obu.payload).is_some() {
                        continue;
                    }
                    let ctx = state.ref_context();
                    let hdr = oc_av1::frame::parse_uncompressed_header_with_refs(
                        &seq,
                        obu.payload,
                        obu.temporal_id,
                        obu.spatial_id,
                        &ctx,
                    )
                    .expect("header");
                    let img = oc_av1::decode_frame_with_state(&seq, &hdr, obu.payload, state)
                        .expect("decode");
                    if hdr.show_frame {
                        for p in &img.planes {
                            sum = sum.wrapping_add(p.iter().map(|&v| v as u64).sum::<u64>());
                        }
                    }
                }
                _ => {}
            }
        }
        sum
    };

    let mut state = oc_av1::DecoderState::new();
    let warm = run(&mut state);
    std::hint::black_box(warm);
    let t0 = std::time::Instant::now();
    let mut total = 0u64;
    for _ in 0..iters {
        let mut st = oc_av1::DecoderState::new();
        total = total.wrapping_add(run(&mut st));
    }
    let dt = t0.elapsed();
    std::hint::black_box(total);
    let frames = obus
        .iter()
        .filter(|o| {
            matches!(o.obu_type, oc_av1::ObuType::Frame | oc_av1::ObuType::FrameHeader)
                && oc_av1::frame::peek_show_existing(&seq, o.payload).is_none()
        })
        .count();
    println!(
        "iters={} stream_frames={} total_ms={:.2} ms_per_iter={:.2} ms_per_stream_frame={:.3}",
        iters,
        frames,
        dt.as_secs_f64() * 1000.0,
        dt.as_secs_f64() * 1000.0 / iters.max(1) as f64,
        dt.as_secs_f64() * 1000.0 / (iters.max(1) * frames.max(1)) as f64,
    );
}
