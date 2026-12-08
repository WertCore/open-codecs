//! Print the parsed uncompressed header of every frame in an IVF file.
//!
//! Usage: `cargo run -p oc-vp9 --example dump_hdr -- <file.ivf>`

fn main() {
    let path = std::env::args().nth(1).expect("usage: dump_hdr <file.ivf>");
    let data = std::fs::read(&path).expect("read input");
    if data.len() < 32 || &data[0..4] != b"DKIF" {
        eprintln!("{path}: not an IVF file");
        std::process::exit(2);
    }
    let mut state = oc_vp9::HeaderState::default();
    let mut pos = 32usize;
    let mut index = 0usize;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
        pos += 12;
        if pos + size > data.len() {
            eprintln!("frame {index}: truncated ({size} bytes claimed)");
            std::process::exit(1);
        }
        let frame = &data[pos..pos + size];
        match oc_vp9::parse_frame_header(frame, &state) {
            Ok(h) => {
                println!(
                    "frame{index} profile={} {:?} show={} err_res={} intra={} {}x{} render={}x{} \
                     mi={}x{} sb64={}x{} depth={} cs={} range={} sub={}/{} tiles_log2={}/{} \
                     hdr_bytes={} hdr_bits={} lf_level={} base_q={} lossless={} seg={} ctx={}",
                    h.profile,
                    h.frame_type,
                    h.show_frame,
                    h.error_resilient_mode,
                    h.frame_is_intra,
                    h.frame_width,
                    h.frame_height,
                    h.render_width,
                    h.render_height,
                    h.mi_cols,
                    h.mi_rows,
                    h.sb64_cols,
                    h.sb64_rows,
                    h.bit_depth,
                    h.color_space,
                    h.color_range,
                    h.subsampling_x,
                    h.subsampling_y,
                    h.tile_cols_log2,
                    h.tile_rows_log2,
                    h.header_size_in_bytes,
                    h.header_bits,
                    h.loop_filter_level,
                    h.base_q_idx,
                    h.lossless,
                    h.segmentation.enabled,
                    h.frame_context_idx,
                );
                if h.frame_is_intra && !h.show_existing_frame {
                    let start = h.header_bits / 8;
                    let end = start + h.header_size_in_bytes as usize;
                    if end > frame.len() {
                        eprintln!("frame{index}: compressed header overruns the frame");
                        std::process::exit(1);
                    }
                    let mut probs = oc_vp9::FrameProbs::new_defaults();
                    match oc_vp9::parse_compressed_header_intra(&h, &mut probs, &frame[start..end])
                    {
                        Ok(ch) => println!(
                            "  compressed: tx_mode={} bits={}/{}",
                            ch.tx_mode,
                            ch.bits_consumed,
                            h.header_size_in_bytes as usize * 8,
                        ),
                        Err(e) => {
                            eprintln!("frame{index}: compressed header error: {e}");
                            std::process::exit(1);
                        }
                    }
                } else if !h.show_existing_frame {
                    println!("  compressed: inter (not yet parsed)");
                }
                state.apply(&h);
            }
            Err(e) => {
                eprintln!("frame{index}: parse error: {e}");
                std::process::exit(1);
            }
        }
        pos += size;
        index += 1;
    }
    println!("{index} frame(s)");
}
