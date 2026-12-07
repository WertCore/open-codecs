//! Print the sequence and frame headers of a low-overhead AV1 stream.
//!
//! Usage: `cargo run -p oc-av1 --example inspect -- <file.obu>`

fn main() {
    let path = std::env::args().nth(1).expect("usage: inspect <file.obu>");
    let data = std::fs::read(&path).expect("read input");
    let obus = oc_av1::obu::parse_obus(&data).expect("parse OBUs");
    let mut seq = None;
    let mut ctx = oc_av1::frame::RefContext::default();
    for obu in &obus {
        println!(
            "OBU {:?} temporal_id={} spatial_id={} payload={} offset={}",
            obu.obu_type,
            obu.temporal_id,
            obu.spatial_id,
            obu.payload.len(),
            obu.offset
        );
        match obu.obu_type {
            oc_av1::ObuType::SequenceHeader => {
                let s = oc_av1::sequence::parse_sequence_header(obu.payload).unwrap();
                println!("  seq: {s:#?}");
                seq = Some(s);
            }
            oc_av1::ObuType::Frame | oc_av1::ObuType::FrameHeader => {
                let s = seq.as_ref().expect("sequence header first");
                if let Some(slot) = oc_av1::frame::peek_show_existing(s, obu.payload) {
                    println!("  show_existing_frame slot={slot}");
                    continue;
                }
                let f = oc_av1::frame::parse_uncompressed_header_with_refs(
                    s,
                    obu.payload,
                    obu.temporal_id,
                    obu.spatial_id,
                    &ctx,
                )
                .unwrap();
                // Update the reference context for the next frame.
                if f.frame_type == oc_av1::FrameType::Key && f.show_frame {
                    ctx = oc_av1::frame::RefContext::default();
                }
                for i in 0..oc_av1::constants::NUM_REF_FRAMES {
                    if f.refresh_frame_flags & (1u8 << i) != 0 {
                        ctx.ref_order_hint[i] = f.order_hint;
                        ctx.ref_upscaled_width[i] = f.upscaled_width;
                        ctx.ref_frame_height[i] = f.frame_height;
                        ctx.ref_render_width[i] = f.render_width;
                        ctx.ref_render_height[i] = f.render_height;
                        ctx.ref_gm_params[i] = f.gm_params;
                        ctx.ref_film_grain_params[i] = f.film_grain.clone();
                    }
                }
                println!(
                    "  frame: {}x{} mi={}x{} tiles={}x{} header_bits={} tile_offset={}",
                    f.frame_width,
                    f.frame_height,
                    f.mi_cols,
                    f.mi_rows,
                    f.tile_cols,
                    f.tile_rows,
                    f.header_bits,
                    f.header_bits / 8 + 1
                );
                println!(
                    "  q={} lossless={} tx_mode={:?} cdef={} lr={:?} reduced_tx_set={}",
                    f.base_q_idx,
                    f.coded_lossless,
                    f.tx_mode,
                    f.cdef_bits,
                    f.frame_restoration_type,
                    f.reduced_tx_set
                );
                println!(
                    "  seg={} pre_skip={} last_seg={} dq={} res={} dlf={} lf_multi={} qmatrix={} skip_mode={} intrabc={}",
                    f.segmentation_enabled,
                    f.seg_id_pre_skip,
                    f.last_active_seg_id,
                    f.delta_q_present,
                    f.delta_q_res,
                    f.delta_lf_present,
                    f.delta_lf_multi,
                    f.using_qmatrix,
                    f.skip_mode_present,
                    f.allow_intrabc
                );
                println!(
                    "  lf_levels={:?} sharp={} lf_delta_en={} refd={:?} moded={:?}",
                    f.loop_filter_level,
                    f.loop_filter_sharpness,
                    f.loop_filter_delta_enabled,
                    f.loop_filter_ref_deltas,
                    f.loop_filter_mode_deltas
                );
                println!(
                    "  cdef_damping={} ypri={:?} ysec={:?} uvpri={:?} uvsec={:?}",
                    f.cdef_damping,
                    f.cdef_y_pri_strength,
                    f.cdef_y_sec_strength,
                    f.cdef_uv_pri_strength,
                    f.cdef_uv_sec_strength
                );
            }
            _ => {}
        }
    }
}
