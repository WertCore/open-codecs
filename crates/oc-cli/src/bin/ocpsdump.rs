//! ocpsdump: walk the PPS syntax field by field and print bit positions.

use oc_bitstream::rbsp::ebsp_to_rbsp;
use oc_bitstream::BitReader;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: ocpsdump <input.mp4>");
        std::process::exit(2);
    }
    let movie = match oc_mp4::open(&args[1]) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("cannot open {}: {}", args[1], e);
            std::process::exit(1);
        }
    };
    let track = movie.video_track().expect("no video track");
    let entry = track.sample_entry.clone().expect("no sample entry");
    let hvcc = entry.hvc_c.as_ref().expect("no hvcC");
    for (nal_type, _c, nalus) in &hvcc.arrays {
        if *nal_type != 34 {
            continue;
        }
        let rbsp = ebsp_to_rbsp(&nalus[0]);
        let mut r = BitReader::new(&rbsp);
        r.skip(16).unwrap();
        println!("pps_id {} @{}", r.ue().unwrap(), r.bit_pos());
        println!("sps_id {} @{}", r.ue().unwrap(), r.bit_pos());
        println!("dependent {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("output_flag {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("extra_slice_bits {} @{}", r.u(3).unwrap(), r.bit_pos());
        println!("sign_data_hiding {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("cabac_init_present {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("l0_default {} @{}", r.ue().unwrap(), r.bit_pos());
        println!("l1_default {} @{}", r.ue().unwrap(), r.bit_pos());
        println!("init_qp {} @{}", r.se().unwrap(), r.bit_pos());
        println!("constrained_intra {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("transform_skip {} @{}", r.flag().unwrap(), r.bit_pos());
        let cu_qp = r.flag().unwrap();
        println!("cu_qp_delta {} @{}", cu_qp, r.bit_pos());
        if cu_qp {
            println!("diff_cu_qp_delta_depth {} @{}", r.ue().unwrap(), r.bit_pos());
        }
        println!("cb_qp_offset {} @{}", r.se().unwrap(), r.bit_pos());
        println!("cr_qp_offset {} @{}", r.se().unwrap(), r.bit_pos());
        println!("slice_chroma_offsets {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("weighted_pred {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("weighted_bipred {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("transquant_bypass {} @{}", r.flag().unwrap(), r.bit_pos());
        let tiles = r.flag().unwrap();
        println!("tiles {} @{}", tiles, r.bit_pos());
        println!("wpp {} @{}", r.flag().unwrap(), r.bit_pos());
        if tiles {
            panic!("tiles not expected here");
        }
        println!("lf_across_slices {} @{}", r.flag().unwrap(), r.bit_pos());
        let deblock = r.flag().unwrap();
        println!("deblock_control_present {} @{}", deblock, r.bit_pos());
        if deblock {
            let over = r.flag().unwrap();
            println!("  override_enabled {} @{}", over, r.bit_pos());
            let disabled = r.flag().unwrap();
            println!("  disabled {} @{}", disabled, r.bit_pos());
            if !disabled {
                println!("  beta {} @{}", r.se().unwrap(), r.bit_pos());
                println!("  tc {} @{}", r.se().unwrap(), r.bit_pos());
            }
        }
        let scaling = r.flag().unwrap();
        println!("scaling_list_data_present {} @{}", scaling, r.bit_pos());
        if scaling {
            panic!("scaling list data");
        }
        println!("lists_modification {} @{}", r.flag().unwrap(), r.bit_pos());
        println!("log2_parallel_merge {} @{}", r.ue().unwrap(), r.bit_pos());
        println!("slice_seg_header_ext {} @{}", r.flag().unwrap(), r.bit_pos());
        let ext = r.flag().unwrap();
        println!("pps_extension_present {} @{}", ext, r.bit_pos());
        if ext {
            println!("  range_ext {} @{}", r.flag().unwrap(), r.bit_pos());
            println!("  multilayer {} @{}", r.flag().unwrap(), r.bit_pos());
            println!("  3d {} @{}", r.flag().unwrap(), r.bit_pos());
            println!("  scc {} @{}", r.flag().unwrap(), r.bit_pos());
            println!("  ext4bits {} @{}", r.u(4).unwrap(), r.bit_pos());
        }
        println!("remaining bits: {} (total {})", r.bits_left(), r.len_bits());
    }
}
