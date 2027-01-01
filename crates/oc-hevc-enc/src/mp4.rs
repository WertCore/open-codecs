//! Coded pictures as an MP4 file.

use oc_hevc::param::Sps;
use oc_mp4::hvcc::HvcC;

use crate::EncoderConfig;

/// Makes a file with one track. `samples` are the pictures in the order of the
/// stream, with lengths before their NAL units and without parameter sets,
/// `order` tells which place each has on the screen, and `keys` which are
/// keyframes.
pub fn mp4(
    config: &EncoderConfig, parameter_sets: &[Vec<u8>], samples: &[Vec<u8>], order: &[usize], keys: &[bool],
) -> Result<Vec<u8>, String> {
    let sps = Sps::parse_nal(&parameter_sets[1]).map_err(|e| e.to_string())?;
    let ptl = &sps.profile_tier_level;
    let constraint = ptl.constraint_flags.iter().fold(0u64, |all, &byte| all << 8 | byte as u64);
    let hvcc = HvcC {
        configuration_version: 1,
        general_profile_space: ptl.profile_space,
        general_tier_flag: ptl.tier_flag as u8,
        general_profile_idc: ptl.profile_idc,
        general_profile_compatibility_flags: ptl.compatibility_flags,
        general_constraint_indicator_flags: constraint << 16,
        general_level_idc: ptl.level_idc,
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        chroma_format: sps.chroma_format_idc as u8,
        bit_depth_luma_minus8: sps.bit_depth_luma.saturating_sub(8) as u8,
        bit_depth_chroma_minus8: sps.bit_depth_chroma.saturating_sub(8) as u8,
        avg_frame_rate: 0,
        constant_frame_rate: 1,
        num_temporal_layers: 1,
        temporal_id_nested: 1,
        length_size_minus_one: 3,
        arrays: (32..=34)
            .map(|kind| (kind, true, parameter_sets.iter().filter(|set| set[0] >> 1 == kind).cloned().collect()))
            .collect(),
    };
    // One second has so many units that a picture has a whole number of them.
    let (rate, per) = (config.fps.0.max(1), config.fps.1.max(1));
    let up = (600 / per).max(1);
    let (Some(timescale), Some(duration)) = (rate.checked_mul(up), per.checked_mul(up)) else {
        return Err("the rate of pictures does not fit into the file".into());
    };
    let offsets: Vec<i32> = order.iter().enumerate().map(|(i, &at)| (at as i64 - i as i64) as i32 * duration as i32).collect();
    let (w, h) = (config.width as u32, config.height as u32);
    let durations = vec![duration; samples.len()];
    Ok(oc_mp4::mux::write_hvc1_mp4_with_sync(&hvcc, w, h, timescale, &durations, samples, &offsets, keys))
}
