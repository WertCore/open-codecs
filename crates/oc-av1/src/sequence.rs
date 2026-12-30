//! `sequence_header_obu()` and `color_config()` (AV1 sections 5.5.1 / 5.5.2).

use crate::bitreader::BitReader;
use crate::constants::*;
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingInfo {
    pub num_units_in_display_tick: u32,
    pub time_scale: u32,
    pub equal_picture_interval: bool,
    pub num_ticks_per_picture: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderModelInfo {
    pub buffer_delay_length_minus_1: u8,
    pub num_units_in_decoding_tick: u32,
    pub buffer_removal_time_length_minus_1: u8,
    pub frame_presentation_time_length_minus_1: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperatingPoint {
    pub idc: u16,
    pub level_idx: u8,
    pub tier: u8,
    pub decoder_model_present: bool,
    pub initial_display_delay_present: bool,
    pub initial_display_delay_minus_1: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorConfig {
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub num_planes: usize,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub timing_info_present: bool,
    pub timing: Option<TimingInfo>,
    pub decoder_model_info_present: bool,
    pub decoder_model: Option<DecoderModelInfo>,
    pub initial_display_delay_present: bool,
    pub operating_points: Vec<OperatingPoint>,

    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width: u32,
    pub max_frame_height: u32,

    pub frame_id_numbers_present: bool,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,

    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub seq_force_screen_content_tools: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits: u8,

    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,

    pub color: ColorConfig,
    pub film_grain_params_present: bool,
}

impl SequenceHeader {
    /// Superblock size in luma samples (64 or 128).
    pub fn sb_size(&self) -> usize {
        if self.use_128x128_superblock {
            128
        } else {
            64
        }
    }

    /// `sbShift`: 4 for 64x64 superblocks, 5 for 128x128.
    pub fn sb_shift(&self) -> u32 {
        if self.use_128x128_superblock {
            5
        } else {
            4
        }
    }
}

pub fn parse_sequence_header(data: &[u8]) -> Result<SequenceHeader> {
    let mut br = BitReader::new(data);

    let seq_profile = br.u(3)? as u8;
    let still_picture = br.flag()?;
    let reduced_still_picture_header = br.flag()?;

    let mut timing_info_present = false;
    let mut timing = None;
    let mut decoder_model_info_present = false;
    let mut decoder_model = None;
    let mut initial_display_delay_present = false;
    let mut operating_points = Vec::new();

    if reduced_still_picture_header {
        let level_idx = br.u(5)? as u8;
        operating_points.push(OperatingPoint {
            idc: 0,
            level_idx,
            tier: 0,
            decoder_model_present: false,
            initial_display_delay_present: false,
            initial_display_delay_minus_1: 0,
        });
    } else {
        timing_info_present = br.flag()?;
        if timing_info_present {
            let num_units_in_display_tick = br.u(32)?;
            let time_scale = br.u(32)?;
            let equal_picture_interval = br.flag()?;
            let num_ticks_per_picture = if equal_picture_interval {
                br.uvlc()?.saturating_add(1)
            } else {
                0
            };
            timing = Some(TimingInfo {
                num_units_in_display_tick,
                time_scale,
                equal_picture_interval,
                num_ticks_per_picture,
            });

            decoder_model_info_present = br.flag()?;
            if decoder_model_info_present {
                let buffer_delay_length_minus_1 = br.u(5)? as u8;
                let num_units_in_decoding_tick = br.u(32)?;
                let buffer_removal_time_length_minus_1 = br.u(5)? as u8;
                let frame_presentation_time_length_minus_1 = br.u(5)? as u8;
                decoder_model = Some(DecoderModelInfo {
                    buffer_delay_length_minus_1,
                    num_units_in_decoding_tick,
                    buffer_removal_time_length_minus_1,
                    frame_presentation_time_length_minus_1,
                });
            }
        }

        initial_display_delay_present = br.flag()?;
        let operating_points_cnt_minus_1 = br.u(5)? as usize;
        for _ in 0..=operating_points_cnt_minus_1 {
            let idc = br.u(12)? as u16;
            let level_idx = br.u(5)? as u8;
            let tier = if level_idx > 7 { br.u(1)? as u8 } else { 0 };

            let mut decoder_model_present = false;
            if decoder_model_info_present {
                decoder_model_present = br.flag()?;
                if decoder_model_present {
                    let n = decoder_model.map_or(0, |d| d.buffer_delay_length_minus_1 as u32 + 1);
                    let _decoder_buffer_delay = br.u(n)?;
                    let _encoder_buffer_delay = br.u(n)?;
                    let _low_delay_mode_flag = br.flag()?;
                }
            }

            let mut initial_display_delay_present_for_op = false;
            let mut initial_display_delay_minus_1 = 0;
            if initial_display_delay_present {
                initial_display_delay_present_for_op = br.flag()?;
                if initial_display_delay_present_for_op {
                    initial_display_delay_minus_1 = br.u(4)? as u8;
                }
            }

            operating_points.push(OperatingPoint {
                idc,
                level_idx,
                tier,
                decoder_model_present,
                initial_display_delay_present: initial_display_delay_present_for_op,
                initial_display_delay_minus_1,
            });
        }
    }

    // choose_operating_point() selects operating point 0 for a single-layer
    // decoder; the parsed array is retained for callers that want the others.
    let frame_width_bits_minus_1 = br.u(4)? as u8;
    let frame_height_bits_minus_1 = br.u(4)? as u8;
    let max_frame_width = br.u(frame_width_bits_minus_1 as u32 + 1)? + 1;
    let max_frame_height = br.u(frame_height_bits_minus_1 as u32 + 1)? + 1;

    let frame_id_numbers_present = if reduced_still_picture_header {
        false
    } else {
        br.flag()?
    };
    let mut delta_frame_id_length_minus_2 = 0;
    let mut additional_frame_id_length_minus_1 = 0;
    if frame_id_numbers_present {
        delta_frame_id_length_minus_2 = br.u(4)? as u8;
        additional_frame_id_length_minus_1 = br.u(3)? as u8;
    }

    let use_128x128_superblock = br.flag()?;
    let enable_filter_intra = br.flag()?;
    let enable_intra_edge_filter = br.flag()?;

    let mut enable_interintra_compound = false;
    let mut enable_masked_compound = false;
    let mut enable_warped_motion = false;
    let mut enable_dual_filter = false;
    let mut enable_order_hint = false;
    let mut enable_jnt_comp = false;
    let mut enable_ref_frame_mvs = false;
    let seq_force_screen_content_tools;
    let seq_force_integer_mv;
    let mut order_hint_bits = 0u8;

    if reduced_still_picture_header {
        seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS;
        seq_force_integer_mv = SELECT_INTEGER_MV;
    } else {
        enable_interintra_compound = br.flag()?;
        enable_masked_compound = br.flag()?;
        enable_warped_motion = br.flag()?;
        enable_dual_filter = br.flag()?;
        enable_order_hint = br.flag()?;
        if enable_order_hint {
            enable_jnt_comp = br.flag()?;
            enable_ref_frame_mvs = br.flag()?;
        }

        let seq_choose_screen_content_tools = br.flag()?;
        if seq_choose_screen_content_tools {
            seq_force_screen_content_tools = SELECT_SCREEN_CONTENT_TOOLS;
        } else {
            seq_force_screen_content_tools = br.u(1)? as u8;
        }

        if seq_force_screen_content_tools > 0 {
            let seq_choose_integer_mv = br.flag()?;
            if seq_choose_integer_mv {
                seq_force_integer_mv = SELECT_INTEGER_MV;
            } else {
                seq_force_integer_mv = br.u(1)? as u8;
            }
        } else {
            seq_force_integer_mv = SELECT_INTEGER_MV;
        }

        if enable_order_hint {
            order_hint_bits = br.u(3)? as u8 + 1;
        }
    }

    let enable_superres = br.flag()?;
    let enable_cdef = br.flag()?;
    let enable_restoration = br.flag()?;

    let color = parse_color_config(&mut br, seq_profile)?;
    let film_grain_params_present = br.flag()?;

    Ok(SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        timing_info_present,
        timing,
        decoder_model_info_present,
        decoder_model,
        initial_display_delay_present,
        operating_points,
        frame_width_bits_minus_1,
        frame_height_bits_minus_1,
        max_frame_width,
        max_frame_height,
        frame_id_numbers_present,
        delta_frame_id_length_minus_2,
        additional_frame_id_length_minus_1,
        use_128x128_superblock,
        enable_filter_intra,
        enable_intra_edge_filter,
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
        enable_superres,
        enable_cdef,
        enable_restoration,
        color,
        film_grain_params_present,
    })
}

fn parse_color_config(br: &mut BitReader<'_>, seq_profile: u8) -> Result<ColorConfig> {
    let high_bitdepth = br.flag()?;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if br.flag()? {
            12
        } else {
            10
        }
    } else if seq_profile <= 2 {
        if high_bitdepth {
            10
        } else {
            8
        }
    } else {
        return Err(Error::Invalid("invalid seq_profile"));
    };

    let mono_chrome = if seq_profile == 1 { false } else { br.flag()? };
    let num_planes = if mono_chrome { 1 } else { 3 };

    let color_description_present_flag = br.flag()?;
    let (color_primaries, transfer_characteristics, matrix_coefficients) =
        if color_description_present_flag {
            (br.u(8)? as u8, br.u(8)? as u8, br.u(8)? as u8)
        } else {
            (CP_UNSPECIFIED, TC_UNSPECIFIED, MC_UNSPECIFIED)
        };

    let color_range;
    let subsampling_x;
    let subsampling_y;
    let mut chroma_sample_position = CSP_UNKNOWN;
    let separate_uv_delta_q;

    if mono_chrome {
        color_range = br.flag()?;
        subsampling_x = true;
        subsampling_y = true;
        separate_uv_delta_q = false;
    } else if color_primaries == CP_BT_709
        && transfer_characteristics == TC_SRGB
        && matrix_coefficients == MC_IDENTITY
    {
        color_range = true;
        subsampling_x = false;
        subsampling_y = false;
        separate_uv_delta_q = br.flag()?;
    } else {
        color_range = br.flag()?;
        if seq_profile == 0 {
            subsampling_x = true;
            subsampling_y = true;
        } else if seq_profile == 1 {
            subsampling_x = false;
            subsampling_y = false;
        } else if bit_depth == 12 {
            subsampling_x = br.flag()?;
            subsampling_y = if subsampling_x { br.flag()? } else { false };
        } else {
            subsampling_x = true;
            subsampling_y = false;
        }
        if subsampling_x && subsampling_y {
            chroma_sample_position = br.u(2)? as u8;
        }
        separate_uv_delta_q = br.flag()?;
    }
    // Section 6.4.2: R, G and B planes cannot be subsampled. A monochrome
    // stream has no other planes, so the value is harmless there.
    if matrix_coefficients == MC_IDENTITY && (subsampling_x || subsampling_y) && !mono_chrome {
        return Err(Error::Invalid("identity matrix coefficients with subsampled chroma"));
    }

    Ok(ColorConfig {
        bit_depth,
        mono_chrome,
        num_planes,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        color_range,
        subsampling_x,
        subsampling_y,
        chroma_sample_position,
        separate_uv_delta_q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// color_config() of an 8-bit stream with a colour description.
    fn color_config(profile: u8, mono: bool, description: [u8; 3]) -> Result<ColorConfig> {
        let mut bits = vec![false];
        if profile != 1 {
            bits.push(mono);
        }
        bits.push(true);
        for value in description {
            bits.extend((0..8).rev().map(|i| value >> i & 1 != 0));
        }
        bits.resize(64, false);
        let bytes: Vec<u8> = bits
            .chunks(8)
            .map(|byte| byte.iter().fold(0, |v, &bit| v << 1 | bit as u8))
            .collect();
        parse_color_config(&mut BitReader::new(&bytes), profile)
    }

    #[test]
    fn identity_matrix_needs_full_resolution_chroma() {
        const BT_601: u8 = 6;
        let color = |matrix| [CP_BT_709, BT_601, matrix];
        assert!(color_config(0, false, color(MC_IDENTITY)).is_err());
        assert!(color_config(2, false, color(MC_IDENTITY)).is_err());
        assert!(color_config(0, false, color(BT_601)).is_ok());
        let rgb = color_config(1, false, color(MC_IDENTITY)).unwrap();
        assert!(!rgb.subsampling_x && !rgb.subsampling_y);
        // sRGB is 4:4:4 whatever the profile.
        let srgb = color_config(0, false, [CP_BT_709, TC_SRGB, MC_IDENTITY]).unwrap();
        assert!(!srgb.subsampling_x);
        // There is no chroma to subsample in a monochrome stream.
        assert!(color_config(0, true, color(MC_IDENTITY)).is_ok());
    }

    #[test]
    fn parses_the_generated_64x64_sequence_header() {
        // Sequence header payload from a libaom 64x64 8-bit 4:2:0 stream.
        let payload = [
            0x00, 0x00, 0x00, 0x02, 0xaf, 0xff, 0x9b, 0x5f, 0x20, 0x08,
        ];
        let seq = parse_sequence_header(&payload).unwrap();
        assert_eq!(seq.seq_profile, 0);
        assert!(!seq.reduced_still_picture_header);
        assert_eq!(seq.max_frame_width, 64);
        assert_eq!(seq.max_frame_height, 64);
        assert_eq!(seq.color.bit_depth, 8);
        assert_eq!(seq.color.num_planes, 3);
        assert!(seq.color.subsampling_x && seq.color.subsampling_y);
        assert_eq!(seq.sb_size(), 64);
    }
}
