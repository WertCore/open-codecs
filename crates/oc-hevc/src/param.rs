//! HEVC parameter sets: VPS, SPS, PPS, profile_tier_level and VUI.

use crate::bitreader::{ebsp_to_rbsp, BitReader};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileTierLevel {
    pub profile_space: u8,
    pub tier_flag: bool,
    pub profile_idc: u8,
    pub compatibility_flags: u32,
    pub constraint_flags: [u8; 6],
    pub level_idc: u8,
    pub progressive_source: bool,
    pub interlaced_source: bool,
    pub non_packed: bool,
    pub frame_only: bool,
}

impl ProfileTierLevel {
    pub fn parse(r: &mut BitReader, max_sub_layers_minus1: u8) -> Result<Self> {
        let profile_space = r.u(2)? as u8;
        let tier_flag = r.flag()?;
        let profile_idc = r.u(5)? as u8;
        let compatibility_flags = r.u(32)?;
        let mut constraint_flags = [0u8; 6];
        for slot in constraint_flags.iter_mut() {
            *slot = r.u(8)? as u8;
        }
        let level_idc = r.u(8)? as u8;
        let progressive_source = (constraint_flags[0] & 0x80) != 0;
        let interlaced_source = (constraint_flags[0] & 0x40) != 0;
        let non_packed = (constraint_flags[0] & 0x20) != 0;
        let frame_only = (constraint_flags[0] & 0x10) != 0;

        let mut profile_present = [false; 8];
        let mut level_present = [false; 8];
        for slot in profile_present.iter_mut().take(max_sub_layers_minus1 as usize) {
            *slot = r.flag()?;
        }
        for slot in level_present.iter_mut().take(max_sub_layers_minus1 as usize) {
            *slot = r.flag()?;
        }
        if max_sub_layers_minus1 > 0 {
            for _ in max_sub_layers_minus1..8 {
                r.u(2)?;
            }
        }
        for i in 0..max_sub_layers_minus1 as usize {
            if profile_present[i] {
                r.skip(88)?;
            }
            if level_present[i] {
                r.u(8)?;
            }
        }

        Ok(ProfileTierLevel {
            profile_space,
            tier_flag,
            profile_idc,
            compatibility_flags,
            constraint_flags,
            level_idc,
            progressive_source,
            interlaced_source,
            non_packed,
            frame_only,
        })
    }

    pub fn profile_name(&self) -> &'static str {
        crate::Profile::from_idc(self.profile_idc).name()
    }

    pub fn level(&self) -> f32 {
        self.level_idc as f32 / 30.0
    }

    pub fn tier_name(&self) -> &'static str {
        if self.tier_flag {
            "High"
        } else {
            "Main"
        }
    }

    /// RFC 6381 codec string component for this profile-tier-level, eg 2.4.L153.
    pub fn codec_string_part(&self) -> String {
        let space = match self.profile_space {
            1 => "A",
            2 => "B",
            3 => "C",
            _ => "",
        };
        let mut compat = self.compatibility_flags;
        let bytes = [
            (compat >> 24) as u8,
            (compat >> 16) as u8,
            (compat >> 8) as u8,
            compat as u8,
        ];
        while compat != 0 && bytes[3 - (compat.trailing_zeros() as usize / 8)] == 0 {
            compat >>= 8;
        }
        let tier = if self.tier_flag { "H" } else { "L" };
        let compat_str = if compat == 0 {
            String::from("0")
        } else {
            let mut s = String::new();
            let mut started = false;
            for b in bytes.iter() {
                if *b == 0 && !started {
                    continue;
                }
                started = true;
                s.push_str(&format!("{:X}", b));
            }
            if s.is_empty() {
                s.push('0');
            }
            s
        };
        format!(
            "{}{}.{}.{}{}",
            space, self.profile_idc, compat_str, tier, self.level_idc
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct Vps {
    pub id: u32,
    pub base_layer_internal: bool,
    pub base_layer_available: bool,
    pub max_layers_minus1: u8,
    pub max_sub_layers_minus1: u8,
    pub temporal_id_nesting: bool,
    pub profile_tier_level: ProfileTierLevel,
    pub max_dec_pic_buffering: Vec<u32>,
    pub max_num_reorder: Vec<u32>,
    pub max_latency: Vec<u32>,
    pub num_layer_sets_minus1: u32,
    pub timing_info: Option<(u32, u32, bool, u32)>,
}

impl Vps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        let rbsp = ebsp_to_rbsp(nal);
        let mut r = BitReader::new(&rbsp);
        r.skip(16)?;
        Self::parse_body(&mut r)
    }

    pub fn parse_body(r: &mut BitReader) -> Result<Self> {
        let mut vps = Vps::default();
        vps.id = r.u(4)?;
        vps.base_layer_internal = r.flag()?;
        vps.base_layer_available = r.flag()?;
        vps.max_layers_minus1 = r.u(6)? as u8;
        vps.max_sub_layers_minus1 = r.u(3)? as u8;
        vps.temporal_id_nesting = r.flag()?;
        r.skip(16)?;
        vps.profile_tier_level =
            ProfileTierLevel::parse(r, vps.max_sub_layers_minus1)?;

        let present = r.flag()?;
        if present {
            for _ in 0..=vps.max_sub_layers_minus1 as usize {
                let buffering = r.ue()?.saturating_add(1);
                let reorder = r.ue()?;
                let latency = r.ue()?;
                vps.max_dec_pic_buffering.push(buffering);
                vps.max_num_reorder.push(reorder);
                vps.max_latency.push(latency);
            }
        } else {
            // Only the highest sub-layer's values are present; lower
            // layers infer the same values (7.3.2.1).
            let buffering = r.ue()?.saturating_add(1);
            let reorder = r.ue()?;
            let latency = r.ue()?;
            for _ in 0..=vps.max_sub_layers_minus1 as usize {
                vps.max_dec_pic_buffering.push(buffering);
                vps.max_num_reorder.push(reorder);
                vps.max_latency.push(latency);
            }
        }

        let _ = vps.try_parse_tail(r);
        Ok(vps)
    }

    fn try_parse_tail(&mut self, r: &mut BitReader) -> Result<()> {
        let max_layer_id = r.u(6)?;
        self.num_layer_sets_minus1 = r.ue()?;
        if self.num_layer_sets_minus1 > 1024 {
            return Err(Error::InvalidParameterSet("too many layer sets"));
        }
        for _ in 1..=self.num_layer_sets_minus1 {
            for _ in 0..=max_layer_id {
                r.bit()?;
            }
        }
        if r.flag()? {
            let units = r.u(32)?;
            let scale = r.u(32)?;
            let poc_proportional = r.flag()?;
            #[allow(unused_assignments)]
            let mut num_hrd = 0;
            if poc_proportional {
                r.ue()?;
            }
            num_hrd = r.ue()?;
            self.timing_info = Some((units, scale, poc_proportional, num_hrd));
            if num_hrd > 1024 {
                return Err(Error::InvalidParameterSet("too many hrd params"));
            }
            for _ in 0..num_hrd {
                r.ue()?;
                let cprms_present = if r.bits_left() > 0 { r.flag()? } else { false };
                if cprms_present {
                    parse_common_hrd(r, self.max_sub_layers_minus1)?;
                }
            }
        }
        Ok(())
    }
}

fn parse_sub_layer_hrd(r: &mut BitReader, cpb_cnt_minus1: u32) -> Result<()> {
    for _ in 0..=cpb_cnt_minus1 {
        r.ue()?;
        r.ue()?;
        r.ue()?;
        r.ue()?;
        r.bit()?;
    }
    r.u(4)?;
    r.u(4)?;
    r.u(5)?;
    r.u(5)?;
    r.u(5)?;
    Ok(())
}

#[allow(unused_assignments)]
fn parse_common_hrd(r: &mut BitReader, max_sub_layers_minus1: u8) -> Result<()> {
    let nal_present = r.flag()?;
    let vcl_present = r.flag()?;
    #[allow(unused_assignments, unused_mut)]
    let mut sub_pic = false;
    if nal_present || vcl_present {
        r.u(4)?;
        r.u(4)?;
        if sub_pic {
            r.u(4)?;
        }
        r.u(5)?;
        r.u(5)?;
        r.u(5)?;
    }
    let mut fixed_general = [false; 8];
    for i in 0..=max_sub_layers_minus1 as usize {
        fixed_general[i] = r.flag()?;
        let mut fixed_within = fixed_general[i];
        if !fixed_general[i] {
            fixed_within = r.flag()?;
        }
        let mut low_delay = false;
        if fixed_within {
            r.ue()?;
        } else {
            low_delay = r.flag()?;
        }
        let mut cpb_cnt = 0u32;
        if !low_delay {
            cpb_cnt = r.ue()?;
            if cpb_cnt > 32 {
                return Err(Error::InvalidParameterSet("cpb_cnt too large"));
            }
        }
        if nal_present {
            parse_sub_layer_hrd(r, cpb_cnt)?;
        }
        if vcl_present {
            parse_sub_layer_hrd(r, cpb_cnt)?;
        }
    }
    Ok(())
}

fn parse_hrd(r: &mut BitReader, max_sub_layers_minus1: u8) -> Result<()> {
    let nal_present = r.flag()?;
    let vcl_present = r.flag()?;
    #[allow(unused_assignments, unused_mut)]
    let mut sub_pic = false;
    if nal_present || vcl_present {
        r.u(4)?;
        r.u(4)?;
        sub_pic = r.flag()?;
        if sub_pic {
            r.u(8)?;
            r.u(5)?;
            r.bit()?;
            r.u(5)?;
            r.u(4)?;
        }
        r.u(5)?;
        r.u(5)?;
        r.u(5)?;
    }
    let mut fixed_general = [false; 8];
    for i in 0..=max_sub_layers_minus1 as usize {
        fixed_general[i] = r.flag()?;
        let mut fixed_within = fixed_general[i];
        if !fixed_general[i] {
            fixed_within = r.flag()?;
        }
        let mut low_delay = false;
        if fixed_within {
            r.ue()?;
        } else {
            low_delay = r.flag()?;
        }
        let mut cpb_cnt = 0u32;
        if !low_delay {
            cpb_cnt = r.ue()?;
            if cpb_cnt > 32 {
                return Err(Error::InvalidParameterSet("cpb_cnt too large"));
            }
        }
        if nal_present {
            parse_sub_layer_hrd(r, cpb_cnt)?;
        }
        if vcl_present {
            parse_sub_layer_hrd(r, cpb_cnt)?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct BitstreamRestriction {
    pub tiles_fixed_structure: bool,
    pub motion_vectors_over_pic_boundaries: bool,
    pub restricted_ref_pic_lists: bool,
    pub min_spatial_segmentation_idc: u32,
    pub max_bytes_per_pic_denom: u32,
    pub max_bits_per_min_cu_denom: u32,
    pub log2_max_mv_length_horizontal: u32,
    pub log2_max_mv_length_vertical: u32,
}

#[derive(Debug, Clone, Default)]
pub struct Vui {
    pub aspect_ratio_idc: Option<u8>,
    pub sar: Option<(u16, u16)>,
    pub overscan: Option<bool>,
    pub video_full_range: bool,
    pub colour_primaries: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub matrix_coeffs: Option<u8>,
    pub chroma_sample_loc_type: Option<u32>,
    pub neutral_chroma_indication: Option<bool>,
    pub field_seq: Option<bool>,
    pub frame_field_info_present: Option<bool>,
    pub default_display_window: Option<(u32, u32, u32, u32)>,
    pub timing: Option<(u32, u32, bool)>,
    pub hrd_present: bool,
    pub bitstream_restriction: Option<BitstreamRestriction>,
}

impl Vui {
    pub fn parse(r: &mut BitReader, max_sub_layers_minus1: u8) -> Result<Vui> {
        let mut vui = Vui::default();
        if r.flag()? {
            let idc = r.u(8)? as u8;
            vui.aspect_ratio_idc = Some(idc);
            if idc == 255 {
                vui.sar = Some((r.u(16)? as u16, r.u(16)? as u16));
            }
        }
        if r.flag()? {
            vui.overscan = Some(r.flag()?);
        }
        if r.flag()? {
            r.u(3)?;
            vui.video_full_range = r.flag()?;
            if r.flag()? {
                vui.colour_primaries = Some(r.u(8)? as u8);
                vui.transfer_characteristics = Some(r.u(8)? as u8);
                vui.matrix_coeffs = Some(r.u(8)? as u8);
            }
        }
        if r.flag()? {
            let top = r.ue()?;
            let bottom = r.ue()?;
            vui.chroma_sample_loc_type = Some(top);
            let _ = bottom;
        }
        if r.flag()? {
            vui.neutral_chroma_indication = Some(r.flag()?);
        }
        if r.flag()? {
            vui.field_seq = Some(r.flag()?);
        }
        if r.flag()? {
            vui.frame_field_info_present = Some(r.flag()?);
        }
        if r.flag()? {
            let l = r.ue()?;
            let rr = r.ue()?;
            let t = r.ue()?;
            let b = r.ue()?;
            vui.default_display_window = Some((l, rr, t, b));
        }
        if r.flag()? {
            let units = r.u(32)?;
            let scale = r.u(32)?;
            let proportional = r.flag()?;
            vui.timing = Some((units, scale, proportional));
        }
        if r.flag()? {
            vui.hrd_present = true;
            parse_hrd(r, max_sub_layers_minus1)?;
        }
        if r.flag()? {
            let mut bsr = BitstreamRestriction::default();
            bsr.tiles_fixed_structure = r.flag()?;
            bsr.motion_vectors_over_pic_boundaries = r.flag()?;
            bsr.restricted_ref_pic_lists = r.flag()?;
            bsr.min_spatial_segmentation_idc = r.ue()?;
            bsr.max_bytes_per_pic_denom = r.ue()?;
            bsr.max_bits_per_min_cu_denom = r.ue()?;
            bsr.log2_max_mv_length_horizontal = r.ue()?;
            bsr.log2_max_mv_length_vertical = r.ue()?;
            vui.bitstream_restriction = Some(bsr);
        }
        Ok(vui)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShortTermRps {
    pub num_negative_pics: u32,
    pub num_positive_pics: u32,
    pub delta_poc_s0: Vec<i32>,
    pub delta_poc_s1: Vec<i32>,
    pub used_s0: Vec<bool>,
    pub used_s1: Vec<bool>,
}

impl ShortTermRps {
    pub fn num_delta_pocs(&self) -> u32 {
        self.num_negative_pics + self.num_positive_pics
    }
}

pub fn parse_st_ref_pic_set(
    r: &mut BitReader,
    idx: usize,
    num_sets: u32,
    max_poc_lsb_bits: u32,
    sets: &[ShortTermRps],
) -> Result<ShortTermRps> {
    let mut rps = ShortTermRps::default();
    // H.265 7.3.7: the prediction flag is never present in the first set.
    let inter_pred = idx != 0 && r.flag()?;
    if inter_pred {
        // Only the set coded in the slice header (index num_short_term_ref_pic_sets)
        // can name the set it predicts from; the others always use the previous one.
        let delta_idx = if idx == num_sets as usize {
            r.ue()?.saturating_add(1)
        } else {
            1
        };
        let delta_rps_sign = r.flag()?;
        let abs_delta_rps_minus1 = r.ue()?;
        if abs_delta_rps_minus1 > 32767 {
            return Err(Error::InvalidParameterSet("bad abs_delta_rps_minus1"));
        }
        let abs_delta_rps = abs_delta_rps_minus1.saturating_add(1) as i32;
        let delta_rps = if delta_rps_sign { -abs_delta_rps } else { abs_delta_rps };
        let ref_idx = idx
            .checked_sub(delta_idx as usize)
            .ok_or(Error::InvalidParameterSet("bad rps delta"))?;
        let reference = sets
            .get(ref_idx)
            .ok_or(Error::InvalidParameterSet("bad rps reference"))?
            .clone();

        // H.265 7.3.7: one used_by_curr_pic_flag per delta POC of the reference
        // set plus one for the current picture. When the flag is 0 a following
        // use_delta_flag decides whether the entry survives the prediction.
        let n = reference.num_delta_pocs() as usize;
        let mut used = vec![false; n + 1];
        let mut keep = vec![false; n + 1];
        for j in 0..=n {
            used[j] = r.flag()?;
            keep[j] = if used[j] { true } else { r.flag()? };
        }
        let num_neg = reference.num_negative_pics as usize;
        // Lists hold distances relative to the current picture, so prediction
        // shifts every inherited entry by DeltaRPS (H.265 7-59 and 7-60).
        // `delta_poc_s0` and `delta_poc_s1` store unsigned magnitudes, so the
        // earlier side is negated before the shift.
        let s0 = &reference.delta_poc_s0;
        let s1 = &reference.delta_poc_s1;
        // List 0 holds the earlier pictures, ordered from the current one
        // outwards; list 1 the later ones in the same order.
        let mut new_s0: Vec<i32> = Vec::new();
        let mut new_used0: Vec<bool> = Vec::new();
        // Later side of the reference set first, from far to near, then the
        // picture at POC 0, then the earlier side from near to far.
        for j in (0..s1.len()).rev() {
            let d = s1[j] + delta_rps;
            if d < 0 && keep[num_neg + j] {
                new_s0.push(-d);
                new_used0.push(used[num_neg + j]);
            }
        }
        if delta_rps < 0 && keep[n] {
            new_s0.push(-delta_rps);
            new_used0.push(used[n]);
        }
        for j in 0..s0.len() {
            let d = -s0[j] + delta_rps;
            if d < 0 && keep[j] {
                new_s0.push(-d);
                new_used0.push(used[j]);
            }
        }
        let mut new_s1: Vec<i32> = Vec::new();
        let mut new_used1: Vec<bool> = Vec::new();
        for j in (0..s0.len()).rev() {
            let d = -s0[j] + delta_rps;
            if d > 0 && keep[j] {
                new_s1.push(d);
                new_used1.push(used[j]);
            }
        }
        if delta_rps > 0 && keep[n] {
            new_s1.push(delta_rps);
            new_used1.push(used[n]);
        }
        for j in 0..s1.len() {
            let d = s1[j] + delta_rps;
            if d > 0 && keep[num_neg + j] {
                new_s1.push(d);
                new_used1.push(used[num_neg + j]);
            }
        }
        rps.delta_poc_s0 = new_s0;
        rps.used_s0 = new_used0;
        rps.delta_poc_s1 = new_s1;
        rps.used_s1 = new_used1;
        rps.num_negative_pics = rps.delta_poc_s0.len() as u32;
        rps.num_positive_pics = rps.delta_poc_s1.len() as u32;
    } else {
        let num_negative = r.ue()?;
        let num_positive = r.ue()?;
        if num_negative > 16 || num_positive > 16 {
            return Err(Error::InvalidParameterSet("too many short term ref pics"));
        }
        rps.num_negative_pics = num_negative;
        rps.num_positive_pics = num_positive;
        let mut last = 0i32;
        for _ in 0..num_negative {
            let delta = r.ue()?.saturating_add(1) as i32;
            last -= delta;
            rps.delta_poc_s0.push(-last);
            rps.used_s0.push(r.flag()?);
        }
        let mut last_pos = 0i32;
        for _ in 0..num_positive {
            let delta = r.ue()?.saturating_add(1) as i32;
            last_pos += delta;
            rps.delta_poc_s1.push(last_pos);
            rps.used_s1.push(r.flag()?);
        }
    }
    let _ = max_poc_lsb_bits;
    Ok(rps)
}

/// Neutral 4x4 scaling list (H.265 7.4.5).
const DEFAULT_4X4: [u8; 16] = [16; 16];

/// Default 8x8 intra scaling list (H.265 table 7-7).
const DEFAULT_8X8_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19,
    20, 21, 20, 19, 21, 24, 22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35,
    35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];

/// Default 8x8 inter scaling list (H.265 table 7-7).
const DEFAULT_8X8_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20,
    20, 20, 20, 20, 20, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28,
    28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

/// Quantisation scaling factors (H.265 7.4.5).
///
/// Up-right diagonal scan of a whole n x n block, as clause 7.4.5 uses it to
/// turn a transmitted scaling list into a matrix.
fn diagonal_scan(n: usize) -> Vec<(u8, u8)> {
    let mut out = Vec::with_capacity(n * n);
    for d in 0..2 * n - 1 {
        let lo = d.saturating_sub(n - 1);
        let hi = d.min(n - 1);
        for x in lo..=hi {
            out.push((x as u8, (d - x) as u8));
        }
    }
    out
}

/// A transmitted list is a 4x4 or 8x8 array in diagonal scan order, so the
/// 16x16 and 32x32 factors are upsampled from it; for those two sizes the DC
/// coefficient travels separately. `factors[size_id][matrix_id]` holds the
/// derived matrix in raster order, with side length `4 << size_id`.
#[derive(Clone)]
pub struct ScalingList {
    factors: [[Box<[u8]>; 6]; 4],
}

impl Default for ScalingList {
    fn default() -> Self {
    Self::flat()
    }
}

impl std::fmt::Debug for ScalingList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str("ScalingList")
    }
}

impl ScalingList {
    /// No scaling at all: every factor is 16, which reproduces a flat dequant.
    pub fn flat() -> Self {
    Self::from_raw(&[[[16u8; 64]; 6]; 4], &[[16u8; 6]; 4])
    }

    /// The default lists of clause 7.4.5. The 16x16 and 32x32 lists are the
    /// 8x8 ones upsampled, so one 8x8 table drives every size.
    pub fn default_lists() -> Self {
    let mut raw = [[[16u8; 64]; 6]; 4];
    for m in 0..6 {
    raw[1][m] = if m < 3 {
    DEFAULT_8X8_INTRA
    } else {
    DEFAULT_8X8_INTER
    };
    raw[2][m] = raw[1][m];
    raw[3][m] = raw[1][m];
    }
    Self::from_raw(&raw, &[[16u8; 6]; 4])
    }

    /// Parses scaling_list_data() as defined by clause 7.3.4.
    pub fn parse(r: &mut BitReader) -> Result<Self> {
    let mut raw = [[[16u8; 64]; 6]; 4];
    let mut dc = [[16u8; 6]; 4];
    for size_id in 0..4usize {
    // Only two lists are transmitted for 32x32 blocks.
    let step = if size_id == 3 { 3 } else { 1 };
    let mut matrix_id = 0usize;
    while matrix_id < 6 {
    if r.flag()? {
    let coef_num = if size_id == 0 { 16 } else { 64 };
    let mut next = 8i32;
    if size_id > 1 {
    let v = r.se()? + 8;
    if !(1..=255).contains(&v) {
    return Err(Error::InvalidParameterSet("scaling list DC coefficient"));
    }
    next = v;
    dc[size_id][matrix_id] = v as u8;
    }
    for i in 0..coef_num {
    let delta = r.se()?;
    if !(-128..=127).contains(&delta) {
    return Err(Error::InvalidParameterSet("scaling list delta"));
    }
    next = (next + delta + 256) % 256;
    raw[size_id][matrix_id][i] = next as u8;
    }
    } else {
    let delta = r.ue()? as usize;
    let delta = if size_id == 3 { delta * 3 } else { delta };
    if delta > matrix_id {
    return Err(Error::InvalidParameterSet("scaling list prediction"));
    }
    if delta == 0 {
    // Predicted from the default list of this size.
    let src: &[u8] = if size_id == 0 {
    &DEFAULT_4X4
    } else if matrix_id < 3 {
    &DEFAULT_8X8_INTRA
    } else {
    &DEFAULT_8X8_INTER
    };
    raw[size_id][matrix_id][..src.len()].copy_from_slice(src);
    dc[size_id][matrix_id] = 16;
    } else {
    raw[size_id][matrix_id] = raw[size_id][matrix_id - delta];
    dc[size_id][matrix_id] = dc[size_id][matrix_id - delta];
    }
    }
    matrix_id += step;
    }
    }
    Ok(Self::from_raw(&raw, &dc))
    }

    /// The matrix used by a transform block of `size_id` and `matrix_id`.
    pub fn matrix(&self, size_id: usize, matrix_id: usize) -> &[u8] {
    let side = 4usize << size_id;
    &self.factors[size_id][matrix_id][..side * side]
    }

    fn from_raw(raw: &[[[u8; 64]; 6]; 4], dc: &[[u8; 6]; 4]) -> Self {
    let mut factors: [[Box<[u8]>; 6]; 4] =
    std::array::from_fn(|_| std::array::from_fn(|_| vec![16u8; 1024].into_boxed_slice()));
    for size_id in 0..4usize {
    let side = 4usize << size_id;
    for matrix_id in 0..6usize {
    let mut f = vec![0u8; side * side];
    match size_id {
    0 | 1 => {
    // The list is transmitted in diagonal scan order.
    for (i, &(x, y)) in diagonal_scan(side).iter().enumerate() {
    f[y as usize * side + x as usize] = raw[size_id][matrix_id][i];
    }
    }
    _ => {
    // 16x16 and 32x32 lists are an 8x8 grid of factors, each
    // covering a 2x2 or 4x4 block of the transform.
    let sub = 1usize << (size_id - 1);
    for (i, &(x, y)) in diagonal_scan(8).iter().enumerate() {
    let (bx, by) = (sub * x as usize, sub * y as usize);
    for dy in 0..sub {
    for dx in 0..sub {
    f[(by + dy) * side + bx + dx] = raw[size_id][matrix_id][i];
    }
    }
    }
    f[0] = dc[size_id][matrix_id];
    }
    }
    factors[size_id][matrix_id] = f.into_boxed_slice();
    }
    if size_id == 3 {
    // No 32x32 chroma list is transmitted. These matrices, which only
    // 4:4:4 uses, repeat the 16x16 chroma list and its DC (7.4.5).
    for m in [1usize, 2, 4, 5] {
    for (i, &(x, y)) in diagonal_scan(8).iter().enumerate() {
    for dy in 0..4 {
    let row = (4 * y as usize + dy) * 32 + 4 * x as usize;
    factors[3][m][row..row + 4].fill(raw[2][m][i]);
    }
    }
    factors[3][m][0] = dc[2][m];
    }
    }
    }
    Self { factors }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Sps {
    pub id: u32,
    pub vps_id: u32,
    pub max_sub_layers_minus1: u8,
    pub temporal_id_nesting: bool,
    pub profile_tier_level: ProfileTierLevel,
    pub chroma_format_idc: u32,
    pub separate_colour_plane: bool,
    pub width: u32,
    pub height: u32,
    pub conf_win: Option<(u32, u32, u32, u32)>,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub log2_max_poc_lsb: u32,
    pub max_dec_pic_buffering: Vec<u32>,
    pub max_num_reorder: Vec<u32>,
    // Range extension tools (7.4.3.2.2).
    pub transform_skip_rotation: bool,
    pub transform_skip_context: bool,
    pub implicit_rdpcm: bool,
    pub explicit_rdpcm: bool,
    pub extended_precision: bool,
    pub intra_smoothing_disabled: bool,
    pub high_precision_offsets: bool,
    pub persistent_rice: bool,
    pub cabac_bypass_alignment: bool,
    /// `sps_max_latency_increase_plus1`; zero means no limit.
    pub max_latency_plus1: Vec<u32>,
    pub log2_min_cb: u32,
    pub log2_diff_max_min_cb: u32,
    pub log2_ctb: u32,
    pub log2_min_tb: u32,
    pub log2_diff_max_min_tb: u32,
    pub max_transform_hierarchy_depth_inter: u32,
    pub max_transform_hierarchy_depth_intra: u32,
    pub scaling_list_enabled: bool,
    /// Bit offset of scaling_list_enabled_flag in the SPS RBSP.
    pub scaling_list_bit_pos: usize,
    /// Derived factors; flat when scaling lists are disabled.
    pub scaling_list: ScalingList,
    pub amp_enabled: bool,
    pub sao_enabled: bool,
    pub pcm_enabled: bool,
    pub pcm_bit_depth_luma: u32,
    pub pcm_bit_depth_chroma: u32,
    pub log2_min_pcm_cb: u32,
    pub log2_diff_max_min_pcm_cb: u32,
    pub pcm_loop_filter_disabled: bool,
    pub num_short_term_ref_pic_sets: u32,
    pub st_rps: Vec<ShortTermRps>,
    pub long_term_ref_pics_present: bool,
    pub num_long_term_ref_pics_sps: u32,
    pub lt_ref_pic_poc_lsb: Vec<u32>,
    pub lt_ref_pic_used: Vec<bool>,
    pub temporal_mvp_enabled: bool,
    pub strong_intra_smoothing: bool,
    pub vui: Option<Vui>,
}

impl Sps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        let rbsp = ebsp_to_rbsp(nal);
        let mut r = BitReader::new(&rbsp);
        r.skip(16)?;
        Self::parse_body(&mut r)
    }

    pub fn parse_body(r: &mut BitReader) -> Result<Self> {
        let mut sps = Sps::default();
        sps.vps_id = r.u(4)?;
        sps.max_sub_layers_minus1 = r.u(3)? as u8;
        if sps.max_sub_layers_minus1 > 6 {
            return Err(Error::InvalidParameterSet("invalid sub-layer count"));
        }
        sps.temporal_id_nesting = r.flag()?;
        sps.profile_tier_level = ProfileTierLevel::parse(r, sps.max_sub_layers_minus1)?;
        sps.id = r.ue()?;
        sps.chroma_format_idc = r.ue()?;
        if sps.chroma_format_idc == 3 {
            sps.separate_colour_plane = r.flag()?;
        }
        sps.width = r.ue()?;
        sps.height = r.ue()?;
        if r.flag()? {
            let l = r.ue()?;
            let rr = r.ue()?;
            let t = r.ue()?;
            let b = r.ue()?;
            sps.conf_win = Some((l, rr, t, b));
            let (sub_w, sub_h) = match sps.chroma_format_idc {
                1 => (2, 2),
                2 => (2, 1),
                _ => (1, 1),
            };
            let inside = |a: u32, b: u32, unit: u64, size: u32| {
                unit * (a as u64 + b as u64) < size as u64
            };
            if !inside(l, rr, sub_w, sps.width) || !inside(t, b, sub_h, sps.height) {
                return Err(Error::InvalidParameterSet("conformance window exceeds the picture"));
            }
        }
        sps.bit_depth_luma = r.ue()?.saturating_add(8);
        sps.bit_depth_chroma = r.ue()?.saturating_add(8);
        sps.log2_max_poc_lsb = r.ue()?.saturating_add(4);

        let ordering_present = r.flag()?;
        if ordering_present {
            for _ in 0..=sps.max_sub_layers_minus1 as usize {
                sps.max_dec_pic_buffering.push(r.ue()?.saturating_add(1));
                sps.max_num_reorder.push(r.ue()?);
                sps.max_latency_plus1.push(r.ue()?);
            }
        } else {
            // Only the highest sub-layer's values are present; lower
            // layers infer the same values (7.3.3.1).
            let buffering = r.ue()?.saturating_add(1);
            let reorder = r.ue()?;
            let latency = r.ue()?;
            for _ in 0..=sps.max_sub_layers_minus1 as usize {
                sps.max_dec_pic_buffering.push(buffering);
                sps.max_num_reorder.push(reorder);
                sps.max_latency_plus1.push(latency);
            }
        }

        sps.log2_min_cb = r.ue()?.saturating_add(3);
        sps.log2_diff_max_min_cb = r.ue()?;
        sps.log2_ctb = sps.log2_min_cb + sps.log2_diff_max_min_cb;
        sps.log2_min_tb = r.ue()?.saturating_add(2);
        sps.log2_diff_max_min_tb = r.ue()?;
        sps.max_transform_hierarchy_depth_inter = r.ue()?;
        sps.max_transform_hierarchy_depth_intra = r.ue()?;

        sps.scaling_list_bit_pos = r.bit_pos();
        sps.scaling_list_enabled = r.flag()?;
        if sps.scaling_list_enabled {
            sps.scaling_list = if r.flag()? {
                ScalingList::parse(r)?
            } else {
                ScalingList::default_lists()
            };
        } else {
            sps.scaling_list = ScalingList::flat();
        }
        sps.amp_enabled = r.flag()?;
        sps.sao_enabled = r.flag()?;
        sps.pcm_enabled = r.flag()?;
        if sps.pcm_enabled {
            sps.pcm_bit_depth_luma = r.u(4)?.saturating_add(1);
            sps.pcm_bit_depth_chroma = r.u(4)?.saturating_add(1);
            sps.log2_min_pcm_cb = r.ue()?.saturating_add(3);
            sps.log2_diff_max_min_pcm_cb = r.ue()?;
            sps.pcm_loop_filter_disabled = r.flag()?;
        }

        sps.num_short_term_ref_pic_sets = r.ue()?;
        if sps.num_short_term_ref_pic_sets > 64 {
            return Err(Error::InvalidParameterSet("too many short term rps"));
        }
        for i in 0..sps.num_short_term_ref_pic_sets as usize {
            let rps = parse_st_ref_pic_set(
                r,
                i,
                sps.num_short_term_ref_pic_sets,
                sps.log2_max_poc_lsb,
                &sps.st_rps,
            )?;
            sps.st_rps.push(rps);
        }
        sps.long_term_ref_pics_present = r.flag()?;
        if sps.long_term_ref_pics_present {
            sps.num_long_term_ref_pics_sps = r.ue()?;
            if sps.num_long_term_ref_pics_sps > 32 {
                return Err(Error::InvalidParameterSet("too many long term pictures"));
            }
            for _ in 0..sps.num_long_term_ref_pics_sps {
                sps.lt_ref_pic_poc_lsb
                    .push(r.u(sps.log2_max_poc_lsb)?);
                sps.lt_ref_pic_used.push(r.flag()?);
            }
        }
        sps.temporal_mvp_enabled = r.flag()?;
        sps.strong_intra_smoothing = r.flag()?;

        sps.validate()?;
        if r.flag()? {
            match Vui::parse(r, sps.max_sub_layers_minus1) {
                Ok(vui) => sps.vui = Some(vui),
                // Where the VUI ends is unknown, and so is what follows it.
                Err(_) => return Ok(sps),
            }
        }
        sps.parse_extension(r)?;
        Ok(sps)
    }

    /// Checks the ranges of 7.4.3.2.1 that decoding relies on: every size and
    /// shift derived from the SPS is in bounds once this returns.
    fn validate(&self) -> Result<()> {
        let check = |ok: bool, what: &'static str| {
            if ok { Ok(()) } else { Err(Error::InvalidParameterSet(what)) }
        };
        check(self.id < 16, "SPS id")?;
        check(self.chroma_format_idc <= 3, "chroma_format_idc")?;
        if self.bit_depth_luma > 12 || self.bit_depth_chroma > 12 {
            return Err(Error::Unsupported("more than 12 bits per sample"));
        }
        check(self.log2_max_poc_lsb <= 16, "log2_max_pic_order_cnt_lsb")?;
        let log2_max_tb = self.log2_min_tb.saturating_add(self.log2_diff_max_min_tb);
        check(self.log2_diff_max_min_cb <= 3, "coding block sizes")?;
        check((4..=6).contains(&self.log2_ctb), "coding tree block size")?;
        check(self.log2_min_tb < self.log2_min_cb, "transform block sizes")?;
        check(log2_max_tb <= self.log2_ctb.min(5), "transform block sizes")?;
        let max_depth = self.log2_ctb - self.log2_min_tb;
        check(self.max_transform_hierarchy_depth_inter <= max_depth, "transform depth")?;
        check(self.max_transform_hierarchy_depth_intra <= max_depth, "transform depth")?;
        // Level 6.2 allows 35,651,584 luma samples and level 7.2 four times
        // that; a side is at most sqrt(8 * MaxLumaPs) (A.4.1).
        let sides = [self.width, self.height];
        let min_cb = self.min_cb_size();
        check(sides.iter().all(|&n| n > 0 && n % min_cb == 0), "picture size")?;
        check(sides.iter().all(|&n| n <= 33_776), "picture size exceeds every level")?;
        let samples = self.width as u64 * self.height as u64;
        check(samples <= 142_606_336, "picture size exceeds every level")?;
        if self.pcm_enabled {
            check(self.pcm_bit_depth_luma <= self.bit_depth_luma, "PCM bit depth")?;
            check(self.pcm_bit_depth_chroma <= self.bit_depth_chroma, "PCM bit depth")?;
        }
        Ok(())
    }

    /// sps_extension_4bits and the range extension (7.3.2.2.2).
    fn parse_extension(&mut self, r: &mut BitReader) -> Result<()> {
        if r.bits_left() < 9 || !r.flag()? {
            return Ok(());
        }
        let range = r.flag()?;
        r.skip(7)?;
        // Decoders of the version 1 profiles ignore extension data (7.4.3.2.1).
        if range && self.uses_range_extensions() {
            self.transform_skip_rotation = r.flag()?;
            self.transform_skip_context = r.flag()?;
            self.implicit_rdpcm = r.flag()?;
            self.explicit_rdpcm = r.flag()?;
            self.extended_precision = r.flag()?;
            self.intra_smoothing_disabled = r.flag()?;
            self.high_precision_offsets = r.flag()?;
            self.persistent_rice = r.flag()?;
            self.cabac_bypass_alignment = r.flag()?;
        }
        Ok(())
    }

    /// Whether the stream conforms to one of the profiles from 4 on, which
    /// came with the range extensions, rather than to a version 1 profile.
    pub fn uses_range_extensions(&self) -> bool {
        self.has_profile(4..=31)
    }

    fn has_profile(&self, mut range: std::ops::RangeInclusive<u8>) -> bool {
        let ptl = &self.profile_tier_level;
        range.contains(&ptl.profile_idc)
            || range.any(|profile| ptl.compatibility_flags >> (31 - profile) & 1 != 0)
    }

    pub fn ctb_size(&self) -> u32 {
        1 << self.log2_ctb
    }

    pub fn min_cb_size(&self) -> u32 {
        1 << self.log2_min_cb
    }

    pub fn pic_width_in_ctbs(&self) -> u32 {
        (self.width + self.ctb_size() - 1) / self.ctb_size()
    }

    pub fn pic_height_in_ctbs(&self) -> u32 {
        (self.height + self.ctb_size() - 1) / self.ctb_size()
    }

    pub fn max_tb_size(&self) -> u32 {
        1 << (self.log2_min_tb + self.log2_diff_max_min_tb)
    }

    pub fn chroma_width(&self) -> u32 {
        match self.chroma_format_idc {
            1 => (self.width + 1) / 2,
            2 => (self.width + 1) / 2,
            _ => self.width,
        }
    }

    pub fn chroma_height(&self) -> u32 {
        match self.chroma_format_idc {
            1 => (self.height + 1) / 2,
            _ => self.height,
        }
    }

    /// Top left luma sample of the conformance window.
    pub fn crop_origin(&self) -> (u32, u32) {
        let (left, _, top, _) = self.conf_win.unwrap_or_default();
        let sub_w = if matches!(self.chroma_format_idc, 1 | 2) { 2 } else { 1 };
        let sub_h = if self.chroma_format_idc == 1 { 2 } else { 1 };
        (sub_w * left, sub_h * top)
    }

    pub fn crop_window(&self) -> (u32, u32) {
        if let Some((l, rr, t, b)) = self.conf_win {
            let sub_w = if self.chroma_format_idc == 1 || self.chroma_format_idc == 2 {
                2
            } else {
                1
            };
            let sub_h = if self.chroma_format_idc == 1 {
                2
            } else {
                1
            };
            (
                self.width - sub_w * (l + rr),
                self.height - sub_h * (t + b),
            )
        } else {
            (self.width, self.height)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Pps {
    /// Why the range extension could not be read, if it was present.
    pub(crate) extension_error: Option<Error>,
    /// `pps_scc_extension_flag`.
    pub scc_extension: bool,
    pub id: u32,
    pub sps_id: u32,
    pub dependent_slice_segments_enabled: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    pub num_ref_idx_l0_default_active: u32,
    pub num_ref_idx_l1_default_active: u32,
    pub init_qp_minus26: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip_enabled: bool,
    pub cu_qp_delta_enabled: bool,
    pub diff_cu_qp_delta_depth: u32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets_present: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass_enabled: bool,
    pub tiles_enabled: bool,
    pub entropy_coding_sync_enabled: bool,
    pub num_tile_columns: u32,
    pub num_tile_rows: u32,
    pub uniform_spacing: bool,
    pub column_widths: Vec<u32>,
    pub row_heights: Vec<u32>,
    pub loop_filter_across_tiles: bool,
    pub loop_filter_across_slices: bool,
    pub deblocking_filter_control_present: bool,
    pub deblocking_filter_override_enabled: bool,
    pub deblocking_filter_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub lists_modification_present: bool,
    pub log2_parallel_merge_level: u32,
    pub slice_segment_header_extension_present: bool,
    /// Picture scaling lists, which override the SPS ones when present.
    pub scaling_list: Option<ScalingList>,
    /// Bit offset of pps_scaling_list_data_present_flag in the PPS RBSP.
    pub scaling_list_bit_pos: usize,
    pub log2_max_transform_skip_block_size_minus2: u32,
    pub cross_component_prediction_enabled: bool,
    pub chroma_qp_offset_list_enabled: bool,
    pub diff_cu_chroma_qp_offset_depth: u32,
    pub chroma_qp_offset_list: Vec<(i32, i32)>,
    pub log2_sao_offset_scale_luma: u32,
    pub log2_sao_offset_scale_chroma: u32,
}

impl Pps {
    pub fn parse_nal(nal: &[u8]) -> Result<Self> {
        let rbsp = ebsp_to_rbsp(nal);
        let mut r = BitReader::new(&rbsp);
        r.skip(16)?;
        Self::parse_body(&mut r)
    }

    pub fn parse_body(r: &mut BitReader) -> Result<Self> {
        let mut pps = Pps::default();
        pps.id = r.ue()?;
        pps.sps_id = r.ue()?;
        pps.dependent_slice_segments_enabled = r.flag()?;
        pps.output_flag_present = r.flag()?;
        pps.num_extra_slice_header_bits = r.u(3)? as u8;
        pps.sign_data_hiding = r.flag()?;
        pps.cabac_init_present = r.flag()?;
        pps.num_ref_idx_l0_default_active = r.ue()?.saturating_add(1);
        pps.num_ref_idx_l1_default_active = r.ue()?.saturating_add(1);
        pps.init_qp_minus26 = r.se()?;
        pps.constrained_intra_pred = r.flag()?;
        pps.transform_skip_enabled = r.flag()?;
        pps.cu_qp_delta_enabled = r.flag()?;
        if pps.cu_qp_delta_enabled {
            pps.diff_cu_qp_delta_depth = r.ue()?;
        }
        pps.cb_qp_offset = r.se()?;
        pps.cr_qp_offset = r.se()?;
        pps.slice_chroma_qp_offsets_present = r.flag()?;
        pps.weighted_pred = r.flag()?;
        pps.weighted_bipred = r.flag()?;
        pps.transquant_bypass_enabled = r.flag()?;
        pps.tiles_enabled = r.flag()?;
        pps.entropy_coding_sync_enabled = r.flag()?;
        if pps.tiles_enabled {
            pps.num_tile_columns = r.ue()?.saturating_add(1);
            pps.num_tile_rows = r.ue()?.saturating_add(1);
            if pps.num_tile_columns > 32 || pps.num_tile_rows > 32 {
                return Err(Error::InvalidParameterSet("too many tiles"));
            }
            pps.uniform_spacing = r.flag()?;
            if !pps.uniform_spacing {
                for _ in 1..pps.num_tile_columns {
                    pps.column_widths.push(r.ue()?.saturating_add(1));
                }
                for _ in 1..pps.num_tile_rows {
                    pps.row_heights.push(r.ue()?.saturating_add(1));
                }
            }
            pps.loop_filter_across_tiles = r.flag()?;
        }
        pps.loop_filter_across_slices = r.flag()?;
        pps.deblocking_filter_control_present = r.flag()?;
        if pps.deblocking_filter_control_present {
            pps.deblocking_filter_override_enabled = r.flag()?;
            pps.deblocking_filter_disabled = r.flag()?;
            if !pps.deblocking_filter_disabled {
                pps.beta_offset_div2 = r.se()?;
                pps.tc_offset_div2 = r.se()?;
            }
        }
        pps.scaling_list_bit_pos = r.bit_pos();
        if r.flag()? {
            pps.scaling_list = Some(ScalingList::parse(r)?);
        }
        pps.lists_modification_present = r.flag()?;
        pps.log2_parallel_merge_level = r.ue()?.saturating_add(2);
        pps.slice_segment_header_extension_present = r.flag()?;
        if r.flag()? {
            let range_ext = r.flag()?;
            let _multilayer_ext = r.flag()?;
            let _ext_3d = r.flag()?;
            pps.scc_extension = r.flag()?;
            r.skip(4)?;
            if range_ext {
                // In a version 1 stream these bits may be anything, so an
                // error only counts once the SPS says they are used.
                let mut extended = pps.clone();
                match extended.parse_range_extension(r) {
                    Ok(()) => pps = extended,
                    Err(error) => pps.extension_error = Some(error),
                }
            }
        }
        Ok(pps)
    }

    /// pps_range_extension() (7.3.2.3.2).
    fn parse_range_extension(&mut self, r: &mut BitReader) -> Result<()> {
        // log2_max_transform_skip_block_size_minus2 is present only when
        // transform skip is enabled in the base PPS.
        if self.transform_skip_enabled {
            self.log2_max_transform_skip_block_size_minus2 = r.ue()?;
        }
        self.cross_component_prediction_enabled = r.flag()?;
        self.chroma_qp_offset_list_enabled = r.flag()?;
        if self.chroma_qp_offset_list_enabled {
            self.diff_cu_chroma_qp_offset_depth = r.ue()?;
            let len = r.ue()?.saturating_add(1);
            if len > 6 {
                return Err(Error::InvalidParameterSet("chroma QP offset list too long"));
            }
            for _ in 0..len {
                let offsets = (r.se()?, r.se()?);
                self.chroma_qp_offset_list.push(offsets);
            }
        }
        self.log2_sao_offset_scale_luma = r.ue()?;
        self.log2_sao_offset_scale_chroma = r.ue()?;
        Ok(())
    }

    /// Checks the ranges of 7.4.3.3 that decoding relies on. Some depend on
    /// the SPS, which may arrive after the PPS.
    fn validate(&self, sps: &Sps) -> Result<()> {
        let check = |ok: bool, what: &'static str| {
            if ok { Ok(()) } else { Err(Error::InvalidParameterSet(what)) }
        };
        let qp_bd_offset = 6 * (sps.bit_depth_luma as i32 - 8);
        check((-26 - qp_bd_offset..=25).contains(&self.init_qp_minus26), "init_qp")?;
        check(self.num_ref_idx_l0_default_active <= 15, "default reference count")?;
        check(self.num_ref_idx_l1_default_active <= 15, "default reference count")?;
        check(self.diff_cu_qp_delta_depth <= sps.log2_diff_max_min_cb, "QP delta depth")?;
        let offsets = [self.cb_qp_offset, self.cr_qp_offset];
        check(offsets.iter().all(|o| (-12..=12).contains(o)), "chroma QP offset")?;
        let deblock = [self.beta_offset_div2, self.tc_offset_div2];
        check(deblock.iter().all(|o| (-6..=6).contains(o)), "deblocking offset")?;
        check(self.log2_parallel_merge_level <= sps.log2_ctb, "parallel merge level")?;
        if self.tiles_enabled {
            let (width, height) = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
            let (cols, rows) = (self.num_tile_columns, self.num_tile_rows);
            check(cols <= width && rows <= height, "more tiles than coding tree blocks")?;
            if !self.uniform_spacing {
                // The last column and row, which are not coded, need room too.
                let sum = |sizes: &[u32]| sizes.iter().map(|&n| n as u64).sum::<u64>();
                check(sum(&self.column_widths) < width as u64, "tile column widths")?;
                check(sum(&self.row_heights) < height as u64, "tile row heights")?;
            }
        }
        if sps.uses_range_extensions() {
            // Conforming streams exceed MaxTbLog2SizeY here, which is harmless.
            let skip = self.log2_max_transform_skip_block_size_minus2;
            check(skip <= 28, "transform skip block size")?;
            check(self.diff_cu_chroma_qp_offset_depth <= sps.log2_diff_max_min_cb, "chroma QP depth")?;
            let in_range = |&(cb, cr): &(i32, i32)| cb.abs() <= 12 && cr.abs() <= 12;
            check(self.chroma_qp_offset_list.iter().all(in_range), "chroma QP offset list")?;
            check(self.log2_sao_offset_scale_luma <= sps.bit_depth_luma.max(10) - 10, "SAO scale")?;
            check(self.log2_sao_offset_scale_chroma <= sps.bit_depth_chroma.max(10) - 10, "SAO scale")?;
        }
        Ok(())
    }

    /// The PPS as a picture using `sps` sees it: extension data counts only
    /// for the profiles that define it. Tools that are not implemented are
    /// refused here, by name.
    pub(crate) fn activate(&self, sps: &Sps) -> Result<Pps> {
        if sps.extended_precision {
            return Err(Error::Unsupported("extended precision processing"));
        }
        if sps.cabac_bypass_alignment {
            return Err(Error::Unsupported("CABAC bypass alignment"));
        }
        if sps.bit_depth_luma != sps.bit_depth_chroma && sps.chroma_format_idc != 0 {
            return Err(Error::Unsupported("different luma and chroma bit depths"));
        }
        if self.scc_extension && (sps.has_profile(9..=9) || sps.has_profile(11..=11)) {
            return Err(Error::Unsupported("screen content coding PPS extension"));
        }
        let mut pps = self.clone();
        pps.validate(sps)?;
        if !sps.uses_range_extensions() {
            pps.log2_max_transform_skip_block_size_minus2 = 0;
            pps.cross_component_prediction_enabled = false;
            pps.chroma_qp_offset_list_enabled = false;
            pps.log2_sao_offset_scale_luma = 0;
            pps.log2_sao_offset_scale_chroma = 0;
        } else if let Some(error) = &self.extension_error {
            return Err(error.clone());
        }
        // The flag is only coded with tiles and is inferred to be 1.
        pps.loop_filter_across_tiles |= !pps.tiles_enabled;
        Ok(pps)
    }

    #[allow(dead_code)]
    pub fn has_tiles(&self) -> bool {
        self.tiles_enabled
    }

    /// Column widths and row heights of the tile grid, in coding tree blocks
    /// (H.265 6.5.1). Returns one entry per tile column and per tile row, so
    /// `columns.len()` and `rows.len()` are the counts from the PPS.
    ///
    /// The PPS leaves out the last explicit width and height, which take what
    /// is left of the picture.
    pub fn tile_layout(&self, pic_width_in_ctbs: u32, pic_height_in_ctbs: u32) -> (Vec<u32>, Vec<u32>) {
        let cols = self.num_tile_columns.max(1);
        let rows = self.num_tile_rows.max(1);
        let mut widths = Vec::with_capacity(cols as usize);
        let mut heights = Vec::with_capacity(rows as usize);
        if self.uniform_spacing {
            // The boundaries, not the sizes, are spaced evenly, so a remainder
            // spreads over the tiles (H.265 6.5.1, equations 6-3 and 6-4).
            let share = |size: u32, n: u32, i: u32| (i + 1) * size / n - i * size / n;
            widths.extend((0..cols).map(|i| share(pic_width_in_ctbs, cols, i)));
            heights.extend((0..rows).map(|i| share(pic_height_in_ctbs, rows, i)));
        } else {
            let mut used_w = 0u32;
            for &w in self.column_widths.iter().take(cols as usize - 1) {
                widths.push(w);
                used_w += w;
            }
            widths.push(pic_width_in_ctbs.saturating_sub(used_w));
            let mut used_h = 0u32;
            for &h in self.row_heights.iter().take(rows as usize - 1) {
                heights.push(h);
                used_h += h;
            }
            heights.push(pic_height_in_ctbs.saturating_sub(used_h));
        }
        (widths, heights)
    }

    /// Coding tree block address of the top left corner of tile `(col, row)`.
    pub fn tile_origin(
        &self,
        pict_width_in_ctbs: u32,
        column_bd: &[u32],
        row_bd: &[u32],
        col: u32,
        row: u32,
    ) -> u32 {
        let x = column_bd.iter().take(col as usize).sum::<u32>();
        let y = row_bd.iter().take(row as usize).sum::<u32>();
        y * pict_width_in_ctbs + x
    }

    /// Coding tree block address of the tile that contains `addr`
    /// (H.265 6.5.2), or zero when tiles are disabled.
    pub fn tile_of(
        &self,
        pict_width_in_ctbs: u32,
        column_bd: &[u32],
        row_bd: &[u32],
        addr: u32,
    ) -> u32 {
        if !self.tiles_enabled {
            return 0;
        }
        let width = pict_width_in_ctbs;
        let mut x = addr % width;
        let mut y = addr / width;
        let mut tile = 0u32;
        for &w in column_bd.iter().take(column_bd.len() - 1) {
            if x >= w {
                x -= w;
                tile += 1;
            } else {
                break;
            }
        }
        for &h in row_bd.iter().take(row_bd.len() - 1) {
            if y >= h {
                y -= h;
                tile += column_bd.len() as u32;
            } else {
                break;
            }
        }
        tile
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform spacing gives the remainder to the last column and row
    /// (H.265 6.5.1). A 10x8 CTB picture split 2x2 is 5+5 by 4+4.
    #[test]
    fn uniform_tile_boundaries_are_spaced_evenly() {
        let pps = Pps {
            tiles_enabled: true,
            uniform_spacing: true,
            num_tile_columns: 4,
            num_tile_rows: 3,
            ..Pps::default()
        };
        // 30 * i / 4 is 0, 7, 15, 22, 30 and 17 * i / 3 is 0, 5, 11, 17.
        assert_eq!(pps.tile_layout(30, 17), (vec![7, 8, 7, 8], vec![5, 6, 6]));
    }

    #[test]
    fn uniform_tiles_absorb_the_remainder() {
        let mut pps = Pps::default();
        pps.tiles_enabled = true;
        pps.uniform_spacing = true;
        pps.num_tile_columns = 2;
        pps.num_tile_rows = 2;
        let (columns, rows) = pps.tile_layout(10, 8);
        assert_eq!(columns, vec![5, 5]);
        assert_eq!(rows, vec![4, 4]);
        // A width that does not divide evenly keeps the remainder last.
        let (columns, rows) = pps.tile_layout(11, 7);
        assert_eq!(columns, vec![5, 6]);
        assert_eq!(rows, vec![3, 4]);
    }

    /// An explicit layout lists all but the last column and row, and the last
    /// one absorbs whatever is left.
    #[test]
    fn explicit_tiles_use_listed_widths() {
        let mut pps = Pps::default();
        pps.tiles_enabled = true;
        pps.uniform_spacing = false;
        pps.num_tile_columns = 3;
        pps.num_tile_rows = 2;
        pps.column_widths = vec![2, 3];
        pps.row_heights = vec![4];
        let (columns, rows) = pps.tile_layout(10, 9);
        assert_eq!(columns, vec![2, 3, 5]);
        assert_eq!(rows, vec![4, 5]);
    }

    /// Tile origin and reverse lookup must agree for every block of a
    /// picture, which is what the tile scan order and the availability check
    /// rely on.
    #[test]
    fn tile_origins_and_lookup_agree() {
        let mut pps = Pps::default();
        pps.tiles_enabled = true;
        pps.uniform_spacing = true;
        pps.num_tile_columns = 3;
        pps.num_tile_rows = 2;
        let (w, h) = (12u32, 8u32);
        let (columns, rows) = pps.tile_layout(w, h);
        let mut covered = vec![false; (w * h) as usize];
        for ty in 0..rows.len() as u32 {
            for tx in 0..columns.len() as u32 {
                let origin = pps.tile_origin(w, &columns, &rows, tx, ty);
                assert_eq!(pps.tile_of(w, &columns, &rows, origin), ty * columns.len() as u32 + tx);
                for i in 0..rows[ty as usize] {
                    for j in 0..columns[tx as usize] {
                        let addr = origin + i * w + j;
                        // Every block belongs to exactly the tile that
                        // contains its top left corner.
                        assert_eq!(
                            pps.tile_of(w, &columns, &rows, addr),
                            ty * columns.len() as u32 + tx
                        );
                        covered[addr as usize] = true;
                    }
                }
            }
        }
        assert!(covered.iter().all(|&c| c), "tiles must cover the picture exactly");
    }

    /// A minimal RBSP bit writer for building scaling_list_data() payloads.
    struct Bits {
        bits: Vec<bool>,
    }

    impl Bits {
        fn new() -> Self {
            Self { bits: Vec::new() }
        }

        fn bit(&mut self, b: bool) {
            self.bits.push(b);
        }

        fn ue(&mut self, value: u32) {
            let v = value + 1;
            let len = 32 - v.leading_zeros();
            for _ in 0..len - 1 {
                self.bits.push(false);
            }
            for i in (0..len).rev() {
                self.bits.push((v >> i) & 1 == 1);
            }
        }

        fn se(&mut self, value: i32) {
            if value > 0 {
                self.ue((2 * value - 1) as u32);
            } else {
                self.ue((-2 * value) as u32);
            }
        }

        fn bytes(&self) -> Vec<u8> {
            let mut out = vec![0u8; self.bits.len().div_ceil(8)];
            for (i, b) in self.bits.iter().enumerate() {
                if *b {
                    out[i / 8] |= 0x80 >> (i % 8);
                }
            }
            out
        }
    }

    /// Appends one explicitly coded matrix with the given DC and factors.
    fn explicit_matrix(w: &mut Bits, size_id: usize, dc: i32, values: &[i32]) {
        w.bit(true);
        let mut next = 8;
        if size_id > 1 {
            w.se(dc - 8);
            next = dc;
        }
        for &v in values {
            let mut delta = (v - next).rem_euclid(256);
            if delta > 127 {
                delta -= 256;
            }
            w.se(delta);
            next = v;
        }
    }

    #[test]
    fn scaling_lists_default_to_flat() {
        let sl = ScalingList::flat();
        for size_id in 0..4 {
            for matrix_id in 0..6 {
                assert!(sl.matrix(size_id, matrix_id).iter().all(|&v| v == 16));
            }
        }
    }

    #[test]
    fn default_scaling_lists_follow_the_spec_tables() {
        let sl = ScalingList::default_lists();
        assert!(sl.matrix(0, 0).iter().all(|&v| v == 16));
        // The 8x8 matrices hold exactly the spec tables (H.265 table 7-7),
        // whichever scan order the derivation places them in.
        let sorted = |m: &[u8]| {
            let mut v = m.to_vec();
            v.sort_unstable();
            v
        };
        assert_eq!(sorted(sl.matrix(1, 0)), sorted(&DEFAULT_8X8_INTRA));
        assert_eq!(sorted(sl.matrix(1, 2)), sorted(&DEFAULT_8X8_INTRA));
        assert_eq!(sorted(sl.matrix(1, 3)), sorted(&DEFAULT_8X8_INTER));
        assert_eq!(sorted(sl.matrix(1, 5)), sorted(&DEFAULT_8X8_INTER));
        // 16x16 and 32x32 matrices replicate each 8x8 factor over 2x2 /
        // 4x4 blocks, DC included.
        let m8 = sl.matrix(1, 0);
        let m16 = sl.matrix(2, 0);
        let m32 = sl.matrix(3, 0);
        assert_eq!(m16[0], 16);
        assert_eq!(m32[0], 16);
        for y in 0..8 {
            for x in 0..8 {
                let v = m8[y * 8 + x];
                for dy in 0..2 {
                    for dx in 0..2 {
                        assert_eq!(m16[(2 * y + dy) * 16 + 2 * x + dx], v, "16x16 {} {}", x, y);
                    }
                }
                for dy in 0..4 {
                    for dx in 0..4 {
                        assert_eq!(m32[(4 * y + dy) * 32 + 4 * x + dx], v, "32x32 {} {}", x, y);
                    }
                }
            }
        }
        // The 32x32 chroma matrices repeat the 8x8 chroma list.
        let c8 = sl.matrix(1, 2);
        let c32 = sl.matrix(3, 2);
        assert_eq!(c32[0], c8[0]);
        for y in 0..8 {
            for x in 0..8 {
                for dy in 0..4 {
                    for dx in 0..4 {
                        assert_eq!(c32[(4 * y + dy) * 32 + 4 * x + dx], c8[y * 8 + x]);
                    }
                }
            }
        }
    }

    #[test]
    fn scaling_lists_follow_the_block_diagonal_scan() {
        // The transmitted list is laid out in the up-right diagonal scan of
        // the whole block, so the matrix is its inverse permutation.
        let mut w = Bits::new();
        explicit_matrix(&mut w, 0, 0, &(1..=16).collect::<Vec<_>>());
        for _ in 1..6 {
            w.bit(false);
            w.ue(1);
        }
        explicit_matrix(&mut w, 1, 0, &(1..=64).collect::<Vec<_>>());
        for _ in 1..6 {
            w.bit(false);
            w.ue(1);
        }
        for _ in 0..6 {
            w.bit(false);
            w.ue(0);
        }
        for _ in 0..2 {
            w.bit(false);
            w.ue(0);
        }
        let bytes = w.bytes();
        let mut r = BitReader::new(&bytes);
        let sl = ScalingList::parse(&mut r).unwrap();
        for (side, size_id) in [(4usize, 0usize), (8, 1)] {
            let m = sl.matrix(size_id, 0);
            for (i, &(x, y)) in diagonal_scan(side).iter().enumerate() {
                assert_eq!(
                    m[y as usize * side + x as usize],
                    (i + 1) as u8,
                    "side {} scan index {}",
                    side,
                    i
                );
            }
        }
    }

    #[test]
    fn scaling_list_data_is_parsed_in_scan_order() {
        let mut w = Bits::new();
        // sizeId 0: matrix 0 explicit with a non flat DC, the rest copied.
        explicit_matrix(&mut w, 0, 0, &[20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 19]);
        for _ in 1..6 {
            w.bit(false);
            w.ue(1);
        }
        // sizeId 1: matrix 0 explicit, the rest copied.
        explicit_matrix(&mut w, 1, 0, &[18; 64]);
        for _ in 1..6 {
            w.bit(false);
            w.ue(1);
        }
        // sizeId 2: matrix 0 explicit with a separate DC, the rest copied.
        explicit_matrix(&mut w, 2, 12, &[30; 64]);
        for _ in 1..6 {
            w.bit(false);
            w.ue(1);
        }
        // sizeId 3: matrix 0 explicit, matrix 3 copies it.
        explicit_matrix(&mut w, 3, 40, &[50; 64]);
        w.bit(false);
        w.ue(1);

        let bytes = w.bytes();
        let mut r = BitReader::new(&bytes);
        let sl = ScalingList::parse(&mut r).unwrap();
        // 4x4: the DC comes from the first transmitted factor; the
        // remaining factors only differ in one position.
        let m = sl.matrix(0, 0);
        assert_eq!(m[0], 20);
        assert_eq!(m.iter().filter(|&&v| v == 19).count(), 1);
        assert_eq!(m.iter().filter(|&&v| v == 20).count(), 15);
        assert_eq!(sl.matrix(0, 5), m);
        // 8x8.
        let m = sl.matrix(1, 0);
        assert_eq!(m[0], 18);
        assert!(m.iter().all(|&v| v == 18));
        assert_eq!(sl.matrix(1, 4), m);
        // 16x16: the DC is coded separately and overrides the grid.
        let m = sl.matrix(2, 0);
        assert_eq!(m[0], 12);
        assert_eq!(m.iter().filter(|&&v| v == 12).count(), 1);
        assert_eq!(m.iter().filter(|&&v| v == 30).count(), 255);
        assert_eq!(sl.matrix(2, 5), m);
        // 32x32: matrix 3 copies matrix 0, including the DC.
        assert_eq!(sl.matrix(3, 0)[0], 40);
        assert_eq!(sl.matrix(3, 3), sl.matrix(3, 0));
        assert_eq!(sl.matrix(3, 0).iter().filter(|&&v| v == 40).count(), 1);
    }
}
