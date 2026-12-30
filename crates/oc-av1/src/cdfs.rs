//! The adaptive CDFs of a frame in the layout of [`crate::msac`], converted
//! from the default tables of [`crate::cdf`].

use std::sync::OnceLock;

use crate::cdf::CdfContext;
use crate::msac::Cdf;

/// Converts nested arrays of specification CDFs.
trait Convert<T> {
    fn convert(&self) -> T;
}

impl<const N: usize, const M: usize> Convert<Cdf<M>> for [u16; N] {
    fn convert(&self) -> Cdf<M> {
        // N entries: the symbols, of which the last is 32768, and a counter.
        let mut out = [0; M];
        for (o, &c) in out.iter_mut().zip(&self[..N - 2]) {
            *o = 32768 - c;
        }
        Cdf(out)
    }
}

impl<T: Convert<U>, U, const N: usize> Convert<[U; N]> for [T; N] {
    fn convert(&self) -> [U; N] {
        std::array::from_fn(|i| self[i].convert())
    }
}

trait Reset {
    fn reset(&mut self);
}

impl<const M: usize> Reset for Cdf<M> {
    fn reset(&mut self) {
        self.0[M - 1] = 0;
    }
}

impl<T: Reset, const N: usize> Reset for [T; N] {
    fn reset(&mut self) {
        self.iter_mut().for_each(T::reset);
    }
}

/// Every CDF a tile adapts. The comment gives the number of symbols, which
/// `read_symbol` needs besides the storage.
#[derive(Clone)]
pub struct Cdfs {
    /// 7
    pub angle_delta: [Cdf<8>; 8],
    /// 16
    pub cfl_alpha: [Cdf<16>; 6],
    /// 8
    pub cfl_sign: Cdf<8>,
    /// 4
    pub coeff_base: [[[Cdf<4>; 42]; 2]; 5],
    /// 3
    pub coeff_base_eob: [[[Cdf<4>; 4]; 2]; 5],
    /// 4
    pub coeff_br: [[[Cdf<4>; 21]; 2]; 5],
    /// 2
    pub comp_bwd_ref: [[Cdf<2>; 2]; 3],
    /// 2
    pub comp_group_idx: [Cdf<2>; 6],
    /// 2
    pub comp_mode: [Cdf<2>; 5],
    /// 2
    pub comp_ref: [[Cdf<2>; 3]; 3],
    /// 2
    pub comp_ref_type: [Cdf<2>; 5],
    /// 2
    pub compound_idx: [Cdf<2>; 6],
    /// 8
    pub compound_mode: [Cdf<8>; 8],
    /// 2
    pub compound_type: [Cdf<2>; 22],
    /// 2
    pub dc_sign: [[Cdf<2>; 3]; 2],
    /// 4
    pub delta_lf: Cdf<4>,
    /// 4
    pub delta_lf_multi: [Cdf<4>; 4],
    /// 4
    pub delta_q: Cdf<4>,
    /// 2
    pub drl_mode: [Cdf<2>; 3],
    /// 2
    pub eob_extra: [[[Cdf<2>; 9]; 2]; 5],
    /// 11
    pub eob_pt_1024: [Cdf<16>; 2],
    /// 8
    pub eob_pt_128: [[Cdf<8>; 2]; 2],
    /// 5
    pub eob_pt_16: [[Cdf<8>; 2]; 2],
    /// 9
    pub eob_pt_256: [[Cdf<16>; 2]; 2],
    /// 6
    pub eob_pt_32: [[Cdf<8>; 2]; 2],
    /// 10
    pub eob_pt_512: [Cdf<16>; 2],
    /// 7
    pub eob_pt_64: [[Cdf<8>; 2]; 2],
    /// 2
    pub filter_intra: [Cdf<2>; 22],
    /// 5
    pub filter_intra_mode: Cdf<8>,
    /// 2
    pub inter_intra: [Cdf<2>; 3],
    /// 4
    pub inter_intra_mode: [Cdf<4>; 3],
    /// 16
    pub inter_tx_type_set1: [Cdf<16>; 2],
    /// 12
    pub inter_tx_type_set2: Cdf<16>,
    /// 2
    pub inter_tx_type_set3: [Cdf<2>; 4],
    /// 3
    pub interp_filter: [Cdf<4>; 16],
    /// 13
    pub intra_frame_y_mode: [[Cdf<16>; 5]; 5],
    /// 7
    pub intra_tx_type_set1: [[Cdf<8>; 13]; 2],
    /// 5
    pub intra_tx_type_set2: [[Cdf<8>; 13]; 3],
    /// 2
    pub intrabc: Cdf<2>,
    /// 2
    pub is_inter: [Cdf<2>; 4],
    /// 3
    pub motion_mode: [Cdf<4>; 22],
    /// 2
    pub mv_bit: [[Cdf<2>; 10]; 2],
    /// 2
    pub mv_bit_ib: [[Cdf<2>; 10]; 2],
    /// 2
    pub mv_class0_bit: [Cdf<2>; 2],
    /// 2
    pub mv_class0_bit_ib: [Cdf<2>; 2],
    /// 4
    pub mv_class0_fr: [[Cdf<4>; 2]; 2],
    /// 4
    pub mv_class0_fr_ib: [[Cdf<4>; 2]; 2],
    /// 2
    pub mv_class0_hp: [Cdf<2>; 2],
    /// 2
    pub mv_class0_hp_ib: [Cdf<2>; 2],
    /// 11
    pub mv_class: [Cdf<16>; 2],
    /// 11
    pub mv_class_ib: [Cdf<16>; 2],
    /// 4
    pub mv_fr: [Cdf<4>; 2],
    /// 4
    pub mv_fr_ib: [Cdf<4>; 2],
    /// 2
    pub mv_hp: [Cdf<2>; 2],
    /// 2
    pub mv_hp_ib: [Cdf<2>; 2],
    /// 4
    pub mv_joint: Cdf<4>,
    /// 4
    pub mv_joint_ib: Cdf<4>,
    /// 2
    pub mv_sign: [Cdf<2>; 2],
    /// 2
    pub mv_sign_ib: [Cdf<2>; 2],
    /// 2
    pub new_mv: [Cdf<2>; 6],
    /// 2
    pub palette_size_2_uv_color: [Cdf<2>; 5],
    /// 2
    pub palette_size_2_y_color: [Cdf<2>; 5],
    /// 3
    pub palette_size_3_uv_color: [Cdf<4>; 5],
    /// 3
    pub palette_size_3_y_color: [Cdf<4>; 5],
    /// 4
    pub palette_size_4_uv_color: [Cdf<4>; 5],
    /// 4
    pub palette_size_4_y_color: [Cdf<4>; 5],
    /// 5
    pub palette_size_5_uv_color: [Cdf<8>; 5],
    /// 5
    pub palette_size_5_y_color: [Cdf<8>; 5],
    /// 6
    pub palette_size_6_uv_color: [Cdf<8>; 5],
    /// 6
    pub palette_size_6_y_color: [Cdf<8>; 5],
    /// 7
    pub palette_size_7_uv_color: [Cdf<8>; 5],
    /// 7
    pub palette_size_7_y_color: [Cdf<8>; 5],
    /// 8
    pub palette_size_8_uv_color: [Cdf<8>; 5],
    /// 8
    pub palette_size_8_y_color: [Cdf<8>; 5],
    /// 2
    pub palette_uv_mode: [Cdf<2>; 2],
    /// 7
    pub palette_uv_size: [Cdf<8>; 7],
    /// 2
    pub palette_y_mode: [[Cdf<2>; 3]; 7],
    /// 7
    pub palette_y_size: [Cdf<8>; 7],
    /// 8
    pub partition_w128: [Cdf<8>; 4],
    /// 10
    pub partition_w16: [Cdf<16>; 4],
    /// 10
    pub partition_w32: [Cdf<16>; 4],
    /// 10
    pub partition_w64: [Cdf<16>; 4],
    /// 4
    pub partition_w8: [Cdf<4>; 4],
    /// 2
    pub ref_mv: [Cdf<2>; 6],
    /// 3
    pub restoration_type: Cdf<4>,
    /// 8
    pub segment_id: [Cdf<8>; 3],
    /// 2
    pub segment_id_predicted: [Cdf<2>; 3],
    /// 2
    pub single_ref: [[Cdf<2>; 6]; 3],
    /// 2
    pub skip: [Cdf<2>; 3],
    /// 2
    pub skip_mode: [Cdf<2>; 3],
    /// 3
    pub tx_16x16: [Cdf<4>; 3],
    /// 3
    pub tx_32x32: [Cdf<4>; 3],
    /// 3
    pub tx_64x64: [Cdf<4>; 3],
    /// 2
    pub tx_8x8: [Cdf<2>; 3],
    /// 2
    pub txb_skip: [[Cdf<2>; 13]; 5],
    /// 2
    pub txfm_split: [Cdf<2>; 21],
    /// 2
    pub uni_comp_ref: [[Cdf<2>; 3]; 3],
    /// 2
    pub use_obmc: [Cdf<2>; 22],
    /// 2
    pub use_sgrproj: Cdf<2>,
    /// 2
    pub use_wiener: Cdf<2>,
    /// 14
    pub uv_mode_cfl_allowed: [Cdf<16>; 13],
    /// 13
    pub uv_mode_cfl_not_allowed: [Cdf<16>; 13],
    /// 16
    pub wedge_index: [Cdf<16>; 22],
    /// 2
    pub wedge_inter_intra: [Cdf<2>; 22],
    /// 13
    pub y_mode: [Cdf<16>; 4],
    /// 2
    pub zero_mv: [Cdf<2>; 2],
}

impl Cdfs {
    /// The defaults for a frame with `base_q_idx`, which selects one of four
    /// sets of coefficient CDFs (`init_coeff_cdfs()`).
    pub fn defaults(base_q_idx: u8) -> &'static Cdfs {
        #[allow(clippy::declare_interior_mutable_const)] // Only to fill the array.
        const EMPTY: OnceLock<Box<Cdfs>> = OnceLock::new();
        static SETS: [OnceLock<Box<Cdfs>>; 4] = [EMPTY; 4];
        let q = match base_q_idx {
            0..=20 => 0,
            21..=60 => 1,
            61..=120 => 2,
            _ => 3,
        };
        SETS[q].get_or_init(|| {
            let c = CdfContext::default();
            Box::new(Cdfs {
                angle_delta: c.angle_delta.convert(),
                cfl_alpha: c.cfl_alpha.convert(),
                cfl_sign: c.cfl_sign.convert(),
                coeff_base: c.coeff_base[q].convert(),
                coeff_base_eob: c.coeff_base_eob[q].convert(),
                coeff_br: c.coeff_br[q].convert(),
                comp_bwd_ref: c.comp_bwd_ref.convert(),
                comp_group_idx: c.comp_group_idx.convert(),
                comp_mode: c.comp_mode.convert(),
                comp_ref: c.comp_ref.convert(),
                comp_ref_type: c.comp_ref_type.convert(),
                compound_idx: c.compound_idx.convert(),
                compound_mode: c.compound_mode.convert(),
                compound_type: c.compound_type.convert(),
                dc_sign: c.dc_sign[q].convert(),
                delta_lf: c.delta_lf.convert(),
                delta_lf_multi: c.delta_lf_multi.convert(),
                delta_q: c.delta_q.convert(),
                drl_mode: c.drl_mode.convert(),
                eob_extra: c.eob_extra[q].convert(),
                eob_pt_1024: c.eob_pt_1024[q].convert(),
                eob_pt_128: c.eob_pt_128[q].convert(),
                eob_pt_16: c.eob_pt_16[q].convert(),
                eob_pt_256: c.eob_pt_256[q].convert(),
                eob_pt_32: c.eob_pt_32[q].convert(),
                eob_pt_512: c.eob_pt_512[q].convert(),
                eob_pt_64: c.eob_pt_64[q].convert(),
                filter_intra: c.filter_intra.convert(),
                filter_intra_mode: c.filter_intra_mode.convert(),
                inter_intra: c.inter_intra.convert(),
                inter_intra_mode: c.inter_intra_mode.convert(),
                inter_tx_type_set1: c.inter_tx_type_set1.convert(),
                inter_tx_type_set2: c.inter_tx_type_set2.convert(),
                inter_tx_type_set3: c.inter_tx_type_set3.convert(),
                interp_filter: c.interp_filter.convert(),
                intra_frame_y_mode: c.intra_frame_y_mode.convert(),
                intra_tx_type_set1: c.intra_tx_type_set1.convert(),
                intra_tx_type_set2: c.intra_tx_type_set2.convert(),
                intrabc: c.intrabc.convert(),
                is_inter: c.is_inter.convert(),
                motion_mode: c.motion_mode.convert(),
                mv_bit: c.mv_bit.convert(),
                mv_bit_ib: c.mv_bit_ib.convert(),
                mv_class0_bit: c.mv_class0_bit.convert(),
                mv_class0_bit_ib: c.mv_class0_bit_ib.convert(),
                mv_class0_fr: c.mv_class0_fr.convert(),
                mv_class0_fr_ib: c.mv_class0_fr_ib.convert(),
                mv_class0_hp: c.mv_class0_hp.convert(),
                mv_class0_hp_ib: c.mv_class0_hp_ib.convert(),
                mv_class: c.mv_class.convert(),
                mv_class_ib: c.mv_class_ib.convert(),
                mv_fr: c.mv_fr.convert(),
                mv_fr_ib: c.mv_fr_ib.convert(),
                mv_hp: c.mv_hp.convert(),
                mv_hp_ib: c.mv_hp_ib.convert(),
                mv_joint: c.mv_joint.convert(),
                mv_joint_ib: c.mv_joint_ib.convert(),
                mv_sign: c.mv_sign.convert(),
                mv_sign_ib: c.mv_sign_ib.convert(),
                new_mv: c.new_mv.convert(),
                palette_size_2_uv_color: c.palette_size_2_uv_color.convert(),
                palette_size_2_y_color: c.palette_size_2_y_color.convert(),
                palette_size_3_uv_color: c.palette_size_3_uv_color.convert(),
                palette_size_3_y_color: c.palette_size_3_y_color.convert(),
                palette_size_4_uv_color: c.palette_size_4_uv_color.convert(),
                palette_size_4_y_color: c.palette_size_4_y_color.convert(),
                palette_size_5_uv_color: c.palette_size_5_uv_color.convert(),
                palette_size_5_y_color: c.palette_size_5_y_color.convert(),
                palette_size_6_uv_color: c.palette_size_6_uv_color.convert(),
                palette_size_6_y_color: c.palette_size_6_y_color.convert(),
                palette_size_7_uv_color: c.palette_size_7_uv_color.convert(),
                palette_size_7_y_color: c.palette_size_7_y_color.convert(),
                palette_size_8_uv_color: c.palette_size_8_uv_color.convert(),
                palette_size_8_y_color: c.palette_size_8_y_color.convert(),
                palette_uv_mode: c.palette_uv_mode.convert(),
                palette_uv_size: c.palette_uv_size.convert(),
                palette_y_mode: c.palette_y_mode.convert(),
                palette_y_size: c.palette_y_size.convert(),
                partition_w128: c.partition_w128.convert(),
                partition_w16: c.partition_w16.convert(),
                partition_w32: c.partition_w32.convert(),
                partition_w64: c.partition_w64.convert(),
                partition_w8: c.partition_w8.convert(),
                ref_mv: c.ref_mv.convert(),
                restoration_type: c.restoration_type.convert(),
                segment_id: c.segment_id.convert(),
                segment_id_predicted: c.segment_id_predicted.convert(),
                single_ref: c.single_ref.convert(),
                skip: c.skip.convert(),
                skip_mode: c.skip_mode.convert(),
                tx_16x16: c.tx_16x16.convert(),
                tx_32x32: c.tx_32x32.convert(),
                tx_64x64: c.tx_64x64.convert(),
                tx_8x8: c.tx_8x8.convert(),
                txb_skip: c.txb_skip[q].convert(),
                txfm_split: c.txfm_split.convert(),
                uni_comp_ref: c.uni_comp_ref.convert(),
                use_obmc: c.use_obmc.convert(),
                use_sgrproj: c.use_sgrproj.convert(),
                use_wiener: c.use_wiener.convert(),
                uv_mode_cfl_allowed: c.uv_mode_cfl_allowed.convert(),
                uv_mode_cfl_not_allowed: c.uv_mode_cfl_not_allowed.convert(),
                wedge_index: c.wedge_index.convert(),
                wedge_inter_intra: c.wedge_inter_intra.convert(),
                y_mode: c.y_mode.convert(),
                zero_mv: c.zero_mv.convert(),
            })
        })
    }

    /// Clears the adaptation counters, as loading saved CDFs does.
    pub fn reset_counts(&mut self) {
        self.angle_delta.reset();
        self.cfl_alpha.reset();
        self.cfl_sign.reset();
        self.coeff_base.reset();
        self.coeff_base_eob.reset();
        self.coeff_br.reset();
        self.comp_bwd_ref.reset();
        self.comp_group_idx.reset();
        self.comp_mode.reset();
        self.comp_ref.reset();
        self.comp_ref_type.reset();
        self.compound_idx.reset();
        self.compound_mode.reset();
        self.compound_type.reset();
        self.dc_sign.reset();
        self.delta_lf.reset();
        self.delta_lf_multi.reset();
        self.delta_q.reset();
        self.drl_mode.reset();
        self.eob_extra.reset();
        self.eob_pt_1024.reset();
        self.eob_pt_128.reset();
        self.eob_pt_16.reset();
        self.eob_pt_256.reset();
        self.eob_pt_32.reset();
        self.eob_pt_512.reset();
        self.eob_pt_64.reset();
        self.filter_intra.reset();
        self.filter_intra_mode.reset();
        self.inter_intra.reset();
        self.inter_intra_mode.reset();
        self.inter_tx_type_set1.reset();
        self.inter_tx_type_set2.reset();
        self.inter_tx_type_set3.reset();
        self.interp_filter.reset();
        self.intra_frame_y_mode.reset();
        self.intra_tx_type_set1.reset();
        self.intra_tx_type_set2.reset();
        self.intrabc.reset();
        self.is_inter.reset();
        self.motion_mode.reset();
        self.mv_bit.reset();
        self.mv_bit_ib.reset();
        self.mv_class0_bit.reset();
        self.mv_class0_bit_ib.reset();
        self.mv_class0_fr.reset();
        self.mv_class0_fr_ib.reset();
        self.mv_class0_hp.reset();
        self.mv_class0_hp_ib.reset();
        self.mv_class.reset();
        self.mv_class_ib.reset();
        self.mv_fr.reset();
        self.mv_fr_ib.reset();
        self.mv_hp.reset();
        self.mv_hp_ib.reset();
        self.mv_joint.reset();
        self.mv_joint_ib.reset();
        self.mv_sign.reset();
        self.mv_sign_ib.reset();
        self.new_mv.reset();
        self.palette_size_2_uv_color.reset();
        self.palette_size_2_y_color.reset();
        self.palette_size_3_uv_color.reset();
        self.palette_size_3_y_color.reset();
        self.palette_size_4_uv_color.reset();
        self.palette_size_4_y_color.reset();
        self.palette_size_5_uv_color.reset();
        self.palette_size_5_y_color.reset();
        self.palette_size_6_uv_color.reset();
        self.palette_size_6_y_color.reset();
        self.palette_size_7_uv_color.reset();
        self.palette_size_7_y_color.reset();
        self.palette_size_8_uv_color.reset();
        self.palette_size_8_y_color.reset();
        self.palette_uv_mode.reset();
        self.palette_uv_size.reset();
        self.palette_y_mode.reset();
        self.palette_y_size.reset();
        self.partition_w128.reset();
        self.partition_w16.reset();
        self.partition_w32.reset();
        self.partition_w64.reset();
        self.partition_w8.reset();
        self.ref_mv.reset();
        self.restoration_type.reset();
        self.segment_id.reset();
        self.segment_id_predicted.reset();
        self.single_ref.reset();
        self.skip.reset();
        self.skip_mode.reset();
        self.tx_16x16.reset();
        self.tx_32x32.reset();
        self.tx_64x64.reset();
        self.tx_8x8.reset();
        self.txb_skip.reset();
        self.txfm_split.reset();
        self.uni_comp_ref.reset();
        self.use_obmc.reset();
        self.use_sgrproj.reset();
        self.use_wiener.reset();
        self.uv_mode_cfl_allowed.reset();
        self.uv_mode_cfl_not_allowed.reset();
        self.wedge_index.reset();
        self.wedge_inter_intra.reset();
        self.y_mode.reset();
        self.zero_mv.reset();
    }
}
