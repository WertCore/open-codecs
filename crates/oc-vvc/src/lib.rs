//! oc-vvc: a pure-Rust VVC / H.266 decoder.
//!
//! Implemented (H.266 clauses 7.3, 8.4, 8.7, 9.3):
//!   * `bitreader` - RBSP bit reader with emulation-prevention removal.
//!   * `nal`       - two-byte NAL unit headers (7.3.1.2) and Annex-B /
//!                   length-delimited framing.
//!   * `param`     - VPS (single-layer), SPS and PPS RBSP syntax in
//!                   full (7.3.2.2-7.3.2.4) incl. PTL/GCI, DPB/HRD,
//!                   subpicture info, QP tables, RPL structures and
//!                   the SPS range extension.
//!   * `picture`   - picture header structure (7.3.2.8) in full,
//!                   incl. ref_pic_lists and pred_weight_table.
//!   * `slice`     - slice header (7.3.3) in full with effective
//!                   flag derivations; multi-tile addressing is
//!                   rejected by name at `sh_slice_address`.
//!   * `cabac`     - arithmetic decoding engine and context
//!                   initialization (9.3.2/9.3.4.3); normative tables
//!                   in `spec_tables`.
//!   * `slice_data`- CTU/CU/TU traversal (QT/BT/TT, dual-tree intra),
//!                   intra prediction (planar/DC/angular+wide-angle/
//!                   CCLM, PDPC), residual decoding, inverse
//!                   quantization (chroma QP tables, QG/CU QP delta)
//!                   and the DCT-II inverse transform.
//!   * `decoder`   - NAL dispatch, tile-layout derivation (6.5.1)
//!                   and the slice feature gates.
//!
//! Scope limits, each rejected with a named `Error::Unsupported`
//! at the syntax point where the feature is signalled: inter
//! prediction (P/B slices, IBC, affine/merge paths), palette, ACT,
//! MIP, ISP, MRL reference lines > 0, BDPCM, joint CbCr residuals,
//! explicit/implicit MTS transforms, LFNST, residual_ts_coding,
//! loop filters (deblocking/SAO/ALF/CCALF when enabled for a
//! slice), LMCS, explicit scaling lists, dependent quantization,
//! LADF, persistent Rice adaptation, WPP, subpictures, multi-tile
//! pictures, multi-layer VPS, 4:4:4 chroma, and MP4/vvcC
//! containers (Annex-B elementary streams only at the CLI).
//! Nothing outside the implemented scope is silently mis-decoded.
//!
//! Everything is dependency free and safe Rust.

#![forbid(unsafe_code)]

pub mod bitreader;
pub mod cabac;
pub mod decoder;
pub mod error;
pub mod nal;
pub mod param;
pub mod picture;
pub mod slice;
pub mod slice_data;
pub mod spec_tables;

pub use decoder::{Decoder, Picture};

pub use error::{Error, Result};
