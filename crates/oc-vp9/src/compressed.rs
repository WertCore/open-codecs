//! The VP9 compressed header for intra frames (spec section 6.3).
//!
//! After the uncompressed header, each frame's compressed header lives in
//! its own boolean-coded partition (`header_size_in_bytes`). For intra
//! frames it carries the tx mode plus diff-updates to the tx, coefficient
//! and skip probability tables, which this module parses against the
//! section 10.5 defaults. Inter-frame probability updates (inter modes,
//! MVs, partition) follow once tile decoding lands; they are reported as
//! unsupported rather than guessed at.

use crate::bitreader::BoolDecoder;
use crate::error::{Error, Result};
use crate::header::FrameHeader;
use crate::probs::*;

/// tx mode values (section 7.3.1).
pub const ONLY_4X4: u8 = 0;
pub const ALLOW_8X8: u8 = 1;
pub const ALLOW_16X16: u8 = 2;
pub const ALLOW_32X32: u8 = 3;
pub const TX_MODE_SELECT: u8 = 4;

/// The probability tables an intra compressed header can update.
#[derive(Clone)]
pub struct FrameProbs {
    pub tx_probs_8x8: [[u8; TX_SIZES - 3]; TX_SIZE_CONTEXTS],
    pub tx_probs_16x16: [[u8; TX_SIZES - 2]; TX_SIZE_CONTEXTS],
    pub tx_probs_32x32: [[u8; TX_SIZES - 1]; TX_SIZE_CONTEXTS],
    pub coef_probs:
        [[[[[[u8; UNCONSTRAINED_NODES]; PREV_COEF_CONTEXTS]; COEF_BANDS]; REF_TYPES];
          BLOCK_TYPES]; TX_SIZES],
    pub skip_prob: [u8; SKIP_CONTEXTS],
}

impl FrameProbs {
    /// Tables at their section 10.5 defaults: the state every keyframe
    /// (and every intra frame after `setup_past_independence`) loads.
    pub fn new_defaults() -> Self {
        let mut probs = FrameProbs {
            tx_probs_8x8: [[0; TX_SIZES - 3]; TX_SIZE_CONTEXTS],
            tx_probs_16x16: [[0; TX_SIZES - 2]; TX_SIZE_CONTEXTS],
            tx_probs_32x32: [[0; TX_SIZES - 1]; TX_SIZE_CONTEXTS],
            coef_probs: DEFAULT_COEF_PROBS,
            skip_prob: DEFAULT_SKIP_PROB,
        };
        for ctx in 0..TX_SIZE_CONTEXTS {
            probs.tx_probs_8x8[ctx] = DEFAULT_TX_PROBS[TX_8X8][ctx][..TX_SIZES - 3].try_into().unwrap();
            probs.tx_probs_16x16[ctx] =
                DEFAULT_TX_PROBS[TX_16X16][ctx][..TX_SIZES - 2].try_into().unwrap();
            probs.tx_probs_32x32[ctx] =
                DEFAULT_TX_PROBS[TX_32X32][ctx][..TX_SIZES - 1].try_into().unwrap();
        }
        probs
    }
}

#[derive(Clone, Debug)]
pub struct CompressedHeader {
    pub tx_mode: u8,
    /// Bits consumed in the partition, including the initial byte and
    /// exit padding.
    pub bits_consumed: usize,
}

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

fn inv_remap_prob(delta_prob: u32, prob: u8) -> Result<u8> {
    if delta_prob as usize >= MAX_PROB {
        return Err(Error::Invalid("deltaProb not less than MAX_PROB"));
    }
    let v = INV_MAP_TABLE[delta_prob as usize] as i32;
    let m = prob as i32 - 1;
    let out = if (m << 1) <= 255 {
        1 + inv_recenter_nonneg(v, m)
    } else {
        255 - inv_recenter_nonneg(v, 255 - 1 - m)
    };
    Ok(out.clamp(0, 255) as u8)
}

fn decode_term_subexp(dec: &mut BoolDecoder<'_>) -> Result<u32> {
    if dec.read_literal(1)? == 0 {
        return dec.read_literal(4);
    }
    if dec.read_literal(1)? == 0 {
        return Ok(dec.read_literal(4)? + 16);
    }
    if dec.read_literal(1)? == 0 {
        return Ok(dec.read_literal(5)? + 32);
    }
    let v = dec.read_literal(7)?;
    if v < 65 {
        return Ok(v + 64);
    }
    let bit = dec.read_literal(1)?;
    Ok((v << 1) - 1 + bit)
}

fn diff_update_prob(dec: &mut BoolDecoder<'_>, prob: u8) -> Result<u8> {
    if dec.read_bool(252)? == 1 {
        let delta = decode_term_subexp(dec)?;
        inv_remap_prob(delta, prob)
    } else {
        Ok(prob)
    }
}

fn read_tx_mode(dec: &mut BoolDecoder<'_>, lossless: bool) -> Result<u8> {
    if lossless {
        return Ok(ONLY_4X4);
    }
    let mut tx_mode = dec.read_literal(2)? as u8;
    if tx_mode == ALLOW_32X32 {
        tx_mode += dec.read_literal(1)? as u8;
    }
    Ok(tx_mode)
}

fn tx_mode_probs(dec: &mut BoolDecoder<'_>, probs: &mut FrameProbs) -> Result<()> {
    for entry in probs.tx_probs_8x8.iter_mut().flatten() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    for entry in probs.tx_probs_16x16.iter_mut().flatten() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    for entry in probs.tx_probs_32x32.iter_mut().flatten() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    Ok(())
}

fn read_coef_probs(
    dec: &mut BoolDecoder<'_>,
    probs: &mut FrameProbs,
    tx_mode: u8,
) -> Result<()> {
    let max_tx_size = TX_MODE_TO_BIGGEST_TX_SIZE[tx_mode as usize];
    for tx_sz in 0..=max_tx_size {
        if dec.read_literal(1)? == 1 {
            for i in 0..BLOCK_TYPES {
                for j in 0..REF_TYPES {
                    for k in 0..COEF_BANDS {
                        let max_l = if k == 0 { 3 } else { PREV_COEF_CONTEXTS };
                        for l in 0..max_l {
                            for m in 0..UNCONSTRAINED_NODES {
                                let entry = &mut probs.coef_probs[tx_sz][i][j][k][l][m];
                                *entry = diff_update_prob(dec, *entry)?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn read_skip_prob(dec: &mut BoolDecoder<'_>, probs: &mut FrameProbs) -> Result<()> {
    for entry in probs.skip_prob.iter_mut() {
        *entry = diff_update_prob(dec, *entry)?;
    }
    Ok(())
}

/// Parse the compressed header of an intra frame from its partition
/// (`header_size_in_bytes` bytes following the uncompressed header),
/// applying its probability updates to `probs` in place.
pub fn parse_compressed_header_intra(
    hdr: &FrameHeader,
    probs: &mut FrameProbs,
    partition: &[u8],
) -> Result<CompressedHeader> {
    if !hdr.frame_is_intra {
        return Err(Error::Unsupported("inter compressed header"));
    }
    let mut dec = BoolDecoder::new(partition)?;
    let tx_mode = read_tx_mode(&mut dec, hdr.lossless)?;
    if tx_mode == TX_MODE_SELECT {
        tx_mode_probs(&mut dec, probs)?;
    }
    read_coef_probs(&mut dec, probs, tx_mode)?;
    read_skip_prob(&mut dec, probs)?;
    dec.exit()?;
    Ok(CompressedHeader {
        tx_mode,
        bits_consumed: dec.position(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::{parse_frame_header, HeaderState};

    fn kf64() -> Vec<u8> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/kf64.vp9");
        std::fs::read(path).expect("read the committed oc-vp9 keyframe asset")
    }

    #[test]
    fn inv_remap_prob_matches_spec_arithmetic() {
        // delta 0 -> inv_map_table[0] = 7; prob 128 -> m = 127;
        // 7 is odd and not > 2*127, so 1 + (127 - 4) = 124.
        assert_eq!(inv_remap_prob(0, 128).unwrap(), 124);
        // delta 254 -> inv_map_table[254] = 253; 1 + (127 - 127) = 1.
        assert_eq!(inv_remap_prob(254, 128).unwrap(), 1);
        assert!(inv_remap_prob(255, 128).is_err());
    }

    #[test]
    fn parses_the_libvpx_keyframe_compressed_header() {
        let data = kf64();
        let hdr = parse_frame_header(&data, &HeaderState::default()).unwrap();
        let start = hdr.header_bits / 8;
        let end = start + hdr.header_size_in_bytes as usize;
        assert!(end <= data.len());
        let mut probs = FrameProbs::new_defaults();
        let ch = parse_compressed_header_intra(&hdr, &mut probs, &data[start..end]).unwrap();
        assert!(ch.tx_mode <= TX_MODE_SELECT);
        assert!(ch.bits_consumed <= hdr.header_size_in_bytes as usize * 8);
    }

    #[test]
    fn inter_compressed_header_is_unsupported_not_guessed() {
        let data = kf64();
        let mut hdr = parse_frame_header(&data, &HeaderState::default()).unwrap();
        hdr.frame_is_intra = false;
        let mut probs = FrameProbs::new_defaults();
        assert_eq!(
            parse_compressed_header_intra(&hdr, &mut probs, &data).err(),
            Some(Error::Unsupported("inter compressed header"))
        );
    }
}
