//! Block and transform geometry helpers, expressed with the same indices the
//! specification uses (`BLOCK_*` = 0..21, `TX_*` = 0..18).

use crate::tables::*;

/// Luma block width in samples.
pub fn block_w(bs: usize) -> usize {
    4 * NUM_4X4_BLOCKS_WIDE[bs] as usize
}

/// Luma block height in samples.
pub fn block_h(bs: usize) -> usize {
    4 * NUM_4X4_BLOCKS_HIGH[bs] as usize
}

pub fn bw4(bs: usize) -> usize {
    NUM_4X4_BLOCKS_WIDE[bs] as usize
}

pub fn bh4(bs: usize) -> usize {
    NUM_4X4_BLOCKS_HIGH[bs] as usize
}

pub fn mi_w_log2(bs: usize) -> usize {
    MI_WIDTH_LOG2[bs] as usize
}

pub fn mi_h_log2(bs: usize) -> usize {
    MI_HEIGHT_LOG2[bs] as usize
}

pub fn tx_w(tx: usize) -> usize {
    TX_WIDTH[tx] as usize
}

pub fn tx_h(tx: usize) -> usize {
    TX_HEIGHT[tx] as usize
}

pub fn tx_w_log2(tx: usize) -> usize {
    TX_WIDTH_LOG2[tx] as usize
}

pub fn tx_h_log2(tx: usize) -> usize {
    TX_HEIGHT_LOG2[tx] as usize
}

pub fn tx_size_sqr(tx: usize) -> usize {
    TX_SIZE_SQR[tx] as usize
}

pub fn tx_size_sqr_up(tx: usize) -> usize {
    TX_SIZE_SQR_UP[tx] as usize
}

/// `Partition_Subsize[partition][bSize]`, or `None` where the spec has
/// `BLOCK_INVALID`.
pub fn partition_subsize(partition: usize, bs: usize) -> Option<usize> {
    let v = PARTITION_SUBSIZE[partition][bs];
    if v < 0 {
        None
    } else {
        Some(v as usize)
    }
}

/// Whether `Subsampled_Size` is not `BLOCK_INVALID`. With 4:2:2 sampling a
/// tall block has no chroma block to go with it, and must not be coded.
pub fn has_subsampled_size(bs: usize, subx: usize, suby: usize) -> bool {
    SUBSAMPLED_SIZE[bs][subx][suby] >= 0
}

/// `Subsampled_Size[bs][subx][suby]`.
pub fn subsampled_size(bs: usize, subx: usize, suby: usize) -> usize {
    let v = SUBSAMPLED_SIZE[bs][subx][suby];
    debug_assert!(v >= 0);
    v.max(0) as usize
}

pub fn max_tx_size_rect(bs: usize) -> usize {
    MAX_TX_SIZE_RECT[bs] as usize
}

pub fn max_tx_depth(bs: usize) -> usize {
    MAX_TX_DEPTH[bs] as usize
}

pub fn split_tx_size(tx: usize) -> usize {
    SPLIT_TX_SIZE[tx] as usize
}

pub fn size_group(bs: usize) -> usize {
    SIZE_GROUP[bs] as usize
}

pub fn adjusted_tx_size(tx: usize) -> usize {
    ADJUSTED_TX_SIZE[tx] as usize
}

pub fn is_square_tx(tx: usize) -> bool {
    tx_w(tx) == tx_h(tx)
}

/// `Tx_Size_Sqr_Up` rounded to the `TX_SIZES` square indices.
pub fn tx_sqr_up(tx: usize) -> usize {
    tx_size_sqr_up(tx)
}

/// `find_tx_size(w, h)`: the square transform that covers both dimensions.
pub fn find_tx_size(w: usize, h: usize) -> usize {
    let mut wl = 0usize;
    while (1usize << wl) < w {
        wl += 1;
    }
    let mut hl = 0usize;
    while (1usize << hl) < h {
        hl += 1;
    }
    wl.max(hl).min(6)
}

/// `get_plane_residual_size()`.
pub fn plane_residual_size(bs: usize, plane: usize, subx: usize, suby: usize) -> usize {
    let sx = if plane > 0 { subx } else { 0 };
    let sy = if plane > 0 { suby } else { 0 };
    subsampled_size(bs, sx, sy)
}

/// `get_tx_size(plane, txSz)`; `MiSize` is passed explicitly.
pub fn plane_tx_size(plane: usize, tx: usize, mi_size: usize, subx: usize, suby: usize) -> usize {
    if plane == 0 {
        return tx;
    }
    let uv = max_tx_size_rect(plane_residual_size(mi_size, plane, subx, suby));
    if tx_w(uv) == 64 || tx_h(uv) == 64 {
        if tx_w(uv) == 16 {
            return 17; // TX_16X32
        }
        if tx_h(uv) == 16 {
            return 18; // TX_32X16
        }
        return 3; // TX_32X32
    }
    uv
}
