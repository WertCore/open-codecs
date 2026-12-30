//! Coefficient scans with everything the contexts of section 8.3.2 derive
//! from the position of a coefficient worked out beforehand.

use std::sync::OnceLock;

use crate::constants::*;
use crate::geom::*;
use crate::scans::*;
use crate::tables::{COEFF_BASE_CTX_OFFSET, COEFF_BASE_POS_CTX_OFFSET};

/// Row length of the padded level buffer: 32 columns and four that stay zero,
/// so that contexts need not check for the right edge.
pub const LEVEL_STRIDE: usize = 36;

#[derive(Clone, Copy)]
pub struct Step {
    /// Position in the padded level buffer.
    pub at: u16,
    /// Position in [`crate::itx::Coefs`].
    pub place: u16,
    /// All ones if the coefficient read just before, the next one of the scan,
    /// is a neighbour that counts for the contexts of this one.
    pub follows: u16,
    /// Offsets of the `coeff_base` and `coeff_br` contexts.
    pub base: u8,
    pub range: u8,
    /// Rows and columns that hold every position up to this one.
    pub rows: u8,
    pub cols: u8,
}

/// The scan of a transform size for one transform class.
pub fn scan(size: usize, class: usize) -> &'static [Step] {
    type Table = OnceLock<Box<[Step]>>;
    #[allow(clippy::declare_interior_mutable_const)] // Only to fill the array.
    const EMPTY: [Table; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    static TABLES: [[Table; 3]; TX_SIZES_ALL] = [EMPTY; TX_SIZES_ALL];
    TABLES[size][class].get_or_init(|| {
        let adjusted = adjusted_tx_size(size);
        let log2 = tx_w_log2(adjusted);
        let (mut rows, mut cols) = (0, 0);
        let order = order(size, class);
        order
            .iter()
            .enumerate()
            .map(|(i, &raster)| {
                let (row, col) = (raster as usize >> log2, raster as usize & ((1 << log2) - 1));
                rows = rows.max(row + 1);
                cols = cols.max(col + 1);
                let base = match class {
                    // The first position has context 0 whatever its neighbours.
                    TX_CLASS_2D => COEFF_BASE_CTX_OFFSET[size][row.min(4)][col.min(4)],
                    TX_CLASS_VERT => COEFF_BASE_POS_CTX_OFFSET[row.min(2)],
                    _ => COEFF_BASE_POS_CTX_OFFSET[col.min(2)],
                };
                let near = match class {
                    TX_CLASS_2D => row < 2 && col < 2,
                    TX_CLASS_HORIZ => col == 0,
                    _ => row == 0,
                };
                Step {
                    at: (row * LEVEL_STRIDE + col) as u16,
                    place: (col * 32 + row) as u16,
                    follows: {
                        // One further in the direction of the scan.
                        let next = order.get(i + 1).map(|&next| next as usize);
                        let neighbour = match class {
                            TX_CLASS_VERT if col + 1 < 1 << log2 => Some(raster as usize + 1),
                            TX_CLASS_HORIZ if row + 1 < tx_h(adjusted) => {
                                Some(raster as usize + (1 << log2))
                            }
                            _ => None,
                        };
                        if next.is_some() && next == neighbour {
                            u16::MAX
                        } else {
                            0
                        }
                    },
                    base: base as u8,
                    range: if raster == 0 {
                        0
                    } else if near {
                        7
                    } else {
                        14
                    },
                    rows: rows as u8,
                    cols: cols as u8,
                }
            })
            .collect()
    })
}

fn order(size: usize, class: usize) -> &'static [u16] {
    match (class, size) {
        (TX_CLASS_VERT, TX_4X4) => &MROW_SCAN_4X4,
        (TX_CLASS_VERT, TX_8X8) => &MROW_SCAN_8X8,
        (TX_CLASS_VERT, TX_16X16) => &MROW_SCAN_16X16,
        (TX_CLASS_VERT, TX_4X8) => &MROW_SCAN_4X8,
        (TX_CLASS_VERT, TX_8X4) => &MROW_SCAN_8X4,
        (TX_CLASS_VERT, TX_8X16) => &MROW_SCAN_8X16,
        (TX_CLASS_VERT, TX_16X8) => &MROW_SCAN_16X8,
        (TX_CLASS_VERT, TX_4X16) => &MROW_SCAN_4X16,
        (TX_CLASS_VERT, TX_16X4) => &MROW_SCAN_16X4,
        (TX_CLASS_HORIZ, TX_4X4) => &MCOL_SCAN_4X4,
        (TX_CLASS_HORIZ, TX_8X8) => &MCOL_SCAN_8X8,
        (TX_CLASS_HORIZ, TX_16X16) => &MCOL_SCAN_16X16,
        (TX_CLASS_HORIZ, TX_4X8) => &MCOL_SCAN_4X8,
        (TX_CLASS_HORIZ, TX_8X4) => &MCOL_SCAN_8X4,
        (TX_CLASS_HORIZ, TX_8X16) => &MCOL_SCAN_8X16,
        (TX_CLASS_HORIZ, TX_16X8) => &MCOL_SCAN_16X8,
        (TX_CLASS_HORIZ, TX_4X16) => &MCOL_SCAN_4X16,
        (TX_CLASS_HORIZ, TX_16X4) => &MCOL_SCAN_16X4,
        // One-dimensional transforms stop at 16 samples, so everything else
        // uses the default order; 64-point sizes that of their coded part.
        (_, TX_4X4) => &DEFAULT_SCAN_4X4,
        (_, TX_8X8) => &DEFAULT_SCAN_8X8,
        (_, TX_16X16) => &DEFAULT_SCAN_16X16,
        (_, TX_4X8) => &DEFAULT_SCAN_4X8,
        (_, TX_8X4) => &DEFAULT_SCAN_8X4,
        (_, TX_8X16) => &DEFAULT_SCAN_8X16,
        (_, TX_16X8) => &DEFAULT_SCAN_16X8,
        (_, TX_16X32) | (_, TX_16X64) => &DEFAULT_SCAN_16X32,
        (_, TX_32X16) | (_, TX_64X16) => &DEFAULT_SCAN_32X16,
        (_, TX_4X16) => &DEFAULT_SCAN_4X16,
        (_, TX_16X4) => &DEFAULT_SCAN_16X4,
        (_, TX_8X32) => &DEFAULT_SCAN_8X32,
        (_, TX_32X8) => &DEFAULT_SCAN_32X8,
        _ => &DEFAULT_SCAN_32X32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scan_visits_its_block_once() {
        for size in 0..TX_SIZES_ALL {
            for class in 0..3 {
                let steps = scan(size, class);
                let area = tx_w(adjusted_tx_size(size)) * tx_h(adjusted_tx_size(size));
                assert_eq!(steps.len(), area, "size {size}");
                let mut seen = vec![false; area];
                for step in steps {
                    let (row, col) = (step.place as usize & 31, step.place as usize >> 5);
                    let raster = row * tx_w(adjusted_tx_size(size)) + col;
                    assert!(!std::mem::replace(&mut seen[raster], true));
                }
                assert_eq!(steps[0].place, 0);
            }
        }
    }
}
