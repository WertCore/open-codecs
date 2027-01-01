//! The energy of the bands as powers of 2 (RFC 6716, section 4.3.2). The models
//! of the coarse energy are not in the prose, and follow `quant_bands.c` and
//! `laplace.c` of the appendix.

use super::allocation::{Allocation, MOST_FINE};
use super::tables::{BANDS, ENERGY_MODELS};
use super::Shape;
use crate::range::RangeDecoder;

/// The energy of each band of two channels.
pub type Energies = [[f32; BANDS]; 2];

/// What stands for no sound.
pub const SILENT: f32 = -28.0;

/// How much of the last frame, and of the change in the band below, is expected
/// for 2.5 to 20 ms, in Q15.
const FROM_LAST: [f32; 4] = [29440.0, 26112.0, 21248.0, 16384.0];
const FROM_BELOW: [f32; 4] = [30147.0, 22282.0, 12124.0, 6554.0];
const FROM_BELOW_ALONE: f32 = 4915.0;

pub fn read_coarse(range: &mut RangeDecoder, shape: &Shape, alone: bool, energies: &mut Energies) {
    let (last, below) = match alone {
        true => (0.0, FROM_BELOW_ALONE),
        false => (FROM_LAST[shape.lm], FROM_BELOW[shape.lm]),
    };
    let (last, below) = (last / 32768.0, below / 32768.0);
    let models = &ENERGY_MODELS[shape.lm][alone as usize];
    let mut changes = [0f32; 2];
    for band in shape.start..shape.end {
        for (energies, changed) in energies[..shape.channels].iter_mut().zip(&mut changes) {
            let change = match range.left() {
                15.. => read_laplace(range, models[band]),
                2.. => [0, -1, 1][range.symbol_of(&[2, 1, 1], 2)],
                1 => -(range.bit(1) as i32),
                _ => -1,
            } as f32;
            let energy = &mut energies[band];
            *energy = last * energy.max(-9.0) + *changed + change;
            *changed += change - below * change;
        }
    }
}

/// A change with a chance of 0 and a decay, in 256ths. Each number has a chance of
/// at least 1 in 32768, up to 16 in both directions.
fn read_laplace(range: &mut RangeDecoder, [zero, decay]: [u8; 2]) -> i32 {
    const TOTAL: u32 = 1 << 15;
    let (mut width, decay) = (u32::from(zero) << 7, u32::from(decay) << 6);
    let number = range.peek(TOTAL);
    let mut low = 0;
    let mut size = 0;
    if number >= width {
        // Each size has the negative number first, and then the positive.
        low = width;
        size = 1;
        width = (((TOTAL - 32 - width) * (16384 - decay)) >> 15) + 1;
        while width > 1 && number >= low + 2 * width {
            low += 2 * width;
            width = (((2 * width - 2) * decay) >> 15) + 1;
            size += 1;
        }
        if width <= 1 {
            let further = (number - low) >> 1;
            low += 2 * further;
            size += further as i32;
        }
        if number < low + width {
            size = -size;
        } else {
            low += width;
        }
    }
    range.take(low, (low + width).min(TOTAL), TOTAL);
    size
}

pub fn read_fine(
    range: &mut RangeDecoder,
    shape: &Shape,
    allocation: &Allocation,
    energies: &mut Energies,
) {
    for band in shape.start..shape.end {
        let bits = allocation.fine[band];
        if bits > 0 {
            for energies in &mut energies[..shape.channels] {
                let part = range.raw(bits as u32) as f32 + 0.5;
                energies[band] += part / (1 << bits) as f32 - 0.5;
            }
        }
    }
}

/// Uses bits that are left for one more bit of some bands.
pub fn read_last(
    range: &mut RangeDecoder,
    shape: &Shape,
    allocation: &Allocation,
    energies: &mut Energies,
) {
    let mut left = range.left();
    for second in [false, true] {
        for band in shape.start..shape.end {
            if left < shape.channels as i32 {
                return;
            }
            let bits = allocation.fine[band];
            if bits >= MOST_FINE || allocation.second[band] != second {
                continue;
            }
            for energies in &mut energies[..shape.channels] {
                let half = range.raw(1) as f32 - 0.5;
                energies[band] += half / (2 << bits) as f32;
                left -= 1;
            }
        }
    }
}
