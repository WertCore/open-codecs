//! Alias reduction, short block reordering and the IMDCT.
//!
//! Layer III codes the spectrum as 32 subbands of 18 lines.  A long block runs
//! one 18-point inverse MDCT per subband and overlaps the second half of the
//! 36 results with the next granule.  A short block splits the 18 lines into
//! three 6-point windows that overlap inside the granule.
//!
//! Short blocks arrive in scalefactor band order, one band at a time and three
//! windows per band; the IMDCT wants them line by line with the three windows
//! adjacent, so `reorder` transposes each band.

use std::sync::OnceLock;

use crate::bands::{row, short_offsets, SHORT_WIDTHS};
use crate::header::FrameHeader;
use crate::side_info::{BlockType, GranuleInfo};

/// Subband samples produced per granule.
pub const SUBBAND_SAMPLES: usize = 32 * 18;

struct Tables {
    /// `cos(pi/72 * (2i + 1 + 18) * (2k + 1))`, the 18-point IMDCT basis.
    long_basis: [[f64; 18]; 36],
    /// `cos(pi/24 * (2i + 1 + 6) * (2k + 1))`, the 6-point IMDCT basis.
    short_basis: [[f64; 6]; 12],
    window_long: [f64; 36],
    window_start: [f64; 36],
    window_stop: [f64; 36],
    window_short: [f64; 12],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        use std::f64::consts::PI;
        let mut long_basis = [[0.0; 18]; 36];
        for (i, row) in long_basis.iter_mut().enumerate() {
            for (k, value) in row.iter_mut().enumerate() {
                *value = (PI / 72.0 * (2 * i + 1 + 18) as f64 * (2 * k + 1) as f64).cos();
            }
        }
        let mut short_basis = [[0.0; 6]; 12];
        for (i, row) in short_basis.iter_mut().enumerate() {
            for (k, value) in row.iter_mut().enumerate() {
                *value = (PI / 24.0 * (2 * i + 1 + 6) as f64 * (2 * k + 1) as f64).cos();
            }
        }
        let mut window_long = [0.0; 36];
        let mut window_start = [0.0; 36];
        let mut window_stop = [0.0; 36];
        for i in 0..36 {
            let value = (PI / 36.0 * (i as f64 + 0.5)).sin();
            window_long[i] = value;
            window_start[i] = if i < 18 { value } else { 1.0 };
            window_stop[i] = if i < 18 { 1.0 } else { value };
        }
        let mut window_short = [0.0; 12];
        for (i, value) in window_short.iter_mut().enumerate() {
            *value = (PI / 12.0 * (i as f64 + 0.5)).sin();
        }
        Tables {
            long_basis,
            short_basis,
            window_long,
            window_start,
            window_stop,
            window_short,
        }
    })
}

/// Transpose the short blocks of a granule from band order to line order.
pub fn reorder(spectrum: &mut [f64; 576], header: &FrameHeader, info: &GranuleInfo) {
    if info.block_type != BlockType::Short {
        return;
    }
    let band_row = row(header);
    let offsets = short_offsets(band_row);
    let mut scratch = [0.0f64; 576];
    for band in info.short_start()..13 {
        let width = SHORT_WIDTHS[band_row][band] as usize;
        let start = offsets[band * 3] as usize;
        for line in 0..width {
            for window in 0..3 {
                scratch[start + line * 3 + window] = spectrum[start + window * width + line];
            }
        }
    }
    let start = offsets[info.short_start() * 3] as usize;
    spectrum[start..].copy_from_slice(&scratch[start..]);
}

/// Undo the aliasing that the 32-band filterbank introduces, one butterfly per
/// pair of adjacent subbands.
pub fn alias_reduce(spectrum: &mut [f64; 576], info: &GranuleInfo) {
    let boundaries = match info.block_type {
        BlockType::Short if info.mixed_block => 1,
        BlockType::Short => 0,
        _ => 31,
    };
    // 1 / sqrt(1 + c^2) and c / sqrt(1 + c^2) for the eight reflection
    // coefficients of ISO/IEC 11172-3 Table 3-B.9.
    const CS: [f64; 8] = [
        0.85749293, 0.88174200, 0.94962865, 0.98331459, 0.99551782, 0.99916056, 0.99989920,
        0.99999316,
    ];
    const CA: [f64; 8] = [
        0.51449576, 0.47173197, 0.31337745, 0.18191320, 0.09457419, 0.04096558, 0.01419856,
        0.00369997,
    ];
    for boundary in 0..boundaries {
        let lower = boundary * 18;
        let upper = lower + 18;
        for i in 0..8 {
            let u = spectrum[upper + i];
            let d = spectrum[lower + 17 - i];
            spectrum[upper + i] = u * CS[i] - d * CA[i];
            spectrum[lower + 17 - i] = u * CA[i] + d * CS[i];
        }
    }
}

/// Run the IMDCT over all 32 subbands, overlapping each granule with the
/// previous one.  `overlap` holds the second half of the previous block.
pub fn transform(
    spectrum: &[f64; 576],
    _header: &FrameHeader,
    info: &GranuleInfo,
    overlap: &mut [f64; SUBBAND_SAMPLES],
    out: &mut [f64; SUBBAND_SAMPLES],
) {
    let tables = tables();
    // A mixed block keeps its first 36 lines (two subbands) long.
    let short_from = if info.block_type == BlockType::Short {
        if info.mixed_block {
            2
        } else {
            0
        }
    } else {
        32
    };
    for subband in 0..32 {
        let base = subband * 18;
        if subband < short_from {
            let mut block = [0.0f64; 36];
            let mut input = [0.0f64; 18];
            input.copy_from_slice(&spectrum[base..base + 18]);
            let window = match info.block_type {
                BlockType::Start => &tables.window_start,
                BlockType::Stop => &tables.window_stop,
                _ => &tables.window_long,
            };
            imdct_long(&input, &tables.long_basis, window, &mut block);
            for index in 0..18 {
                out[base + index] = block[index] + overlap[base + index];
            }
            overlap[base..base + 18].copy_from_slice(&block[18..36]);
        } else {
            // A short block is three overlapping 12-point transforms, laid out
            // six samples apart.  Window `k` contributes its first six samples
            // to this granule and carries its last six into the next one, six
            // slots further round the 18 sample buffer.  The buffer therefore
            // rotates by one slot per granule rather than shifting wholesale,
            // which is what lets short and long granules share a slot.
            let mut windowed = [[0.0f64; 12]; 3];
            for (window, value) in windowed.iter_mut().enumerate() {
                let mut input = [0.0f64; 6];
                for (line, sample) in input.iter_mut().enumerate() {
                    *sample = spectrum[base + window + line * 3];
                }
                imdct_short(&input, &tables.short_basis, value);
                for (index, sample) in value.iter_mut().enumerate() {
                    *sample *= tables.window_short[index];
                }
            }
            let [a, b, c] = windowed;

            // Read the whole overlap before overwriting any of it.
            let carried = [&overlap[base..base + 18]];
            // Short windows sit six samples apart, so an output sample is a
            // cross-fade between one window's falling half and the next
            // window's rising half.  The granule's first six samples come
            // straight from the previous granule; the next six blend the first
            // window against the previous tail, which is tapered by the
            // reversed short window; the last six blend windows one and two.
            for index in 0..6 {
                out[base + index] = carried[0][index];
            }
            for index in 0..6 {
                let taper = (std::f64::consts::PI / 12.0 * (5.5 - index as f64)).sin();
                out[base + 6 + index] = a[index] + carried[0][6 + index] * taper;
            }
            for index in 0..6 {
                out[base + 12 + index] = b[index] + a[6 + index];
            }
            // The last window's halves are what the next granule reads.
            for index in 0..6 {
                overlap[base + index] = c[index];
            }
            for index in 0..6 {
                overlap[base + 6 + index] = c[6 + index];
            }
            for index in 12..18 {
                overlap[base + index] = 0.0;
            }
        }
    }
    invert_odd_subbands(out);
}

fn imdct_long(input: &[f64; 18], basis: &[[f64; 18]; 36], window: &[f64; 36], out: &mut [f64; 36]) {
    for i in 0..36 {
        let mut sum = 0.0;
        for k in 0..18 {
            if input[k] != 0.0 {
                sum += input[k] * basis[i][k];
            }
        }
        out[i] = sum * window[i];
    }
}

fn imdct_short(input: &[f64; 6], basis: &[[f64; 6]; 12], out: &mut [f64; 12]) {
    for i in 0..12 {
        let mut sum = 0.0;
        for k in 0..6 {
            sum += input[k] * basis[i][k];
        }
        out[i] = sum;
    }
}

/// The synthesis filterbank expects every other subband sample of an odd
/// subband negated (ISO/IEC 11172-3, 2.4.3.4.10.3).
fn invert_odd_subbands(samples: &mut [f64; SUBBAND_SAMPLES]) {
    let mut subband = 1;
    while subband < 32 {
        let base = subband * 18;
        for index in (1..18).step_by(2) {
            samples[base + index] = -samples[base + index];
        }
        subband += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> FrameHeader {
        FrameHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap()
    }

    #[test]
    fn reordering_turns_bands_into_lines() {
        let header = header();
        let info = GranuleInfo {
            block_type: BlockType::Short,
            ..Default::default()
        };
        let mut spectrum = [0.0f64; 576];
        // Band 0 at 44.1 kHz is four lines wide: put a ramp in each window.
        for window in 0..3 {
            for line in 0..4 {
                spectrum[window * 4 + line] = (window * 10 + line) as f64;
            }
        }
        reorder(&mut spectrum, &header, &info);
        // After the transpose, line 0 of the band holds the three windows.
        assert_eq!(&spectrum[0..3], &[0.0, 10.0, 20.0]);
        assert_eq!(&spectrum[3..6], &[1.0, 11.0, 21.0]);
    }

    #[test]
    fn alias_reduction_preserves_a_constant_pair() {
        let info = GranuleInfo::default();
        let mut spectrum = [0.0f64; 576];
        // A pure lower-subband line must not change a higher one.
        spectrum[18] = 0.0;
        spectrum[0] = 1.0;
        alias_reduce(&mut spectrum, &info);
        assert_eq!(spectrum[0], 1.0);
        assert_eq!(spectrum[17], 0.0);
    }

    #[test]
    fn alias_reduction_rotates_energy_between_neighbours() {
        let info = GranuleInfo::default();
        let mut spectrum = [0.0f64; 576];
        spectrum[17] = 1.0; // top line of subband 0
        spectrum[18] = 1.0; // bottom line of subband 1
        alias_reduce(&mut spectrum, &info);
        // The butterfly is orthogonal, so the pair's energy is unchanged.
        let before = 2.0;
        let after = spectrum[17] * spectrum[17] + spectrum[18] * spectrum[18];
        assert!((before - after).abs() < 1e-7);
        assert!((spectrum[17] - (0.51449576 + 0.85749293)).abs() < 1e-8);
        assert!((spectrum[18] - (0.85749293 - 0.51449576)).abs() < 1e-8);
    }

    #[test]
    fn short_blocks_do_not_alias_reduce() {
        let info = GranuleInfo {
            block_type: BlockType::Short,
            ..Default::default()
        };
        let mut spectrum = [0.0f64; 576];
        spectrum[17] = 1.0;
        spectrum[18] = 1.0;
        alias_reduce(&mut spectrum, &info);
        assert_eq!(spectrum[17], 1.0);
        assert_eq!(spectrum[18], 1.0);
    }

    #[test]
    fn an_empty_granule_repeats_the_previous_overlap() {
        let header = header();
        let info = GranuleInfo::default();
        let mut overlap = [0.0f64; SUBBAND_SAMPLES];
        overlap[0] = 0.5;
        let spectrum = [0.0f64; 576];
        let mut out = [0.0f64; SUBBAND_SAMPLES];
        transform(&spectrum, &header, &info, &mut overlap, &mut out);
        assert_eq!(out[0], 0.5);
        assert_eq!(overlap[0], 0.0);
    }

    #[test]
    fn the_windows_satisfy_their_boundaries() {
        let tables = tables();
        assert!((tables.window_long[0] - (std::f64::consts::PI / 72.0).sin()).abs() < 1e-12);
        assert_eq!(tables.window_start[18], 1.0);
        assert_eq!(tables.window_stop[17], 1.0);
        assert!((tables.window_short[11] - (std::f64::consts::PI * 11.5 / 12.0).sin()).abs() < 1e-12);
    }
}
