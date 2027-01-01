//! The symbols of one SILK frame (RFC 6716, section 4.2.7).

use super::lsf::{self, Codebook};
use super::tables as t;
use crate::range::RangeDecoder;

/// The most samples of a frame: 20 ms at 16 kHz.
pub const MOST_SAMPLES: usize = 320;
pub const MOST_SUBFRAMES: usize = 4;

/// The distribution of the pitch contours, and the lag offsets of each.
type Contour = (&'static [u8], fn(usize) -> &'static [i8]);

/// What depends on the audio bandwidth.
pub struct Band {
    /// In kHz.
    pub rate: usize,
    pub lsf: &'static Codebook,
    lag_low: &'static [u8],
    /// For 10 and 20 ms.
    contours: [Contour; 2],
}

static NB: Band = Band {
    rate: 8,
    lsf: &lsf::NARROW,
    lag_low: &t::LAG_LOW_NB,
    contours: [
        (&t::CONTOUR_NARROW_10, |i| &t::OFFSETS_NARROW_10[i]),
        (&t::CONTOUR_NARROW_20, |i| &t::OFFSETS_NARROW_20[i]),
    ],
};

static MB: Band = Band {
    rate: 12,
    lag_low: &t::LAG_LOW_MB,
    lsf: &lsf::NARROW,
    contours: WB.contours,
};

static WB: Band = Band {
    rate: 16,
    lag_low: &t::LAG_LOW_WB,
    lsf: &lsf::WIDE,
    contours: [
        (&t::CONTOUR_WIDE_10, |i| &t::OFFSETS_WIDE_10[i]),
        (&t::CONTOUR_WIDE_20, |i| &t::OFFSETS_WIDE_20[i]),
    ],
};

impl Band {
    pub fn of_rate(rate: usize) -> &'static Band {
        match rate {
            8 => &NB,
            12 => &MB,
            _ => &WB,
        }
    }

    /// Samples in 5 ms.
    pub fn subframe(&self) -> usize {
        self.rate * 5
    }
}

/// What a frame can build on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Coding {
    /// Nothing: the first one, or after one that was not coded.
    Alone,
    /// The same, but the LTP state is known to be silent.
    AloneAfterSilence,
    /// The frame before, in the same packet.
    Following,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    Inactive,
    Unvoiced,
    Voiced,
}

/// The pitch predictor of a voiced frame.
#[derive(Clone, Copy, Default)]
pub struct Pitch {
    pub lags: [usize; MOST_SUBFRAMES],
    /// In Q7.
    pub filters: [[i8; 5]; MOST_SUBFRAMES],
    /// In Q14.
    pub scale: i32,
}

/// What a frame says apart from its excitation.
pub struct Parameters {
    pub signal: Signal,
    high_offset: bool,
    /// Whether the first gain stands for itself.
    pub absolute_gain: bool,
    pub gains: [u8; MOST_SUBFRAMES],
    pub lsf: lsf::Indices,
    /// Quarters of the new frequencies in the first half of the frame.
    pub interpolation: i32,
    pub pitch: Pitch,
    seed: u32,
}

impl Parameters {
    /// `lag` is the primary lag of the last frame of the same kind, if that was
    /// voiced, and then of this one.
    pub fn read(
        range: &mut RangeDecoder,
        band: &Band,
        subframes: usize,
        active: bool,
        coding: Coding,
        lag: &mut Option<i32>,
    ) -> Parameters {
        let kind = range.symbol(&t::FRAME_TYPE[active as usize]);
        let signal = [Signal::Inactive, Signal::Unvoiced, Signal::Voiced][kind / 2];

        let absolute_gain = coding != Coding::Following;
        let mut gains = [0; MOST_SUBFRAMES];
        for (k, gain) in gains[..subframes].iter_mut().enumerate() {
            *gain = if k == 0 && absolute_gain {
                let high = range.symbol(&t::GAIN_HIGH[signal as usize]);
                high << 3 | range.symbol(&[32; 8])
            } else {
                range.symbol(&t::GAIN_DELTA)
            } as u8;
        }

        let lsf = band.lsf.read(range, signal == Signal::Voiced);
        let interpolation = match subframes {
            4 => range.symbol(&t::LSF_INTERPOLATION) as i32,
            _ => 4,
        };
        let mut pitch = Pitch::default();
        if signal == Signal::Voiced {
            let before = lag.filter(|_| coding == Coding::Following);
            let primary = read_lag(range, band, before);
            *lag = Some(primary);
            pitch.read(range, band, subframes, primary, coding);
        } else {
            *lag = None;
        }
        Parameters {
            signal,
            high_offset: kind & 1 != 0,
            absolute_gain,
            gains,
            lsf,
            interpolation,
            pitch,
            seed: range.symbol(&[64; 4]) as u32,
        }
    }

    /// The excitation in Q14 (sections 4.2.7.8 and 4.2.7.8.6). `samples` are those
    /// of the frame.
    pub fn read_excitation(&self, range: &mut RangeDecoder, samples: &mut [i32]) {
        let voiced = self.signal == Signal::Voiced;
        let level = range.symbol(&t::RATE_LEVEL[voiced as usize]);
        let count = samples.len().div_ceil(16);
        let mut blocks = [(0usize, 0u32); MOST_SAMPLES / 16];
        for (pulses, low_bits) in &mut blocks[..count] {
            *pulses = range.symbol(&t::PULSES[level]);
            while *pulses == 17 {
                *low_bits += 1;
                *pulses = range.symbol(&t::PULSES[if *low_bits < 10 { 9 } else { 10 }]);
            }
        }
        // 10 ms in MB end in the middle of a block.
        let mut values = [[0i32; 16]; MOST_SAMPLES / 16];
        let values = &mut values[..count];
        for (block, &(pulses, _)) in values.iter_mut().zip(&blocks) {
            split(range, block, pulses, &t::SPLIT);
        }
        for (block, &(_, low_bits)) in values.iter_mut().zip(&blocks) {
            for value in block.iter_mut().filter(|_| low_bits > 0) {
                for _ in 0..low_bits {
                    *value = *value << 1 | range.symbol(&t::LOW_BIT) as i32;
                }
            }
        }
        let signs = &t::NEGATIVE[self.signal as usize][self.high_offset as usize];
        for (block, &(pulses, _)) in values.iter_mut().zip(&blocks) {
            let negative = signs[pulses.min(6)];
            for value in block.iter_mut().filter(|value| **value != 0) {
                if range.symbol(&[negative, (256 - u32::from(negative)) as u8]) == 0 {
                    *value = -*value;
                }
            }
        }

        let offset = t::OFFSET[self.signal as usize][self.high_offset as usize];
        let mut seed = self.seed;
        for (sample, &value) in samples.iter_mut().zip(values.iter().flatten()) {
            let level = (value << 8) - value.signum() * 20 + offset;
            seed = seed.wrapping_mul(196_314_165).wrapping_add(907_633_515);
            // From Q23 of full scale, which is Q8 of a sample, to Q14.
            *sample = if seed >> 31 != 0 { -level } else { level } << 6;
            seed = seed.wrapping_add(value as u32);
        }
    }
}

/// Section 4.2.7.6.1.
fn read_lag(range: &mut RangeDecoder, band: &Band, before: Option<i32>) -> i32 {
    if let Some(before) = before {
        let delta = range.symbol(&t::LAG_DELTA) as i32;
        if delta != 0 {
            return before + delta - 9;
        }
    }
    let high = range.symbol(&t::LAG_HIGH);
    let low = range.symbol(band.lag_low);
    (high * band.rate / 2 + low + 2 * band.rate) as i32
}

impl Pitch {
    fn read(
        &mut self,
        range: &mut RangeDecoder,
        band: &Band,
        subframes: usize,
        primary: i32,
        coding: Coding,
    ) {
        let (distribution, offsets) = band.contours[(subframes == 4) as usize];
        let offsets = offsets(range.symbol(distribution));
        let (least, most) = (2 * band.rate as i32, 18 * band.rate as i32);
        for (lag, &offset) in self.lags.iter_mut().zip(offsets) {
            *lag = (primary + i32::from(offset)).clamp(least, most) as usize;
        }
        let periodicity = range.symbol(&t::PERIODICITY);
        for filter in &mut self.filters[..subframes] {
            *filter = match periodicity {
                0 => t::LTP_FILTERS_0[range.symbol(&t::LTP_INDEX_0)],
                1 => t::LTP_FILTERS_1[range.symbol(&t::LTP_INDEX_1)],
                _ => t::LTP_FILTERS_2[range.symbol(&t::LTP_INDEX_2)],
            };
        }
        self.scale = match coding {
            Coding::Alone => [15565, 12288, 8192][range.symbol(&t::LTP_SCALE)],
            _ => 15565,
        };
    }
}

/// Puts pulses into `samples`, half by half (section 4.2.7.8.3).
fn split(range: &mut RangeDecoder, samples: &mut [i32], pulses: usize, tables: &[[[u8; 17]; 16]]) {
    if pulses == 0 {
        return;
    }
    let Some((table, rest)) = tables.split_first() else {
        samples[0] = pulses as i32;
        return;
    };
    let left = range.symbol(&table[pulses - 1]);
    let (a, b) = samples.split_at_mut(samples.len() / 2);
    split(range, a, left, rest);
    split(range, b, pulses - left, rest);
}
