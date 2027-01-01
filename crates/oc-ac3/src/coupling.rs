//! Channels that share their high frequencies (clause 6.4), and the same with other
//! bands and steps for the gains, enhanced coupling (clause E.2.5).

use std::ops::Range;

use crate::bits::Bits;
use crate::{Error, Result};

/// The sub-bands that by default continue the band before them, as bits
/// (Tables E.1.12 and E.1.13).
const DEFAULT: u32 = 0b11_1110_1101_0000_0000;
const DEFAULT_ENHANCED: u32 = 0b11_1011_1010_1010_0000_0000;

/// The most bands there can be.
const MAX_BANDS: usize = 22;

/// Where a sub-band starts. Enhanced ones are half as wide below bin 37.
fn first_bin(sub_band: usize, enhanced: bool) -> usize {
    match (enhanced, sub_band) {
        (false, n) => 37 + 12 * n,
        (true, n @ 0..=3) => 13 + 6 * n,
        (true, n) => 37 + 12 * (n - 4),
    }
}

pub struct Coupling {
    pub in_use: bool,
    pub channels: [bool; 5],
    enhanced: bool,
    /// What a frame has sent of the bands, for each kind.
    structure: [u32; 2],
    /// The bins where bands start, and after that where the last one ends.
    edges: [u8; MAX_BANDS + 1],
    bands: usize,
    gains: [[f32; MAX_BANDS]; 5],
    has_gains: [bool; 5],
    has_phases: bool,
    /// Bands that the second channel has upside down.
    phases: [bool; MAX_BANDS],
    /// The bit allocation has its start, and the exponents are for these bins.
    pub has_leak: bool,
    pub exps_for: Range<usize>,
}

impl Default for Coupling {
    fn default() -> Coupling {
        Coupling {
            in_use: false,
            channels: [false; 5],
            enhanced: false,
            structure: [DEFAULT, DEFAULT_ENHANCED],
            edges: [0; MAX_BANDS + 1],
            bands: 0,
            gains: [[0.0; MAX_BANDS]; 5],
            has_gains: [false; 5],
            has_phases: false,
            phases: [false; MAX_BANDS],
            has_leak: false,
            exps_for: 0..0,
        }
    }
}

impl Coupling {
    /// The bins of the coupling channel.
    pub fn bins(&self) -> Range<usize> {
        usize::from(self.edges[0])..usize::from(self.edges[self.bands])
    }

    /// The bins of each band, and what they are multiplied by for a channel.
    pub fn bands(&self, channel: usize) -> impl Iterator<Item = (Range<usize>, f32)> + '_ {
        let edges = self.edges.windows(2).take(self.bands);
        edges.enumerate().map(move |(band, edge)| {
            let gain = self.gains[channel][band];
            let is_turned = channel == 1 && self.has_phases && self.phases[band];
            let gain = if is_turned { -gain } else { gain };
            (usize::from(edge[0])..usize::from(edge[1]), gain)
        })
    }

    fn turn_off(&mut self) {
        self.in_use = false;
        self.channels = [false; 5];
        self.has_gains = [false; 5];
        self.has_phases = false;
        self.has_leak = false;
        self.exps_for = 0..0;
    }

    /// The strategy of AC-3, if there is a new one.
    pub fn read_strategy(&mut self, bits: &mut Bits, mode: u8, full: usize) -> Result<()> {
        if !bits.flag() {
            self.turn_off();
            return Ok(());
        }
        if mode < 2 {
            return Err(Error::Malformed("coupling without two channels for it"));
        }
        self.channels[..full].fill_with(|| bits.flag());
        self.has_phases = mode == 2 && bits.flag();
        let begin = bits.read(4) as usize;
        let end = bits.read(4) as usize + 3;
        self.set_bands(bits, begin, end, true)
    }

    /// The strategy of E-AC-3. `end` is where spectral extension starts.
    pub fn read_enhanced_strategy(
        &mut self,
        bits: &mut Bits,
        in_use: bool,
        mode: u8,
        full: usize,
        end: Option<usize>,
    ) -> Result<()> {
        if !in_use {
            self.turn_off();
            return Ok(());
        }
        let enhanced = bits.flag();
        if enhanced != self.enhanced {
            self.has_gains = [false; 5];
        }
        self.enhanced = enhanced;
        if mode == 2 {
            self.channels = [true, true, false, false, false];
        } else {
            self.channels[..full].fill_with(|| bits.flag());
        }
        self.has_phases = !enhanced && mode == 2 && bits.flag();
        let begin = bits.read(4) as usize;
        let begin = match begin {
            _ if !enhanced => begin,
            0..=2 => 2 * begin,
            3..=12 => begin + 2,
            _ => 2 * begin - 10,
        };
        let end = match end {
            // From bin 49 on, so that both kinds have a sub-band that ends there.
            Some(bin) => (bin - 37) / 12 + if enhanced { 4 } else { 0 },
            None => bits.read(4) as usize + if enhanced { 7 } else { 3 },
        };
        let is_sent = bits.flag();
        self.set_bands(bits, begin, end, is_sent)
    }

    fn set_bands(
        &mut self,
        bits: &mut Bits,
        begin: usize,
        end: usize,
        is_sent: bool,
    ) -> Result<()> {
        if begin >= end {
            return Err(Error::Malformed("coupling ends before it starts"));
        }
        if !self.channels.contains(&true) {
            return Err(Error::Malformed("coupling without a channel in it"));
        }
        self.in_use = true;
        for channel in 0..5 {
            self.has_gains[channel] &= self.channels[channel];
        }
        // The narrow sub-bands of enhanced coupling and those up to number 8 are
        // never joined (clause E.1.3.3.19).
        let first = if self.enhanced { begin.max(8) } else { begin } + 1;
        let structure = &mut self.structure[usize::from(self.enhanced)];
        // The first one always starts a band, also for a later block that goes lower and
        // has no structure of its own.
        *structure &= !(1 << begin);
        if is_sent {
            for sub_band in first..end {
                *structure = *structure & !(1 << sub_band) | bits.read(1) << sub_band;
            }
        }
        self.bands = 0;
        for sub_band in begin..end {
            if sub_band < first || *structure >> sub_band & 1 == 0 {
                self.edges[self.bands] = first_bin(sub_band, self.enhanced) as u8;
                self.bands += 1;
            }
        }
        self.edges[self.bands] = first_bin(end, self.enhanced) as u8;
        Ok(())
    }

    pub fn read_coordinates(&mut self, bits: &mut Bits, enhanced: bool, full: usize) -> Result<()> {
        if self.enhanced {
            self.read_enhanced_coordinates(bits, full);
            return Ok(());
        }
        let mut is_any_new = false;
        for channel in 0..full {
            if !self.channels[channel] {
                continue;
            }
            let implied = enhanced && !self.has_gains[channel];
            if implied || bits.flag() {
                let master = 3 * bits.read(2);
                for gain in &mut self.gains[channel][..self.bands] {
                    let (exp, mantissa) = (bits.read(4), bits.read(4));
                    let mantissa = match exp {
                        15 => mantissa as f32 / 16.0,
                        _ => (mantissa + 16) as f32 / 32.0,
                    };
                    *gain = mantissa * 8.0 / (1u32 << (exp + master)) as f32;
                }
                self.has_gains[channel] = true;
                is_any_new = true;
            } else if !self.has_gains[channel] {
                return Err(Error::Malformed("coupling starts without coordinates"));
            }
        }
        if self.has_phases && is_any_new {
            self.phases[..self.bands].fill_with(|| bits.flag());
        }
        Ok(())
    }

    /// V1.2.1 of the specification had an angle and a measure of chaos for each band.
    /// Since then they are reserved, and the decoder skips them.
    fn read_enhanced_coordinates(&mut self, bits: &mut Bits, full: usize) {
        bits.skip(1);
        let mut is_first = true;
        for channel in 0..full {
            if !self.channels[channel] {
                continue;
            }
            let (new_gains, reserved) = match self.has_gains[channel] {
                false => (true, !is_first),
                true => (bits.flag(), !is_first && bits.flag()),
            };
            if new_gains {
                for gain in &mut self.gains[channel][..self.bands] {
                    *gain = amplitude(bits.read(5));
                }
            }
            if reserved {
                bits.skip(9 * self.bands);
            }
            if !is_first {
                bits.skip(1);
            }
            self.has_gains[channel] = true;
            is_first = false;
        }
    }
}

/// Table E.2.10: steps of 1.5 dB, rounded to 32nds of a power of 2.
fn amplitude(code: u32) -> f32 {
    match code {
        0 => 1.0,
        31 => 0.0,
        _ => {
            let mantissa = [0x1b, 0x17, 0x13, 0x10][(code as usize - 1) % 4];
            mantissa as f32 / 32.0 / (1u32 << ((code - 1) / 4)) as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amplitudes_fall_by_a_step_and_a_half() {
        for code in 0..30 {
            let step = 20.0 * (amplitude(code + 1) / amplitude(code)).log10();
            assert!((-1.8..-1.2).contains(&step), "{code}: {step}");
        }
        // Table E.2.10
        assert_eq!(amplitude(5), 27.0 / 64.0);
        assert_eq!(amplitude(30), 23.0 / 4096.0);
    }

    #[test]
    fn bands_join_sub_bands() {
        let mut coupling = Coupling::default();
        // In use, both channels, no phases, from 1 to 5: 0, 1, 1, 0 after the first.
        let data = [0b1110_0001, 0b0011_0110, 0];
        let mut bits = Bits::new(&data);
        coupling.read_strategy(&mut bits, 2, 2).unwrap();
        assert_eq!(bits.position(), 16);
        assert_eq!(&coupling.edges[..=coupling.bands], &[49, 61, 97, 109]);
        assert_eq!(coupling.bins(), 49..109);
    }

    #[test]
    fn enhanced_sub_bands_cover_the_bins() {
        // Table E.2.9
        let starts = [
            13, 19, 25, 31, 37, 49, 61, 73, 85, 97, 109, 121, 133, 145, 157, 169, 181, 193, 205,
            217, 229, 241, 253,
        ];
        for (sub_band, start) in starts.into_iter().enumerate() {
            assert_eq!(first_bin(sub_band, true), start);
        }
    }
}
