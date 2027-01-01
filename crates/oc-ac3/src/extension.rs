//! Spectral extension: high frequencies made from lower ones and noise (clause E.2.6).

use crate::bits::Bits;
use crate::noise::{Noise, LANES, UNIT};
use crate::{Error, Result};

/// The sub-bands that by default continue the band before them, as bits
/// (Table E.1.10).
const DEFAULT: u32 = 0b1_0101_0101_0000_0000;

const MAX_BANDS: usize = 17;

/// Where a sub-band starts (Table E.2.11).
fn first_bin(sub_band: usize) -> usize {
    25 + 12 * sub_band
}

/// What a channel has for each band: how much of the lower frequencies and of noise.
#[derive(Clone, Copy, Default)]
struct Channel {
    in_use: bool,
    has_gains: bool,
    signal: [f32; MAX_BANDS],
    noise: [f32; MAX_BANDS],
    /// `spxattencod`
    attenuation: Option<u8>,
}

pub struct Extension {
    in_use: bool,
    /// Sub-bands: the first that is copied, the first that is made, and the end.
    source: usize,
    begin: usize,
    end: usize,
    structure: u32,
    /// The bins where bands start, and after that where the last one ends.
    edges: [u8; MAX_BANDS + 1],
    bands: usize,
    channels: [Channel; 5],
}

impl Default for Extension {
    fn default() -> Extension {
        Extension {
            in_use: false,
            source: 0,
            begin: 0,
            end: 0,
            structure: DEFAULT,
            edges: [0; MAX_BANDS + 1],
            bands: 0,
            channels: Default::default(),
        }
    }
}

impl Extension {
    pub fn set_attenuation(&mut self, channel: usize, code: Option<u8>) {
        self.channels[channel].attenuation = code;
    }

    /// The first bin that is made, if any.
    pub fn start(&self) -> Option<usize> {
        self.in_use.then(|| first_bin(self.begin))
    }

    /// The same for a channel, which can be without.
    pub fn start_of(&self, channel: usize) -> Option<usize> {
        self.start().filter(|_| self.channels[channel].in_use)
    }

    pub fn read_strategy(&mut self, bits: &mut Bits, mode: u8, full: usize) -> Result<()> {
        self.in_use = bits.flag();
        for channel in &mut self.channels[..full] {
            channel.in_use = self.in_use && (mode == 1 || bits.flag());
            channel.has_gains &= channel.in_use;
        }
        if !self.in_use {
            return Ok(());
        }
        self.source = bits.read(2) as usize;
        let (begin, end) = (bits.read(3) as usize, bits.read(3) as usize);
        self.begin = if begin < 6 { begin + 2 } else { 2 * begin - 3 };
        self.end = if end < 3 { end + 5 } else { 2 * end + 3 };
        if self.begin >= self.end {
            return Err(Error::Malformed("spectral extension ends before it starts"));
        }
        if self.source >= self.begin {
            return Err(Error::Malformed("spectral extension has nothing to copy"));
        }
        if bits.flag() {
            for sub_band in self.begin + 1..self.end {
                let bit = bits.read(1);
                self.structure = self.structure & !(1 << sub_band) | bit << sub_band;
            }
        }
        self.bands = 0;
        for sub_band in self.begin..self.end {
            if sub_band == self.begin || self.structure >> sub_band & 1 == 0 {
                self.edges[self.bands] = first_bin(sub_band) as u8;
                self.bands += 1;
            }
        }
        self.edges[self.bands] = first_bin(self.end) as u8;
        Ok(())
    }

    fn band(&self, band: usize) -> std::ops::Range<usize> {
        usize::from(self.edges[band])..usize::from(self.edges[band + 1])
    }

    pub fn read_coordinates(&mut self, bits: &mut Bits, full: usize) {
        for number in 0..full {
            let mut channel = self.channels[number];
            if !channel.in_use || (channel.has_gains && !bits.flag()) {
                continue;
            }
            let offset = bits.read(5) as f32 / 32.0;
            let master = 3 * bits.read(2);
            for band in 0..self.bands {
                let (exp, mantissa) = (bits.read(4), bits.read(2));
                let mantissa = match exp {
                    15 => mantissa as f32 / 4.0,
                    _ => (mantissa + 4) as f32 / 8.0,
                };
                let gain = mantissa * 32.0 / (1u32 << (exp + master)) as f32;
                let bins = self.band(band);
                let middle = (bins.start + bins.end) as f32 / 2.0;
                let ratio = middle / first_bin(self.end) as f32 - offset;
                let ratio = ratio.clamp(0.0, 1.0);
                channel.noise[band] = gain * ratio.sqrt();
                channel.signal[band] = gain * (1.0 - ratio).sqrt();
            }
            channel.has_gains = true;
            self.channels[number] = channel;
        }
    }

    /// Makes the high frequencies of a channel.
    pub fn apply(&self, channel: usize, coefs: &mut [f32; 256], noise: &mut Noise) {
        let channel = &self.channels[channel];
        if !self.in_use || !channel.in_use {
            return;
        }
        let (source, end) = (first_bin(self.source), first_bin(self.begin));
        let mut from = source;
        let mut levels = [0.0; MAX_BANDS];
        // Where what is copied does not go on from what is before it.
        let mut is_seam = [false; MAX_BANDS];
        is_seam[0] = true;
        for band in 0..self.bands {
            let bins = self.band(band);
            if from + bins.len() > end {
                from = source;
                is_seam[band] = true;
            }
            let (mut energy, size) = (0.0, bins.len());
            for bin in bins {
                if from == end {
                    from = source;
                }
                coefs[bin] = coefs[from];
                energy += coefs[bin] * coefs[bin];
                from += 1;
            }
            levels[band] = (energy / size as f32).sqrt();
        }
        if let Some(code) = channel.attenuation {
            // Table E.2.12
            let gain = |n: u32| 2f64.powf(f64::from((u32::from(code) + 1) * n) / -15.0) as f32;
            let gains = [gain(1), gain(2), gain(3), gain(2), gain(1)];
            for band in (0..self.bands).filter(|&band| is_seam[band]) {
                let first = self.band(band).start - 2;
                for (coef, gain) in coefs[first..].iter_mut().zip(gains) {
                    *coef *= gain;
                }
            }
        }
        for (band, level) in levels.iter().enumerate().take(self.bands) {
            let signal = channel.signal[band];
            for coefs in coefs[self.band(band)].chunks_mut(LANES) {
                let random = noise.next(UNIT * channel.noise[band] * level);
                for (coef, random) in coefs.iter_mut().zip(random) {
                    *coef = *coef * signal + random;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_in_turns_and_keeps_the_level() {
        let mut extension = Extension::default();
        // In use for one channel, from sub-band 1 to 2, up to 7: with the default
        // bands five of 12 bins, each from the same 12.
        let data = [0b1010_0001, 0b0000_0000, 0, 0, 0, 0, 0];
        let mut bits = Bits::new(&data);
        extension.read_strategy(&mut bits, 1, 1).unwrap();
        assert_eq!(
            (extension.source, extension.begin, extension.end),
            (1, 2, 7)
        );
        assert_eq!(extension.bands, 5);
        extension.read_coordinates(&mut bits, 1);
        let mut coefs = [0.0; 256];
        for (n, coef) in coefs[37..49].iter_mut().enumerate() {
            *coef = (n as f32 - 5.5) / 64.0;
        }
        let energy = |coefs: &[f32]| coefs.iter().map(|x| x * x).sum::<f32>();
        // Without noise first.
        for channel in &mut extension.channels {
            channel.noise = [0.0; MAX_BANDS];
            channel.signal = [1.0; MAX_BANDS];
        }
        let mut plain = coefs;
        extension.apply(0, &mut plain, &mut Noise::new());
        for bins in [49..61, 61..73, 73..85, 85..97, 97..109] {
            assert_eq!(plain[bins], coefs[37..49]);
        }
        assert_eq!(plain[109], 0.0);
        extension.channels[0].signal = [0.0; MAX_BANDS];
        extension.channels[0].noise = [1.0; MAX_BANDS];
        let (mut noise, mut sum) = (Noise::new(), 0.0);
        for _ in 0..200 {
            let mut random = coefs;
            extension.apply(0, &mut random, &mut noise);
            sum += energy(&random[49..109]);
        }
        let ratio = sum / 200.0 / energy(&plain[49..109]);
        assert!((ratio - 1.0).abs() < 0.03, "{ratio}");
    }
}
