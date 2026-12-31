//! From lossless residuals to PCM (clauses 8.1 and 8.6.2): adds the decoded
//! core, then takes embedded downmixes apart.

use crate::xll::Set;
use crate::{layout, Error};

/// Integer PCM of the core channels, as the lossless encoder had it.
pub struct CorePcm {
    pub speakers: Vec<u32>,
    pub samples: Vec<Vec<f64>>,
    pub sample_rate: u32,
}

pub struct Output {
    pub speakers: Vec<u32>,
    pub samples: Vec<Vec<i32>>,
    pub sample_rate: u32,
    pub bits: u32,
}

/// Puts the channel sets of a frame together. Sets that replace another one
/// and are not active are left out.
pub fn assemble(sets: Vec<Set>, core: Option<&CorePcm>) -> Result<Output, Error> {
    let mut sets: Vec<Set> = sets.into_iter().filter(|set| set.header.active).collect();
    let Some(first) = sets.first() else {
        return Err(Error::Malformed("XLL frame without an active channel set"));
    };
    let rate = first.header.band_rate();
    let bits = sets.iter().map(|set| set.header.width).max().unwrap_or(24);
    let mut out = Output {
        speakers: Vec::new(),
        samples: Vec::new(),
        sample_rate: rate,
        bits,
    };
    let scales = core_scales(&sets);
    for set in &mut sets {
        let header = &set.header;
        if header.band_rate() != rate || header.interpolation != 1 {
            return Err(Error::Unsupported(
                "XLL channel sets with different sampling frequencies",
            ));
        }
        if header.resolution != bits {
            return Err(Error::Unsupported(
                "XLL channel sets of different bit widths",
            ));
        }
        let speakers = match header.speakers {
            Some(mask) => layout::from_single_mask(mask),
            None => return Err(Error::Unsupported("XLL channels without a speaker mask")),
        };
        if speakers.len() != header.channels {
            return Err(Error::Malformed("XLL speaker mask"));
        }
        for (ch, samples) in set.samples.iter_mut().enumerate() {
            if header.independent >> ch & 1 == 0 {
                let scale = scales[out.samples.len() + ch];
                let shift = 24 - header.resolution;
                add_core(samples, speakers[ch], scale, shift, rate, core)?;
            }
        }
        if header.embedded && !header.primary {
            if header.downmix.len() > out.samples.len() {
                return Err(Error::Malformed("XLL downmix targets"));
            }
            for (target, samples) in header.downmix.iter().zip(&mut out.samples) {
                undo_downmix(samples, target.inverse_scale, &target.gains, &set.samples);
            }
        }
        out.speakers.extend(speakers);
        out.samples.append(&mut set.samples);
    }
    let limit = 1 << (bits - 1);
    for v in out.samples.iter_mut().flatten() {
        *v = (*v).clamp(-limit, limit - 1);
    }
    Ok(out)
}

/// Adds the core channel at the same place, multiplied by `scale` (Q16) and
/// rounded to the resolution of the lossless signal.
fn add_core(
    samples: &mut [i32],
    speaker: u32,
    scale: i64,
    shift: u32,
    rate: u32,
    core: Option<&CorePcm>,
) -> Result<(), Error> {
    let core = core.ok_or(Error::Malformed("lossless residual without its core"))?;
    let exact = core.speakers.iter().position(|&s| s == speaker);
    let index = exact
        .or_else(|| {
            let place = |&s: &u32| layout::same_place(s, speaker);
            core.speakers.iter().position(place)
        })
        .ok_or(Error::Malformed(
            "lossless residual without its core channel",
        ))?;
    let lossy = &core.samples[index];
    if core.sample_rate != rate || lossy.len() != samples.len() {
        return Err(Error::Malformed(
            "lossless residual and core differ in length",
        ));
    }
    let half = (1 << shift) >> 1;
    for (v, &lossy) in samples.iter_mut().zip(lossy) {
        let lossy = (lossy as i64 * scale + (1 << 15)) >> 16;
        *v = v.wrapping_add(((lossy + half) >> shift) as i32);
    }
    Ok(())
}

/// What the core has to be multiplied by, in Q16, for each channel of all
/// sets in order.
///
/// A mix embedded in lower channels is scaled down to leave room for it. The
/// core carries that scale; the lossless residual is coded for the source
/// level, which the public 7.1 streams show and which is why C.9 has decoders
/// use the inverse scale only within products.
fn core_scales(sets: &[Set]) -> Vec<i64> {
    let mut scales: Vec<i64> = Vec::new();
    for set in sets {
        if set.header.embedded && !set.header.primary {
            for (scale, target) in scales.iter_mut().zip(&set.header.downmix) {
                *scale = (*scale * target.inverse_scale as i64 + (1 << 15)) >> 16;
            }
        }
        scales.resize(scales.len() + set.header.channels, 1 << 16);
    }
    scales
}

/// Takes the channels of a set out of a lower channel (8.6.2.4) with the
/// arithmetic of C.9: `inverse` is in Q16, `gains` are in Q15.
fn undo_downmix(samples: &mut [i32], inverse: i32, gains: &[i32], sources: &[Vec<i32>]) {
    for (&gain, source) in gains.iter().zip(sources) {
        let gain = (inverse as i64 * gain as i64 + (1 << 15)) >> 16;
        if gain != 0 {
            for (v, &s) in samples.iter_mut().zip(source) {
                *v = v.wrapping_sub(((s as i64 * gain + (1 << 14)) >> 15) as i32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_downmix_at_unit_scale_is_undone_exactly() {
        let source = vec![vec![1000, -999, 7, 8_000_000]];
        let clean = [5, 6, -7, 300_000];
        let gain = 23170;
        let mut mixed: Vec<i32> = clean
            .iter()
            .zip(&source[0])
            .map(|(&v, &s)| v + ((s as i64 * gain + (1 << 14)) >> 15) as i32)
            .collect();
        undo_downmix(&mut mixed, 1 << 16, &[gain as i32], &source);
        assert_eq!(mixed, clean);
    }
}
