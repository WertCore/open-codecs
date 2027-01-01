//! What a listener can choose about the output: dynamic range control, dialogue
//! level and a mix for two loudspeakers. Without any of them the samples stay as
//! they were decoded.

use crate::decoder::{Downmix, Frame, Options, Profile, Samples};
use crate::extension::speaker::*;
use crate::substream::Mix;
use crate::{layout, DownmixKind, Error};

/// Samples by channel, in the scale of [`Samples`].
pub enum Planes {
    F32(Vec<Vec<f32>>),
    I32(Vec<Vec<i32>>),
}

impl Planes {
    pub fn len(&self) -> usize {
        let length = match self {
            Planes::F32(planes) => planes.iter().map(Vec::len).min(),
            Planes::I32(planes) => planes.iter().map(Vec::len).min(),
        };
        length.unwrap_or(0)
    }

    /// Lengthens all channels with silence.
    pub fn pad(&mut self, count: usize) {
        let length = self.len() + count;
        match self {
            Planes::F32(planes) => planes.iter_mut().for_each(|p| p.resize(length, 0.0)),
            Planes::I32(planes) => planes.iter_mut().for_each(|p| p.resize(length, 0)),
        }
    }
}

/// Metadata about loudness and mixing that came with the samples.
#[derive(Clone, Debug, Default)]
pub struct Controls {
    /// Dynamic range codes, each with the share of the frame that it is for.
    pub range: Vec<(usize, u8)>,
    /// The code for the stereo mix that the encoder put into the stream.
    pub stereo_range: Option<u8>,
    /// Dialogue normalisation gain in dB.
    pub dialogue_gain: i32,
    pub mixes: Vec<StereoMix>,
    /// How to mix the asset with others, and the loudspeakers of each layout.
    pub mixing: Option<(Mix, Vec<u32>)>,
}

/// Coefficients from the stream for two outputs, by loudspeaker.
#[derive(Clone, Debug)]
pub struct StereoMix {
    pub kind: DownmixKind,
    pub gains: Vec<(u32, [f64; 2])>,
}

/// A decoded access unit before anything is done to it.
pub struct Sound {
    pub profile: Profile,
    /// By the bits of Table 6-22, or 0 for no known place.
    pub speakers: Vec<u32>,
    pub planes: Planes,
    pub sample_rate: u32,
    pub source_rate: u32,
    pub bits: u32,
    pub lossless: bool,
    pub beyond: bool,
    pub dropped: Option<Error>,
    pub controls: Controls,
}

/// Linear gain of a dynamic range code (D.4).
pub fn range_gain(code: u8) -> f64 {
    decibels(-31.75 + 0.25 * f64::from(code))
}

pub fn decibels(gain: f64) -> f64 {
    10f64.powf(gain / 20.0)
}

/// The gains of the frame before, from which new ones start (clause C.7).
#[derive(Default)]
pub struct Ramp(Option<Matrix>);

/// The gain of every channel for each output.
type Matrix = Vec<Vec<f64>>;

impl Ramp {
    /// Mixes `inputs` into the outputs of `matrix`. Gains that change do so in a
    /// straight line over the frame.
    pub fn mix(&mut self, inputs: &[Vec<f64>], matrix: Matrix, length: usize) -> Vec<Vec<f64>> {
        let fits = |old: &Matrix| {
            old.len() == matrix.len() && old.iter().zip(&matrix).all(|(a, b)| a.len() == b.len())
        };
        let before = self.0.take().filter(fits).unwrap_or_else(|| matrix.clone());
        let mix_row = |(from, to): (&Vec<f64>, &Vec<f64>)| {
            let mut out = vec![0.0; length];
            for ((&from, &to), input) in from.iter().zip(to).zip(inputs) {
                if from == to && to == 0.0 {
                    continue;
                }
                let step = (to - from) / length as f64;
                for (n, (out, &v)) in out.iter_mut().zip(input).enumerate() {
                    *out += v * (from + step * n as f64);
                }
            }
            out
        };
        let out = before.iter().zip(&matrix).map(mix_row).collect();
        self.0 = Some(matrix);
        out
    }
}

/// The samples of a channel as `f64` in their own scale.
pub fn widen(planes: &Planes) -> Vec<Vec<f64>> {
    match planes {
        Planes::F32(planes) => planes
            .iter()
            .map(|plane| plane.iter().map(|&v| f64::from(v)).collect())
            .collect(),
        Planes::I32(planes) => planes
            .iter()
            .map(|plane| plane.iter().map(|&v| f64::from(v)).collect())
            .collect(),
    }
}

/// Back to the format of `like`.
pub fn narrow(planes: Vec<Vec<f64>>, like: &Planes, bits: u32) -> Planes {
    match like {
        Planes::F32(_) => Planes::F32(
            planes
                .iter()
                .map(|plane| plane.iter().map(|&v| v as f32).collect())
                .collect(),
        ),
        Planes::I32(_) => {
            let limit = f64::from(1u32 << (bits - 1));
            let whole = |&v: &f64| v.round().clamp(-limit, limit - 1.0) as i32;
            let plane = |plane: &Vec<f64>| plane.iter().map(whole).collect();
            Planes::I32(planes.iter().map(plane).collect())
        }
    }
}

/// Multiplies all channels by the gains of dynamic range codes. `strength` is the
/// part of each gain in dB that counts.
pub fn compress(planes: &mut [Vec<f64>], codes: &[(usize, u8)], strength: f64) {
    let total: usize = codes.iter().map(|code| code.0).sum();
    for plane in planes {
        let length = plane.len();
        let (mut done, mut start) = (0, 0);
        for &(share, code) in codes {
            done += share;
            let end = length * done / total.max(1);
            let gain = range_gain(code).powf(strength);
            plane[start..end].iter_mut().for_each(|v| *v *= gain);
            start = end;
        }
    }
}

/// Applies what the options ask for and puts the channels in order.
pub fn finish(mut sound: Sound, options: &Options, ramp: &mut Ramp) -> Result<Frame, Error> {
    let controls = &sound.controls;
    let mut codes = match options.compress {
        true => &controls.range[..],
        false => &[],
    };
    let stereo_code = controls.stereo_range.map(|code| [(1, code)]);
    if let (true, Some(code)) = (options.compress, &stereo_code) {
        if options.downmix != Downmix::Off {
            codes = code;
        }
    }
    let level = match options.normalize_dialogue {
        true => decibels(controls.dialogue_gain.into()),
        false => 1.0,
    };
    let as_it_is = options.downmix == Downmix::Off || sound.speakers == [L, R];
    let (order, channel_mask) = match options.downmix {
        Downmix::Off => layout::output_order(&sound.speakers),
        _ => (vec![0, 1], 0x3),
    };
    if !as_it_is || level != 1.0 || !codes.is_empty() || ramp.0.is_some() {
        let all = 0..order.len();
        let mut matrix = match as_it_is {
            true => all
                .clone()
                .map(|out| all.clone().map(|ch| f64::from(out == ch)).collect())
                .collect(),
            false => stereo_matrix(&sound, options.downmix)?,
        };
        matrix.iter_mut().flatten().for_each(|gain| *gain *= level);
        let inputs = widen(&sound.planes);
        let mut mixed = ramp.mix(&inputs, matrix, sound.planes.len());
        compress(&mut mixed, codes, 1.0);
        sound.planes = narrow(mixed, &sound.planes, sound.bits);
        sound.lossless = false;
    }
    let channels = order.len();
    let samples = match &sound.planes {
        Planes::F32(planes) => Samples::F32(interleave(planes, &order)),
        Planes::I32(planes) => Samples::I32(interleave(planes, &order)),
    };
    Ok(Frame {
        profile: sound.profile,
        sample_rate: sound.sample_rate,
        source_rate: sound.source_rate,
        channels,
        channel_mask,
        bits: sound.bits,
        samples,
        lossless: sound.lossless,
        beyond: sound.beyond,
        dropped: sound.dropped,
    })
}

fn interleave<T: Copy + Default>(planes: &[Vec<T>], order: &[usize]) -> Vec<T> {
    let count = order.len();
    let length = planes.iter().map(Vec::len).min().unwrap_or(0);
    let mut out = vec![T::default(); length * count];
    for (channel, &index) in order.iter().enumerate() {
        let samples = out[channel.min(length * count)..].iter_mut().step_by(count);
        for (out, &v) in samples.zip(&planes[index]) {
            *out = v;
        }
    }
    out
}

/// Left and right from the channels of `sound`: with the coefficients of the
/// stream if it has some of the wanted kind, or else with the usual ones, scaled
/// so that nothing can be too loud. The standard has no default of its own.
fn stereo_matrix(sound: &Sound, downmix: Downmix) -> Result<Matrix, Error> {
    let of_kind = |kind| sound.controls.mixes.iter().find(|mix| mix.kind == kind);
    let (loro, ltrt) = (of_kind(DownmixKind::LoRo), of_kind(DownmixKind::LtRt));
    let (sent, for_matrix) = match downmix {
        Downmix::Auto => (loro.or(ltrt), false),
        Downmix::Matrix => (ltrt, true),
        Downmix::Stereo | Downmix::Off => (loro, false),
    };
    let speakers = &sound.speakers;
    if speakers.contains(&0) {
        return Err(Error::Unsupported("a mix of channels without places"));
    }
    let gains: Vec<[f64; 2]> = match sent {
        Some(mix) => {
            let gain_of = |&speaker: &u32| {
                let same = |(other, _): &&(u32, [f64; 2])| layout::same_place(*other, speaker);
                mix.gains.iter().find(same).map_or([0.0; 2], |mix| mix.1)
            };
            speakers.iter().map(gain_of).collect()
        }
        None => {
            let gains: Vec<[f64; 2]> = speakers
                .iter()
                .map(|&speaker| usual_gains(speaker, for_matrix))
                .collect();
            let loudest = |side: usize| gains.iter().map(|gain| gain[side].abs()).sum::<f64>();
            let most = loudest(0).max(loudest(1)).max(1.0);
            gains.iter().map(|gain| gain.map(|v| v / most)).collect()
        }
    };
    let row = |side: usize| gains.iter().map(|gain| gain[side]).collect();
    Ok(vec![row(0), row(1)])
}

/// The gains of a loudspeaker for left and right, 3 dB less for what is not in
/// front at that side. For a surround decoder (Lt/Rt) what is behind has opposite
/// signs.
fn usual_gains(speaker: u32, for_matrix: bool) -> [f64; 2] {
    const G: f64 = std::f64::consts::FRAC_1_SQRT_2;
    let behind = |gains: [f64; 2]| if for_matrix { [-G, G] } else { gains };
    match speaker {
        L | LC | LW | LH | LL => [1.0, 0.0],
        R | RC | RW | RH | RL => [0.0, 1.0],
        C | CH | CL => [G, G],
        LS | LSR | LSS | LHS | LHR => behind([G, 0.0]),
        RS | RSR | RSS | RHS | RHR => behind([0.0, G]),
        CS | CHR => behind([0.5, 0.5]),
        OH => [0.5, 0.5],
        _ => [0.0, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_codes_are_quarters_of_a_decibel() {
        // Table D.4.
        for (code, gain) in [
            (0, 0.0259),
            (67, 0.1778),
            (115, 0.7079),
            (127, 1.0),
            (255, 39.8107),
        ] {
            let found = range_gain(code);
            assert!(
                (found - gain).abs() < 6e-5 * gain.max(1.0),
                "{code}: {found}"
            );
        }
    }

    #[test]
    fn new_gains_are_reached_over_a_frame() {
        let mut ramp = Ramp::default();
        let input = [vec![1.0; 4]];
        assert_eq!(ramp.mix(&input, vec![vec![0.5]], 4), [[0.5; 4]]);
        assert_eq!(
            ramp.mix(&input, vec![vec![1.5]], 4),
            [[0.5, 0.75, 1.0, 1.25]]
        );
        assert_eq!(ramp.mix(&input, vec![vec![1.5]], 4), [[1.5; 4]]);
        // Another number of channels starts anew.
        let two = [vec![1.0; 2], vec![2.0; 2]];
        assert_eq!(ramp.mix(&two, vec![vec![1.0, 1.0]], 2), [[3.0; 2]]);
    }

    #[test]
    fn compression_follows_the_parts_of_a_frame() {
        let mut planes = [vec![1.0; 8]];
        // 0 dB, then 6 dB less, then nothing said about the rest.
        compress(&mut planes, &[(8, 127), (16, 103), (8, 127)], 1.0);
        let half = range_gain(103);
        assert_eq!(planes[0], [1.0, 1.0, half, half, half, half, 1.0, 1.0]);
        let mut planes = [vec![1.0; 2]];
        compress(&mut planes, &[(1, 103)], 0.5);
        assert!((planes[0][0] - decibels(-3.0)).abs() < 1e-12);
    }

    fn surround() -> Sound {
        Sound {
            profile: Profile::Core,
            speakers: vec![C, L, R, LS, RS, LFE1],
            planes: Planes::F32(vec![vec![1.0; 2]; 6]),
            sample_rate: 48000,
            source_rate: 48000,
            bits: 24,
            lossless: false,
            beyond: false,
            dropped: None,
            controls: Controls::default(),
        }
    }

    #[test]
    fn a_mix_never_gets_louder_than_full_scale() {
        let sound = surround();
        // As in the AC-3 decoder: 1, 0.7071 and 0.7071 of a sum of 2.4142.
        let rows = stereo_matrix(&sound, Downmix::Stereo).unwrap();
        let want = [0.2929, 0.4142, 0.0, 0.2929, 0.0, 0.0];
        for (found, want) in rows[0].iter().zip(want) {
            assert!((found - want).abs() < 1e-4, "{rows:?}");
        }
        let rows = stereo_matrix(&sound, Downmix::Matrix).unwrap();
        let want = [0.2265, 0.0, 0.3204, 0.2265, 0.2265, 0.0];
        for (found, want) in rows[1].iter().zip(want) {
            assert!((found - want).abs() < 1e-4, "{rows:?}");
        }
    }

    #[test]
    fn coefficients_of_the_stream_go_before_the_usual_ones() {
        let mut sound = surround();
        let mix = |kind, gain| StereoMix {
            kind,
            gains: vec![(LFE1, [gain, 0.0])],
        };
        sound.controls.mixes = vec![mix(DownmixKind::LtRt, 0.25)];
        let lfe = |downmix| stereo_matrix(&sound, downmix).unwrap()[0][5];
        assert_eq!(lfe(Downmix::Auto), 0.25);
        assert_eq!(lfe(Downmix::Matrix), 0.25);
        assert_eq!(lfe(Downmix::Stereo), 0.0);
        sound.speakers[3] = 0;
        assert!(stereo_matrix(&sound, Downmix::Auto).is_err());
    }
}
