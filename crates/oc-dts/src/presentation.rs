//! Audio assets and presentations (clause 7.3). A stream can have up to eight
//! assets in each of four extension substreams, such as a film and comments on
//! it, and presentations that say which of them belong together.

use crate::decoder::{Decoder, Options};
use crate::output::{compress, decibels, narrow, widen, Controls, Planes, Ramp, Sound};
use crate::stream::substreams;
use crate::substream::{Asset, MixLayout, Substream};
use crate::{layout, tables, Error};

/// What an access unit has to choose from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Contents {
    /// In the order of [`Options::asset`]. A core that no descriptor is for is
    /// `None`.
    pub assets: Vec<Option<Asset>>,
    /// In the order of [`Options::presentation`]: the places in `assets` of those
    /// that play together.
    pub presentations: Vec<Vec<usize>>,
}

impl Contents {
    /// Reads the headers of an access unit. Only frames with static fields have
    /// presentations and more than one asset in a substream.
    pub fn of(unit: &[u8]) -> Contents {
        let Some((core, list)) = substreams(unit) else {
            return Contents::default();
        };
        let list = list.iter().filter_map(|range| {
            let data = unit.get(range.start..range.end.min(unit.len()))?;
            Substream::read(data, None).ok()
        });
        Contents::new(core.is_some(), &list.collect::<Vec<_>>())
    }

    fn new(has_core: bool, list: &[Substream]) -> Contents {
        let choices = number_assets(has_core, list.iter());
        let place = |substream: usize, asset: u32| {
            choices.iter().position(|choice| match choice.extension {
                Some((s, a)) => {
                    let found = &list[s];
                    found.index as usize == substream && found.assets[a].index == asset
                }
                None => substream == 0 && asset == 0,
            })
        };
        let mut presentations = Vec::new();
        for fixed in list.iter().filter_map(|substream| substream.fixed.as_ref()) {
            for masks in &fixed.presentations {
                let all = masks.iter().enumerate().flat_map(|(substream, mask)| {
                    let set = (0..8).filter(move |asset| mask >> asset & 1 != 0);
                    set.map(move |asset| (substream, asset))
                });
                presentations.push(all.filter_map(|(s, a)| place(s, a)).collect());
            }
        }
        let asset_of = |choice: &Choice| {
            let (substream, asset) = choice.extension?;
            Some(list[substream].assets[asset].clone())
        };
        Contents {
            assets: choices.iter().map(asset_of).collect(),
            presentations,
        }
    }
}

/// Where the parts of an audio asset are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    /// It has the core substream.
    pub core: bool,
    /// The place in the list of extension substreams, and in that substream.
    pub extension: Option<(usize, usize)>,
}

/// The assets of an access unit in order. The core substream belongs to asset 0
/// of substream 0 (clause 7.3.1), or is an asset without a descriptor if the
/// first index there is not 0 (`nuAssetIndex`).
pub fn number_assets<'a>(has_core: bool, list: impl Iterator<Item = &'a Substream>) -> Vec<Choice> {
    let mut out = Vec::new();
    for (number, substream) in list.enumerate() {
        for (place, asset) in substream.assets.iter().enumerate() {
            let core = has_core && number + place == 0 && substream.index + asset.index == 0;
            if has_core && !core && out.is_empty() {
                out.push(Choice {
                    core: true,
                    extension: None,
                });
            }
            out.push(Choice {
                core,
                extension: Some((number, place)),
            });
        }
    }
    if has_core && out.is_empty() {
        out.push(Choice {
            core: true,
            extension: None,
        });
    }
    out
}

/// Plays the assets of a presentation together.
#[derive(Default)]
pub struct Presentation {
    /// The assets, each with its decoder, the lowest first.
    members: Vec<(usize, Decoder)>,
    ramp: Ramp,
}

/// Samples of all assets on the scale of 1, and the gain of each for every output.
struct Mixture {
    inputs: Vec<Vec<f64>>,
    matrix: Vec<Vec<f64>>,
}

impl Presentation {
    pub fn decode(&mut self, unit: &[u8], number: u8, options: &Options) -> Result<Sound, Error> {
        let contents = Contents::of(unit);
        if let Some(wanted) = contents.presentations.get(usize::from(number)) {
            if !self.members.iter().map(|member| &member.0).eq(wanted) {
                let decoder = |&asset: &usize| {
                    let options = Options {
                        fixed_point: options.fixed_point,
                        asset: asset as u8,
                        ..Options::default()
                    };
                    (asset, Decoder::with_options(options))
                };
                self.members = wanted.iter().map(decoder).collect();
                self.ramp = Ramp::default();
            }
        }
        let mut members = self.members.iter_mut();
        let Some((_, first)) = members.next() else {
            return Err(Error::Malformed("no audio presentation of this number"));
        };
        let mut main = first.decode(unit)?;
        let others: Vec<Result<Sound, Error>> = members.map(|(_, d)| d.decode(unit)).collect();
        if others.is_empty() {
            return Ok(main);
        }

        let mut added = Vec::new();
        for other in others {
            let other = other.and_then(|sound| {
                let layout = layout_for(&main, &sound)?;
                Ok((sound, layout))
            });
            match other {
                Ok((sound, layout)) => added.push((sound, layout)),
                // The main audio can do without the others.
                Err(error) => main.dropped = main.dropped.or(Some(error)),
            }
        }
        let mut ranges = vec![Some(std::mem::take(&mut main.controls.range))];
        let mut mixture = Mixture::new(&main, level(&main, options));
        let mut post_gain = None;
        for (sound, layout) in &added {
            let first = mixture.inputs.len();
            mixture.add(sound, &main, layout, level(sound, options));
            ranges.resize(first, None);
            ranges.push(Some(sound.controls.range.clone()));
            ranges.resize(mixture.inputs.len(), None);
            let Some((mix, _)) = &sound.controls.mixing else {
                continue;
            };
            post_gain = mix.post_gain;
            if !options.compress {
                continue;
            }
            // Table 7-12: on what is there, on the new asset, or on both, each
            // with its own codes or all with a special one.
            let (from, to) = match mix.range_control {
                0 => (0, first),
                1 => (first, mixture.inputs.len()),
                _ => (0, mixture.inputs.len()),
            };
            let custom = mix.custom_range.map(|code| vec![(1, code)]);
            let strength = if mix.range_limit < 7 {
                0.15 * f64::from(mix.range_limit)
            } else {
                1.0
            };
            let starts: Vec<usize> = (from..to).filter(|&n| ranges[n].is_some()).collect();
            for (n, &start) in starts.iter().enumerate() {
                let end = starts.get(n + 1).map_or(to, |&end| end);
                let own = ranges[start].take().unwrap_or_default();
                let codes = custom.as_ref().unwrap_or(&own);
                compress(&mut mixture.inputs[start..end], codes, strength);
                // Once is enough.
                ranges[start] = Some(Vec::new());
            }
        }
        if let Some(code) = post_gain {
            // C.5: steps of half a decibel from -15 dB.
            let gain = decibels(0.5 * f64::from(code.min(60)) - 15.0);
            mixture.matrix.iter_mut().flatten().for_each(|v| *v *= gain);
        }

        let length = main.planes.len();
        let Mixture { inputs, matrix } = mixture;
        let mut mixed = self.ramp.mix(&inputs, matrix, length);
        let full = full_scale(&main);
        mixed.iter_mut().flatten().for_each(|v| *v *= full);
        main.planes = narrow(mixed, &main.planes, main.bits);
        main.lossless = false;
        main.controls = Controls {
            mixes: main.controls.mixes,
            ..Controls::default()
        };
        Ok(main)
    }
}

/// The value of full scale in the samples.
fn full_scale(sound: &Sound) -> f64 {
    match sound.planes {
        Planes::F32(_) => 1.0,
        Planes::I32(_) => f64::from(1u32 << (sound.bits - 1)),
    }
}

fn level(sound: &Sound, options: &Options) -> f64 {
    match options.normalize_dialogue {
        true => decibels(sound.controls.dialogue_gain.into()),
        false => 1.0,
    }
}

/// How `other` is mixed with the loudspeakers of `main`.
fn layout_for(main: &Sound, other: &Sound) -> Result<(Vec<u32>, MixLayout), Error> {
    if (other.sample_rate, other.planes.len()) != (main.sample_rate, main.planes.len()) {
        return Err(Error::Unsupported(
            "a mix of audio assets with different sampling frequencies",
        ));
    }
    let Some((mix, masks)) = &other.controls.mixing else {
        return Err(Error::Unsupported(
            "a mix of audio assets without instructions",
        ));
    };
    for (layout, &mask) in mix.layouts.iter().zip(masks) {
        let outputs = layout::from_pair_mask(mask);
        let has = |&speaker: &u32| outputs.iter().any(|&o| layout::same_place(o, speaker));
        if outputs.len() == main.speakers.len() && main.speakers.iter().all(has) {
            return Ok((outputs, layout.clone()));
        }
    }
    Err(Error::Unsupported(
        "a mix of audio assets for other loudspeakers",
    ))
}

/// A gain of clause C.6.
fn mix_gain(code: u8) -> f64 {
    let index = (code as usize).checked_sub(1).map(|code| code * 4);
    let gain = index.and_then(|index| tables::DOWNMIX.get(index));
    gain.map_or(0.0, |&gain| f64::from(gain) / f64::from(1 << 15))
}

impl Mixture {
    fn new(main: &Sound, level: f64) -> Mixture {
        let count = main.speakers.len();
        let row = |out: usize| {
            (0..count)
                .map(|ch| if ch == out { level } else { 0.0 })
                .collect()
        };
        Mixture {
            inputs: normalized(main),
            matrix: (0..count).map(row).collect(),
        }
    }

    /// Adds an asset. `outputs` are the loudspeakers in the order of its gains.
    fn add(
        &mut self,
        sound: &Sound,
        main: &Sound,
        (outputs, layout): &(Vec<u32>, MixLayout),
        level: f64,
    ) {
        let first = self.inputs.len();
        self.inputs.extend(normalized(sound));
        let count = self.inputs.len();
        // The channels in the order of their gains.
        let mut order: Vec<usize> = (0..sound.speakers.len()).collect();
        order.sort_by_key(|&ch| layout::pair_place(sound.speakers[ch]));
        for (row, &speaker) in self.matrix.iter_mut().zip(&main.speakers) {
            let same = |&output: &u32| layout::same_place(output, speaker);
            let output = outputs.iter().position(same).unwrap_or(0);
            let others = layout.others.get(output).or(layout.others.first());
            let others = others.map_or(1.0, |&code| mix_gain(code));
            row.iter_mut().for_each(|gain| *gain *= others);
            row.resize(count, 0.0);
            for (place, &ch) in order.iter().enumerate() {
                let gain = match &layout.channels {
                    Some(channels) => {
                        let gains = channels.get(place).map_or(&[][..], |gains| gains);
                        let to_output = gains.iter().find(|gain| gain.0 == output);
                        to_output.map_or(0.0, |gain| mix_gain(gain.1))
                    }
                    None => f64::from(layout::same_place(sound.speakers[ch], speaker)),
                };
                row[first + ch] = gain * level;
            }
        }
    }
}

fn normalized(sound: &Sound) -> Vec<Vec<f64>> {
    let scale = 1.0 / full_scale(sound);
    let mut planes = widen(&sound.planes);
    planes.iter_mut().flatten().for_each(|v| *v *= scale);
    planes
}
