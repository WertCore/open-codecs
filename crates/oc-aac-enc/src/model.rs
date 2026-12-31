//! Which noise is heard: bands, their energies and masking thresholds.

use std::ops::Range;

use oc_aac::tables::{NUM_SWB_1024, NUM_SWB_128, SWB_OFFSET_1024, SWB_OFFSET_128};
use oc_aac::SAMPLE_RATES;

use crate::{Sequence, Window};

/// Samples needed for a packet: its window, and as much of the next one as tells
/// whether there is an attack.
pub const AHEAD: usize = 1024 + 1472;

/// Values as they are coded: by group, band, window and line.
pub struct Layout {
    /// Windows of each group.
    pub groups: Vec<usize>,
    /// First value of each band of each group, and the end.
    pub starts: Vec<usize>,
    /// Bands of a group.
    pub bands: usize,
}

impl Layout {
    fn new(groups: Vec<usize>, offsets: &[u16], bands: usize) -> Layout {
        let mut starts = Vec::with_capacity(groups.len() * bands + 1);
        let mut at = 0;
        for &windows in &groups {
            for band in 0..bands {
                starts.push(at);
                at += windows * (offsets[band + 1] - offsets[band]) as usize;
            }
        }
        starts.push(at);
        Layout { groups, starts, bands }
    }

    /// The bands of a group.
    pub fn group(&self, group: usize) -> Range<usize> {
        group * self.bands..(group + 1) * self.bands
    }

    pub fn lines(&self, band: usize) -> Range<usize> {
        self.starts[band]..self.starts[band + 1]
    }
}

pub struct Spectrum {
    pub layout: Layout,
    pub values: Vec<f32>,
    /// By band, the energy of noise that is not heard.
    pub allowed: Vec<f32>,
    /// By band, whether a pair is coded as middle and side.
    pub side: Vec<bool>,
    /// The spectrum by window, as it came.
    windows: [f32; 1024],
    short: bool,
    energy: Vec<f32>,
}

struct Bands {
    offsets: &'static [u16],
    /// Bands that are coded.
    count: usize,
    /// Energy that is not heard in silence.
    quiet: Vec<f32>,
    /// Decibels that noise is below what hides it, more than for a tone or a noise.
    below: Vec<f32>,
    /// Parts of a band's energy that reach the next band and the one before.
    up: Vec<f32>,
    down: Vec<f32>,
}

impl Bands {
    fn new(offsets: &'static [u16], count: usize, rate: u32, limit: f32) -> Bands {
        let lines = *offsets.last().expect("a table") as f32;
        let hertz = |line: f32| line * rate as f32 / 2.0 / lines;
        let bark = |f: f32| 13.0 * (0.00076 * f).atan() + 3.5 * (f / 7500.0).powi(2).atan();
        let centre = |band: usize| bark(hertz((offsets[band] + offsets[band + 1]) as f32 / 2.0));
        // A sine of full scale, taken as 96 dB of sound pressure.
        let full = 2.0 * lines * lines * (1u32 << 29) as f32;
        let hearing = |f: f32| {
            let k = f.max(20.0) / 1000.0;
            3.64 * k.powf(-0.8) - 6.5 * (-0.6 * (k - 3.3).powi(2)).exp() + 0.001 * k.powi(4)
        };
        let quiet = (0..count).map(|band| {
            let ends = [offsets[band], offsets[band + 1]].map(|line| hearing(hertz(line as f32)));
            full * decibels(ends[0].min(ends[1]).min(25.0) - 96.0)
        });
        let distance = |band: usize| centre(band + 1) - centre(band);
        Bands {
            offsets,
            count: (0..count).take_while(|&band| hertz(offsets[band] as f32) < limit).count(),
            quiet: quiet.collect(),
            // The ear separates low tones best.
            below: (0..count).map(|band| (14.0 - 1.0 * centre(band)).max(-4.0)).collect(),
            up: (0..count - 1).map(|band| decibels(-15.0 * distance(band))).collect(),
            down: (0..count - 1).map(|band| decibels(-30.0 * distance(band))).collect(),
        }
    }
}

pub fn decibels(value: f32) -> f32 {
    10f32.powf(value / 10.0)
}

pub struct Model {
    long: Bands,
    short: Bands,
}

impl Model {
    /// `bitrate` is that of a channel.
    pub fn new(rate_index: usize, bitrate: u32) -> Model {
        let rate = SAMPLE_RATES[rate_index];
        let limit = (4000.0 + bitrate as f32 * 0.17).min(22_000.0);
        Model {
            long: Bands::new(SWB_OFFSET_1024[rate_index], NUM_SWB_1024[rate_index] as usize, rate, limit),
            short: Bands::new(SWB_OFFSET_128[rate_index], NUM_SWB_128[rate_index] as usize, rate, limit),
        }
    }

    pub fn spectrum(&self, values: &[f32; 1024], window: Window, low: bool) -> Spectrum {
        let short = window.sequence == Sequence::Short;
        let groups = if short { groups(values) } else { vec![1] };
        let mut windows = *values;
        if low {
            // An LFE channel has only its 12 lowest lines (4.5.2.2.4).
            windows[12..].fill(0.0);
        }
        let mut spectrum = Spectrum {
            layout: Layout::new(Vec::new(), &[], 0),
            values: Vec::new(),
            allowed: Vec::new(),
            side: Vec::new(),
            energy: Vec::new(),
            windows,
            short,
        };
        self.arrange(&mut spectrum, groups);
        spectrum
    }

    fn arrange(&self, spectrum: &mut Spectrum, groups: Vec<usize>) {
        let bands = if spectrum.short { &self.short } else { &self.long };
        spectrum.values.clear();
        let mut first = 0;
        for &count in &groups {
            for band in 0..bands.count {
                for window in first..first + count {
                    let lines = bands.offsets[band] as usize..bands.offsets[band + 1] as usize;
                    spectrum.values.extend_from_slice(&spectrum.windows[window * 128..][lines]);
                }
            }
            first += count;
        }
        spectrum.layout = Layout::new(groups, bands.offsets, bands.count);
    }

    /// Two channels with one window have the same groups: those of either end where
    /// one of them does.
    pub fn same_groups(&self, a: &mut Spectrum, b: &mut Spectrum) {
        if a.layout.groups == b.layout.groups {
            return;
        }
        let ends = |groups: &[usize]| {
            groups.iter().fold((0u16, 0), |(mask, at), &count| (mask | 1 << (at + count), at + count)).0
        };
        let ends = ends(&a.layout.groups) | ends(&b.layout.groups);
        let mut groups = Vec::new();
        let mut last = 0;
        for end in (1..=8).filter(|end| ends >> end & 1 != 0) {
            groups.push(end - last);
            last = end;
        }
        self.arrange(a, groups.clone());
        self.arrange(b, groups);
    }

    /// `before` are energies of long bands, to not let noise be heard ahead of what
    /// hides it.
    pub fn thresholds(&self, spectrum: &mut Spectrum, before: &mut Option<Vec<f32>>) {
        let bands = if spectrum.short { &self.short } else { &self.long };
        let count = spectrum.layout.starts.len() - 1;
        spectrum.side = vec![false; count];
        spectrum.energy = Vec::with_capacity(count);
        spectrum.allowed = Vec::with_capacity(count);
        for (group, &windows) in spectrum.layout.groups.iter().enumerate() {
            let mut masks = Vec::with_capacity(bands.count);
            for (n, band) in spectrum.layout.group(group).enumerate() {
                let values = &spectrum.values[spectrum.layout.lines(band)];
                let energy: f32 = values.iter().map(|v| v * v).sum();
                // Tones hide less than noise does, and are few high lines.
                let roots: f32 = values.iter().map(|v| v.abs().sqrt()).sum();
                let spread = roots * roots / values.len() as f32;
                let peaked = (energy * values.len() as f32 / (spread * spread).max(1e-9)).max(1.0);
                let below = (10.0 + 4.0 * peaked.log2()).min(21.0) + bands.below[n];
                spectrum.energy.push(energy);
                masks.push(energy * decibels(-below));
            }
            for band in 1..masks.len() {
                masks[band] = masks[band].max(masks[band - 1] * bands.up[band - 1]);
            }
            for band in (1..masks.len()).rev() {
                masks[band - 1] = masks[band - 1].max(masks[band] * bands.down[band - 1]);
            }
            for (band, mask) in masks.iter().enumerate() {
                let mut allowed = *mask;
                if let (false, Some(before)) = (spectrum.short, before.as_ref()) {
                    allowed = allowed.min(before[band].max(mask * 0.02));
                }
                spectrum.allowed.push(allowed.max(bands.quiet[band] * windows as f32));
            }
            if !spectrum.short {
                *before = Some(masks.iter().map(|mask| 2.0 * mask).collect());
            }
        }
        if spectrum.short {
            *before = None;
        }
    }
}

/// Codes the bands of a pair as half of the sum and half of the difference where that
/// takes fewer bits (4.6.8.1).
pub fn middle_and_side(a: &mut Spectrum, b: &mut Spectrum) {
    for band in 0..a.allowed.len() {
        let lines = a.layout.lines(band);
        let (left, right) = (&mut a.values[lines.clone()], &mut b.values[lines]);
        let (mut middle, mut side) = (0f32, 0f32);
        for (l, r) in left.iter().zip(right.iter()) {
            middle += (l + r) * (l + r);
            side += (l - r) * (l - r);
        }
        // The noise of both ends up in both channels.
        let allowed = a.allowed[band].min(b.allowed[band]) / 2.0;
        let apart = (1.0 + a.energy[band] / a.allowed[band]) * (1.0 + b.energy[band] / b.allowed[band]);
        let joined = (1.0 + middle / 4.0 / allowed) * (1.0 + side / 4.0 / allowed);
        if joined < apart {
            for (l, r) in left.iter_mut().zip(right) {
                (*l, *r) = ((*l + *r) / 2.0, (*l - *r) / 2.0);
            }
            a.side[band] = true;
            a.allowed[band] = allowed;
            b.allowed[band] = allowed;
        }
    }
}

/// Puts short windows of about the same loudness together.
fn groups(values: &[f32; 1024]) -> Vec<usize> {
    let mut groups: Vec<usize> = Vec::new();
    let mut last = 0f32;
    for window in values.chunks_exact(128) {
        let energy = window[1..].iter().map(|v| v * v).sum::<f32>() + 1e6;
        match groups.last_mut() {
            Some(count) if energy < last * 3.0 && energy > last / 3.0 => *count += 1,
            _ => groups.push(1),
        }
        last = energy;
    }
    groups
}

/// Finds sounds that begin suddenly.
#[derive(Clone, Default)]
pub struct Attacks {
    /// Whether the packet to come has one.
    pub found: bool,
    /// Energy of high tones, slowly following.
    level: f32,
    last: [f32; 2],
}

impl Attacks {
    /// Looks at the samples that the short windows of the packet after the first in
    /// `waiting` are for.
    pub fn ahead(&mut self, waiting: &[f32]) -> bool {
        let mut found = false;
        for part in waiting[1024 + 448..AHEAD].chunks_exact(128) {
            let mut energy = 0f32;
            for &sample in part {
                let sample = if sample.is_finite() { sample.clamp(-8.0, 8.0) } else { 0.0 };
                let high = sample - 2.0 * self.last[0] + self.last[1];
                self.last = [sample, self.last[0]];
                energy += high * high;
            }
            found |= energy > 10.0 * self.level && energy > 128.0 * 1e-6;
            self.level = (self.level * 0.7).max(energy);
        }
        found
    }
}
