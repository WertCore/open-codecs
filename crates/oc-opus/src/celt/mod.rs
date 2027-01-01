//! The CELT layer (RFC 6716, section 4.3).

mod allocation;
mod bands;
mod conceal;
mod energy;
mod fft;
mod filter;
mod mdct;
mod pulses;
mod tables;
mod vector;

use self::allocation::{Allocation, Request};
use self::energy::{Energies, SILENT};
use self::filter::PostFilter;
use self::mdct::{Mdct, WAITING};
use self::tables::{BANDS, EDGES, ENERGY_MEANS};
use crate::range::RangeDecoder;
use crate::Planes;

pub use self::mdct::Window;

/// The most samples of a frame: 20 ms.
const MOST: usize = 960;
/// Samples that are kept: enough for the longest period of the post-filter, and to
/// find one in when a frame is lost.
const PAST: usize = 2048;

/// What a frame is like.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// The first band, and the one after the last.
    pub start: usize,
    pub end: usize,
    /// The frame has 2.5 ms times 2 to this.
    pub lm: usize,
    pub channels: usize,
    /// Whether it is divided into blocks of 2.5 ms.
    pub transient: bool,
}

impl Shape {
    fn blocks(&self) -> usize {
        match self.transient {
            true => 1 << self.lm,
            false => 1,
        }
    }

    pub fn samples(&self) -> usize {
        120 << self.lm
    }
}

/// The bins of two channels.
struct Spectrum([[f32; MOST]; 2]);

/// The sound of an output channel.
struct Channel {
    /// [`PAST`] samples, a frame, and what waits for the next one.
    signal: [f32; PAST + MOST + WAITING],
    /// The state of the de-emphasis.
    last: f32,
}

pub struct Celt {
    mdct: Mdct,
    channels: [Channel; 2],
    energies: Energies,
    /// The energies of the last frame and the one before, or less where there were
    /// transients.
    before: [Energies; 2],
    /// The filter of the last frame and the one before.
    filters: [PostFilter; 2],
    seed: u32,
    conceal: conceal::State,
}

impl Celt {
    pub fn new() -> Celt {
        let silence = || Channel {
            signal: [0.0; PAST + MOST + WAITING],
            last: 0.0,
        };
        Celt {
            mdct: Mdct::new(),
            channels: [silence(), silence()],
            energies: Energies::default(),
            before: [[[SILENT; BANDS]; 2]; 2],
            filters: Default::default(),
            seed: 0,
            conceal: Default::default(),
        }
    }

    pub fn reset(&mut self) {
        for channel in &mut self.channels {
            channel.signal.fill(0.0);
            channel.last = 0.0;
        }
        self.energies = Energies::default();
        self.before = [[[SILENT; BANDS]; 2]; 2];
        self.filters = Default::default();
        self.seed = 0;
        self.conceal = Default::default();
    }

    pub fn window(&self) -> &Window {
        self.mdct.window()
    }

    /// Decodes a frame and adds it to the first samples of `out`. `shape` has all
    /// but whether it is a transient. `inversion` lets the channels be each
    /// other's negative.
    pub fn decode(
        &mut self,
        range: &mut RangeDecoder,
        mut shape: Shape,
        outputs: usize,
        inversion: bool,
        out: &mut Planes,
    ) {
        if shape.channels == 1 {
            let [first, second] = &mut self.energies;
            for (first, &second) in first.iter_mut().zip(&*second) {
                *first = first.max(second);
            }
        }
        let silent = match range.used() {
            used if used >= range.size() => true,
            1 => range.bit(15),
            _ => false,
        };
        let mut filter = PostFilter::default();
        let mut spectrum = Spectrum([[0.0; MOST]; 2]);
        if silent {
            range.use_all();
            self.energies = [[SILENT; BANDS]; 2];
        } else {
            if shape.start == 0 && range.left() >= 16 {
                filter = PostFilter::read(range);
            }
            shape.transient = shape.lm > 0 && range.left() >= 3 && range.bit(3);
            self.read_spectrum(range, &shape, inversion, &mut spectrum);
        }
        self.seed = range.range();

        self.remember(&shape);
        self.synthesize(&mut spectrum, &shape, outputs, filter, out);
        self.conceal.recovered();
    }

    fn read_spectrum(
        &mut self,
        range: &mut RangeDecoder,
        shape: &Shape,
        inversion: bool,
        spectrum: &mut Spectrum,
    ) {
        let (lm, channels) = (shape.lm, shape.channels);
        let alone = range.left() >= 3 && range.bit(3);
        energy::read_coarse(range, shape, alone, &mut self.energies);
        let resolution = read_resolution(range, shape);
        let spread = match range.left() {
            4.. => range.symbol_of(&[7, 2, 21, 2], 5),
            _ => 2,
        };
        let caps = allocation::caps(shape);
        let (boosts, boosted) = allocation::read_boosts(range, shape, &caps);
        let size = range.size() * 8;
        let trim = match range.used_eighths() + 48 <= size - boosted {
            true => range.symbol_of(&[2, 2, 5, 10, 22, 46, 22, 10, 5, 2, 2], 7) as i32,
            false => 5,
        };
        let mut total = size - range.used_eighths() - 1;
        let may_collapse = shape.transient && lm >= 2 && total >= (lm as i32 + 2) * 8;
        let for_collapse = if may_collapse { 8 } else { 0 };
        total -= for_collapse;
        let request = Request {
            caps: &caps,
            boosts: &boosts,
            trim,
            total,
        };
        let allocation = Allocation::read(range, shape, &request);
        energy::read_fine(range, shape, &allocation, &mut self.energies);
        let options = bands::Options {
            spread,
            resolution,
            total: size - for_collapse,
            inversion,
        };
        let masks = bands::read(range, shape, &options, &allocation, spectrum, &mut self.seed);
        let fill_up = may_collapse && range.raw(1) == 1;
        energy::read_last(range, shape, &allocation, &mut self.energies);
        if fill_up {
            self.fill_collapsed(shape, &masks, &allocation, spectrum);
        }
        for (bins, energies) in spectrum.0[..channels].iter_mut().zip(&self.energies) {
            for band in shape.start..shape.end {
                let log = energies[band] + f32::from(ENERGY_MEANS[band]) / 16.0;
                // RFC 8251, section 8: no more than 2^32. Full scale is 2^15.
                let gain = (log.min(32.0) - 15.0).exp2();
                for bin in &mut bins[EDGES[band] << lm..EDGES[band + 1] << lm] {
                    *bin *= gain;
                }
            }
        }
    }

    /// Puts noise into short blocks that got no sound (section 4.3.5). How much is
    /// not in the prose, and follows `anti_collapse` in `bands.c` of the appendix.
    fn fill_collapsed(
        &mut self,
        shape: &Shape,
        masks: &bands::Masks,
        allocation: &Allocation,
        spectrum: &mut Spectrum,
    ) {
        let lm = shape.lm;
        for band in shape.start..shape.end {
            let bins = (EDGES[band + 1] - EDGES[band]) << lm;
            let depth = (1 + allocation.shape[band]) / bins as i32;
            let most = 0.5 * (-0.125 * depth as f32).exp2();
            for channel in 0..shape.channels {
                let mask = masks[channel][band];
                if mask.count_ones() as usize >= shape.blocks() {
                    continue;
                }
                let lowest = self.before.iter().map(|energies| match shape.channels {
                    1 => energies[0][band].max(energies[1][band]),
                    _ => energies[channel][band],
                });
                let lowest = lowest.fold(f32::INFINITY, f32::min);
                let rise = (self.energies[channel][band] - lowest).max(0.0);
                // Short blocks do not have the energy of long ones.
                let scale = if lm == 3 { 2.0 * std::f32::consts::SQRT_2 } else { 2.0 };
                let size = (scale * (-rise).exp2()).min(most) / (bins as f32).sqrt();
                let vector = &mut spectrum.0[channel][EDGES[band] << lm..][..bins];
                for block in (0..shape.blocks()).filter(|block| mask >> block & 1 == 0) {
                    for bin in vector[block..].iter_mut().step_by(shape.blocks()) {
                        self.seed = bands::next_random(self.seed);
                        *bin = if self.seed & 0x8000 != 0 { size } else { -size };
                    }
                }
                vector::normalize(vector, 1.0);
            }
        }
    }

    /// Keeps the energies for the next frames.
    fn remember(&mut self, shape: &Shape) {
        if shape.channels == 1 {
            self.energies[1] = self.energies[0];
        }
        if shape.transient {
            let last = self.before[0].iter_mut().flatten();
            for (last, &energy) in last.zip(self.energies.iter().flatten()) {
                *last = last.min(energy);
            }
        } else {
            self.before = [self.energies, self.before[0]];
        }
        for channel in 0..2 {
            for band in (0..shape.start).chain(shape.end..BANDS) {
                self.energies[channel][band] = 0.0;
                self.before[0][channel][band] = SILENT;
                self.before[1][channel][band] = SILENT;
            }
        }
    }

    /// From bins to samples, which are added to `out`.
    fn synthesize(
        &mut self,
        spectrum: &mut Spectrum,
        shape: &Shape,
        outputs: usize,
        filter: PostFilter,
        out: &mut Planes,
    ) {
        let size = shape.samples();
        let [first, second] = &mut spectrum.0;
        match (shape.channels, outputs) {
            (1, 2) => second.copy_from_slice(first),
            (2, 1) => {
                for (first, &second) in first.iter_mut().zip(&*second) {
                    *first = 0.5 * (*first + second);
                }
            }
            _ => {}
        }
        let window = self.mdct.window();
        let [last, before] = self.filters;
        for (channel, bins) in self.channels[..outputs].iter_mut().zip(&spectrum.0) {
            let frame = &mut channel.signal[PAST..][..size + WAITING];
            mdct::synthesize(&self.mdct, &bins[..size], shape.lm, shape.blocks(), frame);
            let signal = &mut channel.signal;
            filter::apply(&mut signal[..PAST + 120], PAST, before, last, window);
            if size > 120 {
                let signal = &mut signal[..PAST + size];
                filter::apply(signal, PAST + 120, last, filter, window);
            }
        }
        self.filters = [filter, if size > 120 { filter } else { last }];
        self.output(size, outputs, out);
    }

    /// Adds the next samples to `out`, and makes them the past.
    fn output(&mut self, size: usize, outputs: usize, out: &mut Planes) {
        for (channel, out) in self.channels[..outputs].iter_mut().zip(out) {
            let samples = &channel.signal[PAST..PAST + size];
            let mut last = channel.last;
            for (out, &sample) in out.iter_mut().zip(samples) {
                // The small number keeps silence from getting slow.
                let value = sample + last + 1e-30;
                last = value * 0.850_006_1;
                *out += value;
            }
            channel.last = last;
            channel.signal.copy_within(size..PAST + size + WAITING, 0);
        }
    }
}

/// How much finer each band is in time or in frequency (section 4.3.4.5). When the
/// flags are there follows `tf_decode` in `celt.c` of the appendix.
fn read_resolution(range: &mut RangeDecoder, shape: &Shape) -> [i32; BANDS] {
    /// Tables 60 to 63: for long and short blocks, both choices of the frame and
    /// both of the band.
    const CHANGES: [[[[i32; 2]; 2]; 2]; 4] = [
        [[[0, -1], [0, -1]], [[0, -1], [0, -1]]],
        [[[0, -1], [0, -2]], [[1, 0], [1, -1]]],
        [[[0, -2], [0, -3]], [[2, 0], [1, -1]]],
        [[[0, -2], [0, -3]], [[3, 0], [1, -1]]],
    ];
    let changes = CHANGES[shape.lm][shape.transient as usize];
    let (first, others) = if shape.transient { (2, 4) } else { (4, 5) };
    let reserved = (shape.lm > 0 && range.left() > first as i32) as i32;
    let mut flags = [0; BANDS];
    let (mut flag, mut any) = (0, 0);
    let mut log = first;
    for band in shape.start..shape.end {
        if range.left() - reserved >= log as i32 {
            flag ^= range.bit(log) as usize;
            any |= flag;
        }
        flags[band] = flag;
        log = others;
    }
    let matters = changes[0][any] != changes[1][any];
    let choice = (reserved == 1 && matters && range.bit(1)) as usize;
    flags.map(|flag| changes[choice][flag])
}
