//! What is in a frame: the audio blocks (clauses 4.3.3, E.1.2.3 and E.1.2.4), up to
//! the coefficients of each channel.

use std::ops::Range;

use crate::alloc::{self, Delta, Model, Params};
use crate::bits::Bits;
use crate::coupling::Coupling;
use crate::extension::Extension;
use crate::header::{Header, BLOCK};
use crate::mantissa::{read_hybrid, Mantissas, SCALE};
use crate::noise::{Noise, DITHER, LANES};
use crate::tables::{BANDS, BAP, FRAME_STRATEGIES, HEARING, HEBAP};
use crate::{Error, Result};

/// The places of the low frequency and of the coupling channel after the up to five
/// full bandwidth channels.
pub const LFE: usize = 5;
pub const COUPLING: usize = 6;

/// A block has new exponents, or those of the one before.
const REUSE: u8 = 0;

/// What the transform needs to know of a block besides its coefficients.
#[derive(Clone, Copy, Default)]
pub struct Block {
    pub is_short: [bool; 5],
    /// `dynrng` and `dynrng2`
    pub range: [u8; 2],
}

/// A transient whose noise before it is to be covered (clause E.2.7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transient {
    /// Where it is, in samples from the first one that comes out for the frame.
    pub at: usize,
    pub length: usize,
}

/// Exponents and bit allocation of a channel.
#[derive(Clone)]
struct Channel {
    /// The bins that are in the stream.
    start: usize,
    end: usize,
    exps: [u8; 256],
    power: [i16; BANDS],
    mask: [i16; BANDS],
    /// `bap`, or with the hybrid transform `hebap`
    pointers: [u8; 256],
    params: Params,
    delta: Delta,
    /// Coded with the adaptive hybrid transform.
    is_hybrid: bool,
    /// What has to be computed again.
    new_exps: bool,
    new_mask: bool,
}

impl Channel {
    const NEW: Channel = Channel {
        start: 0,
        end: 0,
        exps: [0; 256],
        power: [0; BANDS],
        mask: [0; BANDS],
        pointers: [0; 256],
        params: Params {
            fast_gain: 0,
            offset: 0,
            leak: (0, 0),
        },
        delta: Delta {
            count: 0,
            segments: [(0, 0, 0); 8],
        },
        is_hybrid: false,
        new_exps: false,
        new_mask: false,
    };

    /// Reads grouped exponents (clause 6.1.3). `first` is the absolute one, which the
    /// coupling channel only starts from.
    fn read_exps(&mut self, bits: &mut Bits, strategy: u8, first: u8) -> Result<()> {
        let size = 1usize << (strategy - 1);
        let mut bin = self.start;
        if self.start == 0 {
            self.exps[0] = first;
            bin = 1;
        }
        let groups = (self.end - bin).div_ceil(3 * size);
        let mut exp = i32::from(first);
        let mut is_valid = true;
        for _ in 0..groups {
            let code = bits.read(7) as i32;
            is_valid &= code < 125;
            for step in [code / 25, code / 5 % 5, code % 5] {
                exp += step - 2;
                is_valid &= (0..=24).contains(&exp);
                let end = (bin + size).min(256);
                self.exps[bin.min(end)..end].fill(exp as u8);
                bin += size;
            }
        }
        self.new_exps = true;
        match is_valid {
            true => Ok(()),
            false => Err(Error::Malformed("an exponent is out of range")),
        }
    }

    fn set(&mut self, params: Params) {
        self.new_mask |= self.params != params;
        self.params = params;
    }

    fn set_offset(&mut self, coarse: u32, fine: u32) {
        let offset = (((coarse as i32 - 15) << 4) + fine as i32) << 2;
        self.set(Params {
            offset,
            ..self.params
        });
    }

    fn set_fast_gain(&mut self, fast_gain: u32) {
        self.set(Params {
            fast_gain,
            ..self.params
        });
    }

    /// Reads delta bit allocation that is new.
    fn read_delta(&mut self, bits: &mut Bits) -> Result<()> {
        self.delta.count = bits.read(3) as usize + 1;
        let mut bands = 0;
        for segment in &mut self.delta.segments[..self.delta.count] {
            let (skip, count, code) = (bits.read(5), bits.read(4), bits.read(3) as i16);
            // Six dB for each step, from -24 to 24 and without 0 (Table 4.12).
            let steps = if code < 4 { code - 4 } else { code - 3 };
            *segment = (skip as u8, count as u8, steps * 128);
            bands += skip + count;
        }
        self.new_mask = true;
        match bands as usize > BANDS {
            true => Err(Error::Malformed("delta bit allocation has too many bands")),
            false => Ok(()),
        }
    }

    fn allocate(&mut self, model: &Model, hearing: &[i16; BANDS], is_silent: bool) {
        if self.new_exps {
            alloc::integrate(&self.exps, self.start, self.end, &mut self.power);
        }
        if self.new_exps || self.new_mask {
            let bins = (self.start, self.end);
            let table = if self.is_hybrid { &HEBAP } else { &BAP };
            let offset = self.params.offset;
            let (params, delta) = (&self.params, &self.delta);
            alloc::mask(
                &self.power,
                bins,
                model,
                params,
                hearing,
                delta,
                &mut self.mask,
            );
            let pointers = &mut self.pointers;
            alloc::allocate(
                &self.exps,
                bins,
                &self.mask,
                offset,
                model.floor,
                table,
                pointers,
            );
        }
        if is_silent {
            self.pointers = [0; 256];
        }
        // What is silent is so only for this block.
        (self.new_exps, self.new_mask) = (false, is_silent);
    }
}

/// How the blocks of an E-AC-3 frame are coded (`audfrm`). AC-3 has all of this in
/// its blocks.
#[derive(Clone, Default)]
struct Plan {
    has_short: bool,
    has_dither: bool,
    has_model: bool,
    has_fast_gain: bool,
    has_delta: bool,
    has_skip: bool,
    /// How offsets are sent: once, one for each block, or one for each channel.
    offsets: u32,
    frame_offset: (u32, u32),
    coupling: [bool; 6],
    new_coupling: [bool; 6],
    /// By block: full bandwidth channels, low frequencies, coupling.
    strategies: [[u8; 7]; 6],
}

/// A frame of one substream, and what its decoding needs.
pub struct Frame {
    pub header: Header,
    pub blocks: [Block; 6],
    /// By block and channel, with the low frequencies at [`LFE`].
    pub coefs: Box<[[[f32; 256]; 6]; 6]>,
    pub transients: [Option<Transient>; 5],
    channels: Box<[Channel; 7]>,
    plan: Plan,
    model: Model,
    coarse: u32,
    fine: [u32; 7],
    coupling: Coupling,
    /// Coefficients of the coupling channel, by block.
    coupled: Box<[[f32; 256]; 6]>,
    extension: Extension,
    rematrix: [bool; 4],
    noise: Noise,
    with_noise: bool,
    /// How often the sample rate is halved for the bit allocation.
    halvings: u32,
}

impl Frame {
    pub fn new(header: Header) -> Frame {
        Frame {
            header,
            blocks: [Block::default(); 6],
            coefs: Box::new([[[0.0; 256]; 6]; 6]),
            transients: [None; 5],
            channels: Box::new([Channel::NEW; 7]),
            plan: Plan::default(),
            model: Model::default(),
            coarse: 0,
            fine: [0; 7],
            coupling: Coupling::default(),
            coupled: Box::new([[0.0; 256]; 6]),
            extension: Extension::default(),
            rematrix: [false; 4],
            noise: Noise::new(),
            with_noise: true,
            halvings: 0,
        }
    }

    /// Reads all of a frame, which does not depend on any other one.
    ///
    /// The specification says nothing of what a reduced sample rate does to the bit
    /// allocation. For the versions 9 and 10 of AC-3 it is what FFmpeg makes of streams
    /// written to find out. No decoder is known for the one of E-AC-3, so that takes
    /// whichever of the same and of no change gives a valid frame.
    pub fn read(&mut self, data: &[u8], with_noise: bool) -> Result<()> {
        let header = Header::parse(data)?;
        let is_open = header.enhanced && header.is_reduced();
        self.halvings = match is_open {
            true => self.halvings.min(1),
            false => u32::from(header.version.saturating_sub(8)) * u32::from(!header.enhanced),
        };
        let result = self.read_all(data, with_noise);
        if result.is_err() && is_open {
            self.halvings ^= 1;
            return self.read_all(data, with_noise).or(result);
        }
        result
    }

    fn read_all(&mut self, data: &[u8], with_noise: bool) -> Result<()> {
        let mut bits = Bits::new(data);
        self.header = Header::read(&mut bits)?;
        self.with_noise = with_noise;
        self.transients = [None; 5];
        self.coupling = Coupling::default();
        self.extension = Extension::default();
        for channel in self.channels.iter_mut() {
            (channel.start, channel.end) = (0, 0);
            channel.is_hybrid = false;
            channel.params = Params::default();
        }
        self.fine = [0; 7];
        if self.header.enhanced {
            self.read_plan(&mut bits)?;
        } else {
            self.plan = Plan {
                has_short: true,
                has_dither: true,
                has_model: true,
                has_delta: true,
                has_skip: true,
                ..Plan::default()
            };
        }
        for block in 0..self.header.blocks {
            self.read_block(&mut bits, block)?;
            if bits.is_past_end() {
                return Err(Error::Malformed("the frame ends in a block"));
            }
        }
        Ok(())
    }

    fn read_plan(&mut self, bits: &mut Bits) -> Result<()> {
        let blocks = self.header.blocks;
        let full = self.header.full_channels();
        let mut plan = Plan::default();
        let (by_block, hybrid) = match blocks {
            6 => (bits.flag(), bits.flag()),
            _ => (true, false),
        };
        plan.offsets = bits.read(2);
        if plan.offsets == 3 {
            return Err(Error::Malformed("reserved strategy for SNR offsets"));
        }
        let has_transients = bits.flag();
        plan.has_short = bits.flag();
        plan.has_dither = bits.flag();
        plan.has_model = bits.flag();
        plan.has_fast_gain = bits.flag();
        plan.has_delta = bits.flag();
        plan.has_skip = bits.flag();
        let has_attenuation = bits.flag();
        if self.header.mode > 1 {
            for block in 0..blocks {
                plan.new_coupling[block] = block == 0 || bits.flag();
                plan.coupling[block] = match plan.new_coupling[block] {
                    true => bits.flag(),
                    false => plan.coupling[block - 1],
                };
            }
        }
        let coupled = plan.coupling.iter().filter(|&&coupling| coupling).count();
        if by_block {
            for block in 0..blocks {
                if plan.coupling[block] {
                    plan.strategies[block][COUPLING] = bits.read(2) as u8;
                }
                for strategy in &mut plan.strategies[block][..full] {
                    *strategy = bits.read(2) as u8;
                }
            }
        } else {
            let mut read = |channel: usize| {
                let strategies = FRAME_STRATEGIES[bits.read(5) as usize];
                for (block, strategy) in plan.strategies.iter_mut().zip(strategies) {
                    block[channel] = strategy;
                }
            };
            if coupled > 0 {
                read(COUPLING);
            }
            (0..full).for_each(read);
        }
        if self.header.lfe {
            for strategies in &mut plan.strategies[..blocks] {
                strategies[LFE] = bits.read(1) as u8;
            }
        }
        // For a converter to AC-3.
        if self.header.may_convert && (blocks == 6 || bits.flag()) {
            bits.skip(5 * full);
        }
        if hybrid {
            // Only for channels whose exponents are sent once in the frame.
            let is_sent_once = |channel: usize| {
                let sent = plan.strategies.iter().zip(plan.new_coupling);
                let sent = sent.filter(|(strategies, new_coupling)| {
                    strategies[channel] != REUSE || (channel == COUPLING && *new_coupling)
                });
                sent.count() == 1
            };
            if coupled == 6 && is_sent_once(COUPLING) {
                self.channels[COUPLING].is_hybrid = bits.flag();
            }
            for channel in (0..full).chain(self.header.lfe.then_some(LFE)) {
                if is_sent_once(channel) {
                    self.channels[channel].is_hybrid = bits.flag();
                }
            }
        }
        if plan.offsets == 0 {
            plan.frame_offset = (bits.read(6), bits.read(4));
        }
        if has_transients {
            for transient in &mut self.transients[..full] {
                if bits.flag() {
                    // The overlap makes the samples of a frame come out a block later.
                    let at = 4 * bits.read(10) as usize + BLOCK;
                    let length = bits.read(8) as usize;
                    *transient = Some(Transient { at, length });
                }
            }
        }
        if has_attenuation {
            for channel in 0..full {
                let code = bits.flag().then(|| bits.read(5) as u8);
                self.extension.set_attenuation(channel, code);
            }
        }
        if blocks > 1 && bits.flag() {
            // Where the blocks start.
            let words = self.header.size as u32 / 2;
            let size = 4 + words.next_power_of_two().trailing_zeros();
            bits.skip((blocks - 1) * size as usize);
        }
        self.plan = plan;
        Ok(())
    }

    fn read_block(&mut self, bits: &mut Bits, number: usize) -> Result<()> {
        let enhanced = self.header.enhanced;
        let full = self.header.full_channels();
        let mode = self.header.mode;
        let is_first = number == 0;
        let programmes = 1 + usize::from(mode == 0);
        let mut block = Block::default();
        if self.plan.has_short {
            block.is_short[..full].fill_with(|| bits.flag());
        }
        let mut dither = [true; 5];
        if self.plan.has_dither {
            dither[..full].fill_with(|| bits.flag());
        }
        if !is_first {
            block.range = self.blocks[number - 1].range;
        }
        for range in &mut block.range[..programmes] {
            if bits.flag() {
                *range = bits.read(8) as u8;
            }
        }
        self.blocks[number] = block;
        if enhanced && (is_first || bits.flag()) {
            self.extension.read_strategy(bits, mode, full)?;
        }
        if enhanced {
            self.extension.read_coordinates(bits, full);
        }
        self.read_coupling(bits, number)?;
        self.read_rematrix(bits, is_first)?;
        self.read_exps(bits, number)?;
        self.read_allocation(bits, is_first)?;
        if self.plan.has_skip && bits.flag() {
            let bytes = bits.read(9) as usize;
            bits.skip(8 * bytes);
        }
        self.allocate(is_first);
        self.read_mantissas(bits, number)?;
        self.finish(number, &dither);
        Ok(())
    }

    fn read_coupling(&mut self, bits: &mut Bits, number: usize) -> Result<()> {
        let mode = self.header.mode;
        let full = self.header.full_channels();
        if self.header.enhanced {
            if self.plan.new_coupling[number] {
                let extension = self.extension.start();
                let in_use = self.plan.coupling[number];
                self.coupling
                    .read_enhanced_strategy(bits, in_use, mode, full, extension)?;
            }
        } else if bits.flag() {
            self.coupling.read_strategy(bits, mode, full)?;
        } else if number == 0 {
            return Err(Error::Malformed("the first block says nothing of coupling"));
        }
        if self.coupling.in_use {
            self.coupling
                .read_coordinates(bits, self.header.enhanced, full)?;
            let channel = &mut self.channels[COUPLING];
            let bins = self.coupling.bins();
            (channel.start, channel.end) = (bins.start, bins.end);
        }
        Ok(())
    }

    /// The bands of sum and difference (clauses 6.5.2 and E.2.3.2) start at the bins
    /// 13, 25, 37 and 61, and only those below coupling and spectral extension are there.
    fn read_rematrix(&mut self, bits: &mut Bits, is_first: bool) -> Result<()> {
        if self.header.mode != 2 {
            return Ok(());
        }
        let implied = self.header.enhanced && is_first;
        if implied || bits.flag() {
            let end = match self.coupling.in_use {
                true => self.coupling.bins().start,
                false => self.extension.start().unwrap_or(256),
            };
            let count = [13, 25, 37, 61].iter().filter(|&&bin| bin < end).count();
            self.rematrix = [false; 4];
            self.rematrix[..count].fill_with(|| bits.flag());
        } else if is_first {
            return Err(Error::Malformed(
                "the first block says nothing of rematrixing",
            ));
        }
        Ok(())
    }

    fn read_exps(&mut self, bits: &mut Bits, number: usize) -> Result<()> {
        let full = self.header.full_channels();
        if !self.header.enhanced {
            let mut strategies = [REUSE; 7];
            if self.coupling.in_use {
                strategies[COUPLING] = bits.read(2) as u8;
            }
            strategies[..full].fill_with(|| bits.read(2) as u8);
            if self.header.lfe {
                strategies[LFE] = bits.read(1) as u8;
            }
            self.plan.strategies[number] = strategies;
        }
        let strategies = self.plan.strategies[number];
        for channel in 0..full {
            let strategy = strategies[channel];
            let end = if self.coupling.channels[channel] {
                self.coupling.bins().start
            } else if let Some(start) = self.extension.start_of(channel) {
                start
            } else if strategy == REUSE {
                self.channels[channel].end
            } else {
                let code = bits.read(6) as usize;
                if code > 60 {
                    return Err(Error::Malformed("a channel has too much bandwidth"));
                }
                37 + 3 * (code + 12)
            };
            let channel = &mut self.channels[channel];
            if strategy == REUSE && (end == 0 || end != channel.end) {
                return Err(Error::Malformed("there are no exponents to use again"));
            }
            channel.end = end;
        }
        if self.coupling.in_use {
            let channel = &mut self.channels[COUPLING];
            if strategies[COUPLING] != REUSE {
                let first = bits.read(4) as u8 * 2;
                channel.read_exps(bits, strategies[COUPLING], first)?;
                self.coupling.exps_for = channel.start..channel.end;
            } else if self.coupling.exps_for != (channel.start..channel.end) {
                return Err(Error::Malformed("there are no exponents to use again"));
            }
        }
        for (channel, strategy) in self.channels[..full].iter_mut().zip(strategies) {
            if strategy != REUSE {
                let first = bits.read(4) as u8;
                channel.read_exps(bits, strategy, first)?;
                // `gainrng`, for transforms with few bits.
                bits.skip(2);
            }
        }
        if self.header.lfe {
            let channel = &mut self.channels[LFE];
            if strategies[LFE] != REUSE {
                channel.end = 7;
                let first = bits.read(4) as u8;
                channel.read_exps(bits, strategies[LFE], first)?;
            } else if channel.end == 0 {
                return Err(Error::Malformed("there are no exponents to use again"));
            }
        }
        Ok(())
    }

    /// The channels of a block that have mantissas: coupling, the full bandwidth
    /// channels, and low frequencies.
    fn in_use(&self) -> impl Iterator<Item = usize> + Clone {
        let coupling = self.coupling.in_use.then_some(COUPLING);
        let lfe = self.header.lfe.then_some(LFE);
        coupling
            .into_iter()
            .chain(0..self.header.full_channels())
            .chain(lfe)
    }

    fn read_allocation(&mut self, bits: &mut Bits, is_first: bool) -> Result<()> {
        let enhanced = self.header.enhanced;
        if !self.plan.has_model {
            self.set_model(Model::new(2, 1, 1, 2, 7));
        } else if bits.flag() {
            let mut read = |count| bits.read(count);
            let mut model = Model::new(read(2), read(2), read(2), read(2), read(3));
            model.slow_decay >>= self.halvings;
            model.fast_decay >>= self.halvings;
            self.set_model(model);
        } else if is_first {
            return Err(Error::Malformed("the first block has no bit allocation"));
        }
        if enhanced && self.plan.offsets == 0 {
            (self.coarse, self.fine) = (self.plan.frame_offset.0, [self.plan.frame_offset.1; 7]);
        } else if (enhanced && is_first) || bits.flag() {
            self.coarse = bits.read(6);
            if enhanced && self.plan.offsets == 1 {
                self.fine = [bits.read(4); 7];
            } else {
                for channel in self.in_use() {
                    self.fine[channel] = bits.read(4);
                    if !enhanced {
                        self.channels[channel].set_fast_gain(bits.read(3));
                    }
                }
            }
        } else if is_first {
            return Err(Error::Malformed("the first block has no SNR offsets"));
        }
        if enhanced {
            // Without new ones the default comes back in each block (clause E.1.2.4).
            let is_sent = self.plan.has_fast_gain && bits.flag();
            for channel in self.in_use() {
                let gain = if is_sent { bits.read(3) } else { 4 };
                self.channels[channel].set_fast_gain(gain);
            }
            // For a converter to AC-3.
            if self.header.may_convert && bits.flag() {
                bits.skip(10);
            }
        }
        for channel in self.in_use() {
            self.channels[channel].set_offset(self.coarse, self.fine[channel]);
        }
        if self.coupling.in_use {
            let implied = enhanced && !self.coupling.has_leak;
            if implied || bits.flag() {
                let fast = (bits.read(3) << 8) as i32 + 768;
                let slow = (bits.read(3) << 8) as i32 + 768;
                let channel = &mut self.channels[COUPLING];
                channel.set(Params {
                    leak: (fast, slow),
                    ..channel.params
                });
                self.coupling.has_leak = true;
            } else if !self.coupling.has_leak {
                return Err(Error::Malformed("coupling starts without its leak"));
            }
        }
        self.read_deltas(bits, is_first)
    }

    fn set_model(&mut self, model: Model) {
        if self.model != model {
            self.model = model;
            for channel in self.channels.iter_mut() {
                channel.new_mask = true;
            }
        }
    }

    fn read_deltas(&mut self, bits: &mut Bits, is_first: bool) -> Result<()> {
        if is_first {
            for channel in self.channels.iter_mut() {
                channel.new_mask |= channel.delta.count > 0;
                channel.delta.count = 0;
            }
        }
        if !self.plan.has_delta || !bits.flag() {
            return Ok(());
        }
        let channels = self.in_use().filter(|&channel| channel != LFE);
        let mut codes = [0; 7];
        for channel in channels.clone() {
            codes[channel] = bits.read(2);
        }
        for channel in channels {
            let state = &mut self.channels[channel];
            match codes[channel] {
                0 => {}
                1 => state.read_delta(bits)?,
                2 => {
                    state.new_mask |= state.delta.count > 0;
                    state.delta.count = 0;
                }
                _ => return Err(Error::Malformed("reserved code for delta bit allocation")),
            }
        }
        Ok(())
    }

    fn allocate(&mut self, is_first: bool) {
        // Without any offset there are no mantissas at all (clause 6.2.2.1).
        let is_silent = self.coarse == 0 && self.in_use().all(|channel| self.fine[channel] == 0);
        let halvings = self.halvings;
        let mut hearing = HEARING[self.header.rate];
        if halvings > 0 {
            // A band has the frequencies of half its number, more or less.
            for (band, threshold) in hearing.iter_mut().enumerate() {
                *threshold = HEARING[self.header.rate][band >> halvings];
            }
        }
        for channel in self.in_use() {
            // The first block has the mantissas of the hybrid transform for all.
            if is_first || !self.channels[channel].is_hybrid {
                self.channels[channel].allocate(&self.model, &hearing, is_silent);
            }
        }
    }

    fn read_mantissas(&mut self, bits: &mut Bits, number: usize) -> Result<()> {
        let mut mantissas = Mantissas::new();
        let mut coupling = self.coupling.in_use;
        let full = self.header.full_channels();
        for channel in (0..full).chain(self.header.lfe.then_some(LFE)) {
            self.read_channel(bits, &mut mantissas, number, channel)?;
            // Once, after the first channel that is part of it.
            if channel < full && self.coupling.channels[channel] && coupling {
                coupling = false;
                self.read_channel(bits, &mut mantissas, number, COUPLING)?;
            }
        }
        Ok(())
    }

    fn read_channel(
        &mut self,
        bits: &mut Bits,
        mantissas: &mut Mantissas,
        number: usize,
        channel: usize,
    ) -> Result<()> {
        let state = &self.channels[channel];
        let bins = state.start..state.end;
        let (pointers, exps) = (&state.pointers[bins.clone()], &state.exps[bins.clone()]);
        if !state.is_hybrid {
            let out = match channel {
                COUPLING => &mut self.coupled[number],
                _ => &mut self.coefs[number][channel],
            };
            out[bins.end..].fill(0.0);
            return mantissas.read(bits, pointers, exps, &mut out[bins]);
        }
        // All blocks are in the first one.
        if number > 0 {
            return Ok(());
        }
        let start = bins.start;
        if channel == COUPLING {
            self.coupled.iter_mut().for_each(|block| block.fill(0.0));
            return read_hybrid(bits, pointers, exps, &mut self.coupled, start);
        }
        let mut blocks = [[0.0; 256]; 6];
        read_hybrid(bits, pointers, exps, &mut blocks, start)?;
        for (out, block) in self.coefs.iter_mut().zip(&blocks) {
            out[channel] = *block;
        }
        Ok(())
    }

    /// Makes the coefficients of each channel from what was sent.
    fn finish(&mut self, number: usize, dither: &[bool; 5]) {
        let full = self.header.full_channels();
        let coefs = &mut self.coefs[number];
        for channel in 0..full {
            let coefs = &mut coefs[channel];
            let with_noise = dither[channel] && self.with_noise;
            if with_noise {
                let state = &self.channels[channel];
                fill_with_noise(&mut self.noise, state, state.start..state.end, 1.0, coefs);
            }
            if !self.coupling.channels[channel] {
                continue;
            }
            let coupled = &self.coupled[number];
            for (bins, gain) in self.coupling.bands(channel) {
                let pairs = coefs[bins.clone()].iter_mut().zip(&coupled[bins.clone()]);
                pairs.for_each(|(coef, coupled)| *coef = coupled * gain);
                if with_noise {
                    // Each channel has noise of its own (clause 6.3.4).
                    let state = &self.channels[COUPLING];
                    fill_with_noise(&mut self.noise, state, bins, gain, coefs);
                }
            }
        }
        if self.header.mode == 2 && self.rematrix != [false; 4] {
            let [left, right, ..] = coefs;
            let end = self.channels[0].end.min(self.channels[1].end);
            for (band, pair) in [13, 25, 37, 61, 253].windows(2).enumerate() {
                if self.rematrix[band] {
                    let bins = pair[0].min(end)..pair[1].min(end);
                    let pairs = left[bins.clone()].iter_mut().zip(&mut right[bins]);
                    for (left, right) in pairs {
                        (*left, *right) = (*left + *right, *left - *right);
                    }
                }
            }
        }
        for (channel, coefs) in coefs[..full].iter_mut().enumerate() {
            self.extension.apply(channel, coefs, &mut self.noise);
        }
    }
}

/// Puts noise where there are no bits. That of the hybrid transform is for its
/// own coefficients, of which six add up to those of a block.
fn fill_with_noise(
    noise: &mut Noise,
    state: &Channel,
    bins: Range<usize>,
    gain: f32,
    coefs: &mut [f32; 256],
) {
    let gain = if state.is_hybrid {
        gain * 6f32.sqrt()
    } else {
        gain
    };
    let exps = state.exps[bins.clone()].chunks(LANES);
    let pointers = state.pointers[bins.clone()].chunks(LANES);
    for ((coefs, exps), pointers) in coefs[bins].chunks_mut(LANES).zip(exps).zip(pointers) {
        let random = noise.next(DITHER * gain);
        for (((coef, &exp), &pointer), random) in
            coefs.iter_mut().zip(exps).zip(pointers).zip(random)
        {
            let value = random * SCALE[usize::from(exp & 31)];
            *coef = if pointer == 0 { value } else { *coef };
        }
    }
}
