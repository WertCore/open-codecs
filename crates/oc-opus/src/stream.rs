//! Decodes the frames of one Opus stream with both layers, and hides where they
//! change (RFC 6716, section 4.5).

use crate::celt::{Celt, Shape};
use crate::packet::{Bandwidth, Mode, Packet, Toc};
use crate::range::RangeDecoder;
use crate::silk::{Layout, Silk};
use crate::{Error, Planes, MOST_FRAME};

/// 2.5 and 5 ms.
const SHORT: usize = 120;
const BRIDGE: usize = 240;

/// The decoder of one stream, which has one or two channels at 48 kHz, whatever its
/// packets have.
pub struct StreamDecoder {
    outputs: usize,
    silk: Silk,
    celt: Celt,
    /// What the last frame was like, if there was one.
    last: Option<Toc>,
    /// The last frame had a frame of CELT at its end that leads to the next one.
    prepared: bool,
    inversion: bool,
    final_range: u32,
    damaged: bool,
    frame: Box<Planes>,
    /// The sound that leads from one mode to another.
    bridge: Box<Planes>,
}

/// A frame of CELT for a change of the mode (section 4.5.1).
struct Redundancy<'a> {
    data: &'a [u8],
    /// Whether it is for the start of the frame, or the end.
    at_start: bool,
}

impl StreamDecoder {
    /// A decoder with one channel of output, or two.
    ///
    /// # Panics
    ///
    /// If `channels` is neither.
    pub fn new(channels: usize) -> StreamDecoder {
        assert!((1..=2).contains(&channels));
        StreamDecoder {
            outputs: channels,
            silk: Silk::new(),
            celt: Celt::new(),
            last: None,
            prepared: false,
            inversion: true,
            final_range: 0,
            damaged: false,
            frame: Box::new([[0.0; MOST_FRAME]; 2]),
            bridge: Box::new([[0.0; MOST_FRAME]; 2]),
        }
    }

    pub fn channels(&self) -> usize {
        self.outputs
    }

    /// Whether some bands of two channels may be the negative of each other, as the
    /// encoder wants it. They would cancel out if somebody adds the channels later
    /// (RFC 8251, section 10). It is so unless it is set.
    pub fn set_phase_inversion(&mut self, allowed: bool) {
        self.inversion = allowed;
    }

    /// The state of the range decoder after the last frame, which has to be that of
    /// the encoder.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Whether the last packet had numbers that no encoder writes. What could be
    /// decoded of it was.
    pub fn is_damaged(&self) -> bool {
        self.damaged
    }

    /// Forgets all that was decoded, for packets from somewhere else.
    pub fn reset(&mut self) {
        self.silk.reset();
        self.celt.reset();
        self.last = None;
        self.prepared = false;
    }

    /// Decodes a packet and adds its samples, from -1 to 1, to the end of `out`: one
    /// of each channel, and then the next. Returns how many there are per channel.
    /// If the packet is not one, nothing changes.
    pub fn decode(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<usize, Error> {
        let packet = Packet::parse(packet)?;
        self.decode_packet(&packet, out);
        Ok(packet.samples())
    }

    pub(crate) fn decode_packet(&mut self, packet: &Packet, out: &mut Vec<f32>) {
        self.damaged = false;
        for data in packet.frames() {
            if data.len() > 1 {
                self.decode_frame(packet.toc, data);
                self.hand_out(packet.toc.frame_size, out);
            } else {
                // Not sent, as there was nothing to hear, or lost on the way.
                self.conceal(packet.toc.frame_size, out);
            }
        }
    }

    /// Makes up sound for packets that are lost: `samples` of 48 kHz per channel,
    /// rounded up to 2.5 ms.
    pub fn conceal(&mut self, samples: usize, out: &mut Vec<f32>) {
        self.final_range = 0;
        self.prepared = false;
        let mut left = samples.div_ceil(SHORT);
        while left > 0 {
            // 20 ms, or 2.5 ms times a power of 2.
            let part = 1 << left.min(8).ilog2();
            self.clear(part * SHORT);
            self.conceal_frame(part * SHORT, false);
            self.hand_out(part * SHORT, out);
            left -= part;
        }
    }

    /// Like [`Self::conceal`], for what was lost right before the packet `next`. If
    /// that has a copy of the last frame before it in SILK, it is taken for the end
    /// (in-band FEC). `next` still has to be decoded after this.
    pub fn recover(&mut self, samples: usize, next: &[u8], out: &mut Vec<f32>) {
        self.recover_before(samples, Packet::parse(next).ok().as_ref(), out);
    }

    pub(crate) fn recover_before(
        &mut self,
        samples: usize,
        next: Option<&Packet>,
        out: &mut Vec<f32>,
    ) {
        let samples = samples.div_ceil(SHORT) * SHORT;
        let first = next.and_then(|packet| Some((packet.toc, *packet.frames().first()?)));
        if let Some((toc, data)) = first {
            let size = toc.frame_size;
            if toc.mode != Mode::Celt && data.len() > 1 && size <= samples {
                self.conceal(samples - size, out);
                if !self.recover_frame(toc, data, out) {
                    self.conceal(size, out);
                }
                return;
            }
        }
        self.conceal(samples, out);
    }

    fn recover_frame(&mut self, toc: Toc, data: &[u8], out: &mut Vec<f32>) -> bool {
        let size = toc.frame_size;
        self.clear(size);
        // SILK starts anew after CELT, as it would have with the lost frame.
        if self.last.is_some_and(|last| last.mode == Mode::Celt) {
            self.silk.reset();
        }
        let mut range = RangeDecoder::new(data);
        let layout = silk_layout(toc);
        let (outputs, frame) = (self.outputs, &mut self.frame);
        if !self.silk.recover(&mut range, layout, outputs, frame) {
            return false;
        }
        if toc.mode == Mode::Hybrid && self.last.is_some_and(|last| last.mode == toc.mode) {
            self.celt.conceal(shape(toc, size), outputs, frame);
        }
        self.last = Some(match self.last {
            // CELT still has the state of its own last frame.
            Some(last) if last.mode != Mode::Celt => last,
            _ => Toc {
                mode: Mode::Silk,
                ..toc
            },
        });
        self.hand_out(size, out);
        true
    }

    fn hand_out(&self, size: usize, out: &mut Vec<f32>) {
        let [left, right] = &*self.frame;
        match self.outputs {
            1 => out.extend_from_slice(&left[..size]),
            _ => {
                let pairs = left[..size].iter().zip(&right[..size]);
                out.extend(pairs.flat_map(|(&left, &right)| [left, right]));
            }
        }
    }

    fn clear(&mut self, size: usize) {
        for plane in &mut self.frame[..self.outputs] {
            plane[..size].fill(0.0);
        }
    }

    /// Goes on like the last frame, up to 20 ms, in the frame or in the bridge.
    fn conceal_frame(&mut self, size: usize, bridge: bool) {
        let out = if bridge {
            &mut self.bridge
        } else {
            &mut self.frame
        };
        let Some(last) = self.last else {
            return;
        };
        if last.mode != Mode::Celt {
            // SILK has no frames of less than 10 ms.
            self.silk.conceal((size / 48).max(10), self.outputs, out);
        }
        if last.mode != Mode::Silk {
            self.celt.conceal(shape(last, size), self.outputs, out);
        }
    }

    /// Lets the last mode go on for 5 ms, or as long as the frame is.
    fn extend_last(&mut self, size: usize) {
        for plane in &mut *self.bridge {
            plane[..BRIDGE].fill(0.0);
        }
        self.conceal_frame(size.min(BRIDGE), true);
    }

    fn decode_redundant(&mut self, toc: Toc, data: &[u8]) -> u32 {
        for plane in &mut *self.bridge {
            plane[..BRIDGE].fill(0.0);
        }
        let mut range = RangeDecoder::new(data);
        let shape = Shape {
            start: 0,
            ..shape(toc, BRIDGE)
        };
        let inversion = self.inversion;
        self.celt
            .decode(&mut range, shape, self.outputs, inversion, &mut self.bridge);
        range.range()
    }

    fn decode_frame(&mut self, toc: Toc, data: &[u8]) {
        let (mode, size) = (toc.mode, toc.frame_size);
        let last = self.last.map(|last| last.mode);
        let (from_celt, to_celt) = (last == Some(Mode::Celt), mode == Mode::Celt);
        // Without help from the encoder, the last mode has to go on for a while.
        let mut extended = last.is_some() && from_celt != to_celt && !self.prepared;
        if extended && to_celt {
            self.extend_last(size);
        }

        let mut range = RangeDecoder::new(data);
        self.clear(size);
        let mut redundancy = None;
        if !to_celt {
            if from_celt {
                self.silk.reset();
            }
            let layout = silk_layout(toc);
            self.silk
                .decode(&mut range, layout, self.outputs, &mut self.frame);
            redundancy = read_redundancy(&mut range, mode, data);
            if redundancy.is_some() {
                extended = false;
            } else if extended {
                self.extend_last(size);
            }
        }
        let (at_start, at_end) = match redundancy {
            Some(Redundancy { data, at_start }) if at_start => (Some(data), None),
            Some(Redundancy { data, .. }) => (None, Some(data)),
            None => (None, None),
        };
        let mut redundant_range = 0;
        if let Some(data) = at_start {
            redundant_range = self.decode_redundant(toc, data);
        }

        if mode != Mode::Silk {
            if last.is_some_and(|last| last != mode) && !self.prepared {
                self.celt.reset();
            }
            let shape = shape(toc, size);
            if range.size() > 8 {
                let inversion = self.inversion;
                self.celt
                    .decode(&mut range, shape, self.outputs, inversion, &mut self.frame);
            } else {
                self.celt.conceal(shape, self.outputs, &mut self.frame);
            }
        } else if last == Some(Mode::Hybrid) && !(at_start.is_some() && self.prepared) {
            // What CELT still has in its overlap comes out with a silent frame.
            let mut silence = RangeDecoder::new(&[0xFF, 0xFF]);
            let shape = shape(toc, SHORT);
            self.celt
                .decode(&mut silence, shape, self.outputs, true, &mut self.frame);
        }

        if let Some(data) = at_end {
            self.celt.reset();
            redundant_range = self.decode_redundant(toc, data);
        }
        let window = self.celt.window();
        for (frame, bridge) in self.frame.iter_mut().zip(&*self.bridge).take(self.outputs) {
            if at_end.is_some() {
                let frame = &mut frame[size - SHORT..size];
                for ((frame, &bridge), &weight) in
                    frame.iter_mut().zip(&bridge[SHORT..]).zip(window)
                {
                    *frame += weight * weight * (bridge - *frame);
                }
            } else if at_start.is_some() || extended {
                let start = if size >= BRIDGE { SHORT } else { 0 };
                frame[..start].copy_from_slice(&bridge[..start]);
                let pairs = frame[start..].iter_mut().zip(&bridge[start..]);
                for ((frame, &bridge), &weight) in pairs.zip(window) {
                    *frame = bridge + weight * weight * (*frame - bridge);
                }
            }
        }
        self.last = Some(toc);
        self.prepared = at_end.is_some();
        // SILK may go on over the end, where there are only zeros.
        self.damaged |= range.is_corrupt() || (mode != Mode::Silk && range.left() < 0);
        self.final_range = match range.size() {
            0..=8 => 0,
            _ => range.range() ^ redundant_range,
        };
    }
}

/// The SILK frames in a packet that has them.
fn silk_layout(toc: Toc) -> Layout {
    Layout {
        rate: match (toc.mode, toc.bandwidth) {
            (Mode::Silk, Bandwidth::Narrow) => 8,
            (Mode::Silk, Bandwidth::Medium) => 12,
            _ => 16,
        },
        stereo: toc.stereo,
        duration: toc.frame_size / 48,
    }
}

/// The CELT frame of this size in a packet.
fn shape(toc: Toc, size: usize) -> Shape {
    Shape {
        start: if toc.mode == Mode::Hybrid { 17 } else { 0 },
        end: match toc.bandwidth {
            Bandwidth::Narrow => 13,
            Bandwidth::Medium | Bandwidth::Wide => 17,
            Bandwidth::SuperWide => 19,
            Bandwidth::Full => 21,
        },
        lm: (size / SHORT).ilog2() as usize,
        channels: 1 + toc.stereo as usize,
        transient: false,
    }
}

/// Reads whether there is a frame of CELT at the end of the data, and takes it from
/// what `range` can read.
fn read_redundancy<'a>(
    range: &mut RangeDecoder,
    mode: Mode,
    data: &'a [u8],
) -> Option<Redundancy<'a>> {
    let there = match mode {
        Mode::Hybrid => range.left() >= 37 && range.bit(12),
        _ => range.left() >= 17,
    };
    if !there {
        return None;
    }
    let at_start = range.bit(1);
    let bytes = match mode {
        Mode::Hybrid => range.uniform(256) as usize + 2,
        _ => (range.left() / 8) as usize,
    };
    let size = data.len().checked_sub(bytes);
    match size.filter(|&size| size as i32 * 8 >= range.used()) {
        Some(size) => {
            range.shorten(bytes);
            Some(Redundancy {
                data: &data[size..],
                at_start,
            })
        }
        None => {
            // Damage. The rest of the frame cannot be trusted.
            range.shorten(data.len());
            None
        }
    }
}
