//! Floor 0 (specification section 6): the curve is the frequency response of a
//! filter in line spectral pairs, on a Bark scale of frequencies. Encoders wrote it
//! until the last beta before Vorbis 1.0.

use std::f64::consts::PI;

use crate::bitreader::{ilog, BitReader};
use crate::codebook::{Codebook, ReadFail};
use crate::Error;

#[derive(Clone, Debug)]
pub struct Floor0 {
    order: usize,
    amplitude_bits: u32,
    amplitude_offset: f64,
    books: Vec<usize>,
    /// The cosine of each step of the Bark scale that a curve uses, and how many
    /// values in a row have it. For short and for long blocks.
    steps: [Vec<(f64, usize)>; 2],
}

/// What a packet has of a curve.
#[derive(Clone, Debug)]
pub struct Packet0 {
    amplitude: u64,
    /// The cosines of the coefficients, `order` of them.
    cosines: Vec<f64>,
}

fn bark(x: f64) -> f64 {
    13.1 * (0.00074 * x).atan() + 2.24 * (0.000_000_018_5 * x * x).atan() + 0.0001 * x
}

/// The steps for a curve of `n` values (section 6.2.3).
fn steps(rate: f64, size: f64, n: usize) -> Vec<(f64, usize)> {
    let mut steps: Vec<(f64, usize)> = Vec::new();
    let mut last = -1.0;
    for i in 0..n {
        let frequency = rate * i as f64 / (2 * n) as f64;
        let step = (bark(frequency) * size / bark(0.5 * rate))
            .floor()
            .min(size - 1.0);
        match steps.last_mut() {
            Some((_, count)) if step == last => *count += 1,
            _ => steps.push(((PI * step / size).cos(), 1)),
        }
        last = step;
    }
    steps
}

impl Floor0 {
    /// Section 6.2.1. The curves have `halves` values.
    pub fn parse(
        reader: &mut BitReader,
        codebooks: &[Codebook],
        halves: [usize; 2],
    ) -> Result<Floor0, Error> {
        let mut need = |bits| {
            let value = reader.read(bits);
            value.ok_or(Error::Malformed("unexpected end of setup header"))
        };
        let order = need(8)? as usize;
        let rate = need(16)?;
        let size = need(16)?;
        let amplitude_bits = need(6)?;
        let amplitude_offset = need(8)?;
        let count = need(4)? + 1;
        let mut books = Vec::new();
        for _ in 0..count {
            let book = need(8)? as usize;
            match codebooks.get(book) {
                Some(found) if found.lookup_type > 0 => books.push(book),
                Some(_) => return Err(Error::Malformed("floor 0 book without values")),
                None => return Err(Error::Malformed("floor 0 book number out of range")),
            }
        }
        if order == 0 || rate == 0 || size == 0 {
            return Err(Error::Malformed("floor 0 without an order, rate or scale"));
        }
        Ok(Floor0 {
            order,
            amplitude_bits,
            amplitude_offset: amplitude_offset.into(),
            books,
            steps: halves.map(|n| steps(rate.into(), size.into(), n)),
        })
    }

    /// Section 6.2.2. `None` means that the channel is not used: the amplitude is zero,
    /// or the packet ends before the curve does.
    pub fn decode(
        &self,
        reader: &mut BitReader,
        codebooks: &[Codebook],
    ) -> Result<Option<Packet0>, Error> {
        let low = reader.read(self.amplitude_bits.min(32));
        let high = reader.read(self.amplitude_bits.saturating_sub(32));
        let (Some(low), Some(high)) = (low, high) else {
            return Ok(None);
        };
        let amplitude = u64::from(high) << 32 | u64::from(low);
        if amplitude == 0 {
            return Ok(None);
        }
        let Some(number) = reader.read(ilog(self.books.len() as i64)) else {
            return Ok(None);
        };
        let book = self.books.get(number as usize);
        let book = book.ok_or(Error::Malformed("floor 0 book that is not in its list"))?;
        let book = &codebooks[*book];
        let mut vector = vec![0.0; book.dimensions];
        let mut cosines = Vec::with_capacity(self.order);
        // Each vector goes on from the last value of the one before.
        let mut last = 0.0;
        while cosines.len() < self.order {
            match book.decode_vector(reader, &mut vector) {
                Ok(()) => {}
                Err(ReadFail::EndOfPacket) => return Ok(None),
                Err(ReadFail::InvalidCode) => {
                    return Err(Error::Malformed("invalid floor 0 codeword"))
                }
            }
            let left = self.order - cosines.len();
            let values = vector.iter().map(|&value| f64::from(value) + last);
            cosines.extend(values.take(left).map(f64::cos));
            last += vector.last().map_or(0.0, |&value| f64::from(value));
        }
        Ok(Some(Packet0 { amplitude, cosines }))
    }

    /// The curve of section 6.2.3.
    pub fn curve(&self, packet: &Packet0, long: bool) -> Vec<f32> {
        let most = ((1u64 << self.amplitude_bits) - 1) as f64;
        let amplitude = packet.amplitude as f64 * self.amplitude_offset / most;
        let steps = &self.steps[usize::from(long)];
        let mut curve = Vec::with_capacity(steps.iter().map(|step| step.1).sum());
        for &(cosine, count) in steps {
            let (mut p, mut q) = (1.0, 1.0);
            for pair in packet.cosines.chunks(2) {
                q *= 4.0 * (pair[0] - cosine).powi(2);
                if let Some(second) = pair.get(1) {
                    p *= 4.0 * (second - cosine).powi(2);
                }
            }
            if self.order % 2 == 1 {
                p *= 1.0 - cosine * cosine;
                q *= 0.25;
            } else {
                p *= (1.0 - cosine) / 2.0;
                q *= (1.0 + cosine) / 2.0;
            }
            let decibels = amplitude / (p + q).sqrt() - self.amplitude_offset;
            // No encoder comes near the end of the range, but damage can.
            let value = (0.115_129_25 * decibels).exp().min(f32::MAX.into()) as f32;
            curve.extend(std::iter::repeat(value).take(count));
        }
        curve
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filter of section 6.2.3 as a polynomial, which needs no product over pairs:
    /// the response of an all-pole filter whose line spectral pairs these are.
    fn response(coefficients: &[f64], angle: f64) -> f64 {
        // P and Q have their zeros on the unit circle, alternating.
        let multiply = |a: &[f64], b: &[f64]| {
            let mut out = vec![0.0; a.len() + b.len() - 1];
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    out[i + j] += x * y;
                }
            }
            out
        };
        let even = coefficients.len() % 2 == 0;
        let (mut p, mut q) = match even {
            true => (vec![1.0, 1.0], vec![1.0, -1.0]),
            false => (vec![1.0], vec![1.0, 0.0, -1.0]),
        };
        for (i, c) in coefficients.iter().enumerate() {
            let pair = [1.0, -2.0 * c.cos(), 1.0];
            match i % 2 {
                0 => p = multiply(&p, &pair),
                _ => q = multiply(&q, &pair),
            }
        }
        let sum = p.iter().zip(&q).map(|(a, b)| (a + b) / 2.0);
        let (mut re, mut im) = (0.0, 0.0);
        for (i, a) in sum.enumerate() {
            re += a * (angle * i as f64).cos();
            im -= a * (angle * i as f64).sin();
        }
        (re * re + im * im).sqrt()
    }

    #[test]
    fn the_curve_is_the_response_of_the_filter() {
        for coefficients in [&[0.3f64, 0.9, 1.4, 2.0, 2.9][..], &[0.2, 0.7, 1.5, 2.6]] {
            let floor = Floor0 {
                order: coefficients.len(),
                amplitude_bits: 6,
                amplitude_offset: 100.0,
                books: Vec::new(),
                steps: [steps(44100.0, 64.0, 128), Vec::new()],
            };
            let packet = Packet0 {
                amplitude: 30,
                cosines: coefficients.iter().map(|c| c.cos()).collect(),
            };
            let curve = floor.curve(&packet, false);
            assert_eq!(curve.len(), 128);
            let mut at = 0;
            for &(cosine, count) in &floor.steps[0] {
                let gain = 1.0 / response(coefficients, cosine.acos());
                let decibels = 30.0 * 100.0 / 63.0 * gain - 100.0;
                let want = 10f64.powf(decibels / 20.0);
                for &value in &curve[at..at + count] {
                    assert!(
                        (f64::from(value) / want - 1.0).abs() < 1e-4,
                        "{value} {want}"
                    );
                }
                at += count;
            }
        }
    }

    #[test]
    fn steps_follow_the_bark_scale() {
        let steps = steps(44100.0, 256.0, 1024);
        assert_eq!(steps.iter().map(|step| step.1).sum::<usize>(), 1024);
        // Fine at low frequencies and coarse at high ones, from 0 up.
        assert_eq!(steps[0].0, 1.0);
        assert!(steps[0].1 == 1 && steps[steps.len() - 2].1 > 10);
        assert!(steps.windows(2).all(|two| two[1].0 < two[0].0));
    }
}
