//! Damage for streams of NAL units. It goes mostly to parameter sets and slice
//! headers: long Exp-Golomb codes in place of a few bits, single bits, and
//! single bytes.

use oc_bitstream::nal::split_annex_b;
use oc_bitstream::rbsp::{ebsp_to_rbsp, rbsp_to_ebsp};

use crate::Random;

/// Only a few NAL units of each stream, for more streams per second.
const UNITS: usize = 40;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    ParameterSet,
    Slice,
    /// Left alone.
    Other,
}

/// Replaces up to eleven bits near the start of a unit by an Exp-Golomb code
/// with many leading zeros.
fn splice(unit: &[u8], header: usize, random: &mut Random) -> Vec<u8> {
    let rbsp = ebsp_to_rbsp(&unit[header..]);
    let mut bits: Vec<u8> = rbsp
        .iter()
        .flat_map(|byte| (0..8).rev().map(move |i| byte >> i & 1))
        .collect();
    let at = random.below(bits.len().clamp(1, 160));
    let zeros = random.pick(&[31, 30, 16, 15, 12, 9, 8, 5]);
    let mut code = vec![0; zeros];
    code.push(1);
    code.extend((0..zeros).map(|_| (random.below(4) != 0) as u8));
    let end = (at + random.below(12)).min(bits.len());
    bits.splice(at..end, code);
    let byte = |bits: &[u8]| {
        let bit = |(i, bit): (usize, &u8)| bit << (7 - i);
        bits.iter().enumerate().map(bit).sum::<u8>()
    };
    let rbsp: Vec<u8> = bits.chunks(8).map(byte).collect();
    [&unit[..header], &rbsp_to_ebsp(&rbsp)].concat()
}

/// Damages up to three units of an Annex B stream. Their headers have `header`
/// bytes, and `kind` tells what is in a unit.
pub fn damage(
    stream: &[u8],
    header: usize,
    kind: impl Fn(&[u8]) -> Kind,
    random: &mut Random,
) -> Vec<u8> {
    let mut units: Vec<Vec<u8>> = split_annex_b(stream)
        .iter()
        .take(UNITS)
        .map(|unit| unit.to_vec())
        .collect();
    for _ in 0..1 + random.below(3) {
        let of = |wanted: &[Kind]| -> Vec<usize> {
            (0..units.len())
                .filter(|&i| units[i].len() > header + 2 && wanted.contains(&kind(&units[i])))
                .collect()
        };
        let sets = of(&[Kind::ParameterSet]);
        let all = of(&[Kind::ParameterSet, Kind::Slice]);
        if all.is_empty() {
            break;
        }
        let from = if random.below(2) == 0 && !sets.is_empty() { &sets } else { &all };
        let unit = &mut units[random.pick(from)];
        match random.below(4) {
            0 | 1 => *unit = splice(unit, header, random),
            2 => random.hit(&mut unit[header..], usize::MAX),
            _ => random.hit(&mut unit[header..], 24),
        }
    }
    units
        .iter()
        .flat_map(|unit| [&[0, 0, 0, 1], &unit[..]].concat())
        .collect()
}
