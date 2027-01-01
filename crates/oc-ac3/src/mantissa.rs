//! Mantissas: what is in the stream for them (clause 6.3), and what the adaptive
//! hybrid transform has instead (clause E.2.4).

use std::sync::OnceLock;

use crate::bits::Bits;
use crate::vq::VECTORS;
use crate::{Error, Result};

/// `2^-exp`, for the exponents 0 to 24.
pub const SCALE: [f32; 32] = {
    let mut scale = [0.0; 32];
    let mut exp = 0;
    while exp < 25 {
        scale[exp] = 1.0 / (1u32 << exp) as f32;
        exp += 1;
    }
    scale
};

/// The values of a symmetric quantizer with so many levels.
fn symmetric(code: usize, levels: usize) -> f32 {
    (2 * code as i32 + 1 - levels as i32) as f32 / levels as f32
}

/// What the codes of several mantissas stand for. Those that stand for nothing
/// have a 2, which no mantissa can be.
struct Groups {
    threes: [[f32; 3]; 32],
    fives: [[f32; 3]; 128],
    elevens: [[f32; 2]; 128],
}

impl Groups {
    fn get() -> &'static Groups {
        static GROUPS: OnceLock<Groups> = OnceLock::new();
        GROUPS.get_or_init(|| {
            let mut groups = Groups {
                threes: [[2.0; 3]; 32],
                fives: [[2.0; 3]; 128],
                elevens: [[2.0; 2]; 128],
            };
            for code in 0..27 {
                let digits = [code / 9, code / 3 % 3, code % 3];
                groups.threes[code] = digits.map(|digit| symmetric(digit, 3));
            }
            for code in 0..125 {
                let digits = [code / 25, code / 5 % 5, code % 5];
                groups.fives[code] = digits.map(|digit| symmetric(digit, 5));
            }
            for code in 0..121 {
                let digits = [code / 11, code % 11];
                groups.elevens[code] = digits.map(|digit| symmetric(digit, 11));
            }
            groups
        })
    }
}

/// Reads the mantissas of one block, whose groups go on from channel to channel.
pub struct Mantissas {
    groups: &'static Groups,
    /// What is left of the last group, and how much of that.
    threes: ([f32; 3], usize),
    fives: ([f32; 3], usize),
    elevens: ([f32; 2], usize),
}

/// How to read a mantissa that has its own code.
#[derive(Clone, Copy)]
struct Single {
    bits: u32,
    /// Changes the first bit, which makes codes that count up from 0 signed.
    flip: u64,
    /// The level in the middle, and the distance of two levels, both halved.
    middle: i32,
    unit: f32,
}

const SINGLE: [Single; 16] = {
    let bits = [0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];
    let nothing = Single {
        bits: 0,
        flip: 0,
        middle: 0,
        unit: 0.0,
    };
    let mut single = [nothing; 16];
    let mut pointer = 3;
    while pointer < 16 {
        single[pointer].bits = bits[pointer];
        single[pointer].unit = 1.0 / (1u32 << bits[pointer]) as f32;
        pointer += 1;
    }
    // Symmetric, with 7 and 15 levels.
    single[3].unit = 1.0 / 7.0;
    single[5].unit = 1.0 / 15.0;
    (single[3].flip, single[5].flip) = (1 << 63, 1 << 63);
    (single[3].middle, single[5].middle) = (2, 2);
    single[4] = nothing;
    single
};

impl Mantissas {
    pub fn new() -> Mantissas {
        Mantissas {
            groups: Groups::get(),
            threes: ([0.0; 3], 3),
            fives: ([0.0; 3], 3),
            elevens: ([0.0; 2], 2),
        }
    }

    /// The coefficients for `pointers`. Those without bits become 0.
    #[inline(always)]
    pub fn read(
        &mut self,
        bits: &mut Bits,
        pointers: &[u8],
        exps: &[u8],
        out: &mut [f32],
    ) -> Result<()> {
        // In variables of its own, which the compiler keeps in registers.
        let mut reader = bits.clone();
        let mut worst = 0.0f32;
        for ((&pointer, &exp), out) in pointers.iter().zip(exps).zip(out) {
            let value = match pointer {
                1 => {
                    let (values, used) = &mut self.threes;
                    if *used == 3 {
                        *values = self.groups.threes[reader.read(5) as usize];
                        *used = 0;
                    }
                    *used += 1;
                    values[*used - 1]
                }
                2 => {
                    let (values, used) = &mut self.fives;
                    if *used == 3 {
                        *values = self.groups.fives[reader.read(7) as usize];
                        *used = 0;
                    }
                    *used += 1;
                    values[*used - 1]
                }
                4 => {
                    let (values, used) = &mut self.elevens;
                    if *used == 2 {
                        *values = self.groups.elevens[reader.read(7) as usize];
                        *used = 0;
                    }
                    *used += 1;
                    values[*used - 1]
                }
                // All others in the same way, as which one it is cannot be foreseen.
                _ => {
                    let single = &SINGLE[usize::from(pointer & 15)];
                    let code = reader.signed_or_none(single.bits, single.flip);
                    (2 * code + single.middle) as f32 * single.unit
                }
            };
            worst = worst.max(value);
            *out = value * SCALE[usize::from(exp & 31)];
        }
        *bits = reader;
        match worst > 1.0 {
            true => Err(Error::Malformed("a mantissa that stands for nothing")),
            false => Ok(()),
        }
    }
}

/// The bits of a mantissa with the high efficiency pointers 8 to 19 (Table E.2.2).
const HYBRID_BITS: [u32; 12] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// The bits of an index into [`VECTORS`], and where its table starts.
const VECTOR: [(u32, usize); 8] = [
    (0, 0),
    (2, 0),
    (3, 4),
    (4, 12),
    (5, 28),
    (7, 60),
    (8, 188),
    (9, 444),
];

/// Reads the mantissas that the adaptive hybrid transform has for all six blocks.
pub fn read_hybrid(
    bits: &mut Bits,
    pointers: &[u8],
    exps: &[u8],
    out: &mut [[f32; 256]; 6],
    first: usize,
) -> Result<()> {
    let mode = bits.read(2);
    // Up to this pointer there are gains for each bin.
    let end = if mode < 2 { 12 } else { 17 };
    let mut gains = [0u8; 258];
    let with_gain = pointers.iter().filter(|&&p| (8..end).contains(&p)).count();
    match mode {
        0 => {}
        // One bit: 1, or else 2 or 4.
        1 | 2 => gains[..with_gain].fill_with(|| (bits.read(1) * mode) as u8),
        _ => {
            for three in gains[..with_gain.div_ceil(3) * 3].chunks_exact_mut(3) {
                let code = bits.read(5) as u8;
                if code > 26 {
                    return Err(Error::Malformed("gains that stand for nothing"));
                }
                three.copy_from_slice(&[code / 9, code / 3 % 3, code % 3]);
            }
        }
    }
    let mut gains = gains.iter();
    for (bin, (&pointer, &exp)) in (first..).zip(pointers.iter().zip(exps)) {
        let values = match pointer {
            0 => continue,
            1..=7 => {
                let (count, table) = VECTOR[usize::from(pointer)];
                let vector = VECTORS[table + bits.read(count) as usize];
                vector.map(|value| f32::from(value) / 32768.0)
            }
            _ => {
                let count = HYBRID_BITS[usize::from(pointer - 8) % 12];
                let gain = match pointer < end {
                    true => gains.next().map_or(0, |&gain| gain),
                    false => 0,
                };
                [0; 6].map(|_| adaptive(bits, count, u32::from(gain)))
            }
        };
        let scale = SCALE[usize::from(exp & 31)];
        for (block, value) in out.iter_mut().zip(cosines(&values)) {
            block[bin] = value * scale;
        }
    }
    Ok(())
}

/// A mantissa of `count` bits that the encoder made `1 << gain` times as large, if it
/// was small enough (Table E.2.5). The large ones come after a mark.
///
/// All are multiples of what the levels have between them. Table E.2.6 gives the
/// same for fractions in 16 bits, and so not as exactly.
fn adaptive(bits: &mut Bits, count: u32, gain: u32) -> f32 {
    let levels = |count: u32| ((1u32 << count) - 1) as f32;
    if gain == 0 {
        return 2.0 * bits.signed(count) as f32 / levels(count);
    }
    let short = count - gain;
    let code = bits.signed(short);
    let mark = -(1 << (short - 1));
    if code != mark {
        return code as f32 * SCALE[count as usize - 1];
    }
    // Evenly between what the gain would have been enough for and 1.
    let (code, least, step) = match gain {
        1 => (bits.signed(count - 1), 0.5, 1.0 / levels(count - 1)),
        _ => (bits.signed(count), 0.25, 1.5 / levels(count)),
    };
    let magnitude = least + (code ^ code >> 31) as f32 * step;
    if code < 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// The inverse of the cosine transform over the six blocks (clause E.2.4.5).
fn cosines(x: &[f32; 6]) -> [f32; 6] {
    // The cosines of 15, 30, 60 and 75 degrees, times the root of 2. That of 45
    // degrees is 1 then, as is the weight of the mean.
    const C1: f32 = 1.366_025_4;
    const C2: f32 = 1.224_744_9;
    const C4: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const C5: f32 = 0.366_025_4;
    let (near, far) = (x[0] + C4 * x[4], x[0] - 2.0 * C4 * x[4]);
    let even = [near + C2 * x[2], far, near - C2 * x[2]];
    let odd = [
        C1 * x[1] + x[3] + C5 * x[5],
        x[1] - x[3] - x[5],
        C5 * x[1] - x[3] + C1 * x[5],
    ];
    [
        even[0] + odd[0],
        even[1] + odd[1],
        even[2] + odd[2],
        even[2] - odd[2],
        even[1] - odd[1],
        even[0] - odd[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cosine_transform_is_the_sum() {
        let x = [0.3, -0.7, 0.11, 0.9, -0.25, 0.6];
        for (m, value) in cosines(&x).into_iter().enumerate() {
            let sum: f64 = (0..6)
                .map(|j| {
                    let angle = (j * (2 * m + 1)) as f64 * std::f64::consts::PI / 12.0;
                    let weight = if j == 0 { 0.5f64.sqrt() } else { 1.0 };
                    2f64.sqrt() * weight * f64::from(x[j]) * angle.cos()
                })
                .sum();
            assert!((sum - f64::from(value)).abs() < 1e-6, "{m}: {sum}, {value}");
        }
    }

    /// Table E.2.6, in 16-bit fractions: the slope and what is added, for codes of
    /// pointers 8 and 11 without a gain, then large ones with a gain of 2 and of 4.
    #[test]
    fn large_mantissas_are_as_in_the_table() {
        let table: [(u32, u32, [u16; 3]); 6] = [
            (3, 0, [0x1249, 0, 0]),
            (6, 0, [0x0208, 0, 0]),
            (3, 1, [0xd555, 0x4000, 0xeaab]),
            (6, 1, [0xc211, 0x4000, 0xc421]),
            (3, 2, [0xedb7, 0x2000, 0xfb6e]),
            (6, 2, [0xe186, 0x2000, 0xe30c]),
        ];
        let fraction = |value: u16| f32::from(value as i16) / 32768.0;
        for (count, gain, [a, above, below]) in table {
            let long = if gain == 1 { count - 1 } else { count };
            for code in 1 - (1 << (long - 1))..1 << (long - 1) {
                let x = code as f32 / (1 << (long - 1)) as f32;
                let b = if code >= 0 { above } else { below };
                let expected = x + fraction(a) * x + fraction(b);
                // The mark, unless there is no gain, and the code.
                let mask = (1u32 << long) - 1;
                let mark = if gain == 0 {
                    0
                } else {
                    1 << (count - gain - 1)
                };
                let word = (mark << long | (code as u32 & mask)).to_be_bytes();
                let mut bits = Bits::new(&word);
                let used = long + if gain == 0 { 0 } else { count - gain };
                bits.skip(32 - used as usize);
                let value = adaptive(&mut bits, count, gain);
                assert!(
                    (value - expected).abs() < 3e-5,
                    "{count} {gain} {code}: {value}"
                );
                assert_eq!(bits.position(), 32);
            }
        }
    }

    #[test]
    fn small_mantissas_are_divided_by_the_gain() {
        let mut bits = Bits::new(&[0b0110_0110]);
        assert_eq!(adaptive(&mut bits, 5, 1), 6.0 / 16.0);
        assert_eq!(adaptive(&mut bits, 5, 2), 3.0 / 16.0);
    }

    #[test]
    fn groups_are_shared_between_channels() {
        // 1, 0, -1 thirds in one group of five bits
        let mut mantissas = Mantissas::new();
        let code = 2 * 9 + 3;
        let data = [(code << 3) as u8, 0];
        let mut bits = Bits::new(&data);
        let mut out = [0.0; 2];
        mantissas
            .read(&mut bits, &[1, 1], &[0, 1], &mut out)
            .unwrap();
        assert_eq!(out, [2.0 / 3.0, 0.0]);
        mantissas
            .read(&mut bits, &[1, 0], &[1, 1], &mut out)
            .unwrap();
        assert_eq!(out, [-1.0 / 3.0, 0.0]);
        assert_eq!(bits.position(), 5);
    }

    #[test]
    fn codes_without_a_meaning_are_an_error() {
        for (pointer, code) in [(1, 27u8 << 3), (2, 125 << 1), (3, 7 << 5), (4, 121 << 1)] {
            let data = [code, 0];
            let mut out = [0.0];
            let read = Mantissas::new().read(&mut Bits::new(&data), &[pointer], &[0], &mut out);
            assert!(read.is_err(), "{pointer}");
        }
    }
}
