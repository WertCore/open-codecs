//! Line spectral frequencies and the prediction filters they stand for
//! (RFC 6716, section 4.2.7.5).

use super::tables as t;
use crate::range::RangeDecoder;

/// The most coefficients of a prediction filter.
pub const MOST_ORDER: usize = 16;

/// What the frequencies of NB and MB, or of WB, are coded with.
pub struct Codebook {
    stage1: &'static [[u8; 32]; 2],
    stage2: &'static [[u8; 9]; 8],
    first_letter: u8,
    letters: fn(usize) -> &'static [u8],
    lists: fn(usize) -> &'static [u8],
    vectors: fn(usize) -> &'static [u8],
    distances: &'static [i32],
    cosine_order: &'static [u8],
    step: i32,
}

pub static NARROW: Codebook = Codebook {
    stage1: &t::LSF_STAGE1[0],
    stage2: &t::LSF_STAGE2_NARROW,
    first_letter: b'a',
    letters: |index| t::LSF_CODEBOOK_NARROW[index],
    lists: |index| t::LSF_LIST_NARROW[index],
    vectors: |index| &t::LSF_VECTORS_NARROW[index],
    distances: &t::LSF_DISTANCE_NARROW,
    cosine_order: &t::LSF_ORDER_NARROW,
    step: 11796,
};

pub static WIDE: Codebook = Codebook {
    stage1: &t::LSF_STAGE1[1],
    stage2: &t::LSF_STAGE2_WIDE,
    first_letter: b'i',
    letters: |index| t::LSF_CODEBOOK_WIDE[index],
    lists: |index| t::LSF_LIST_WIDE[index],
    vectors: |index| &t::LSF_VECTORS_WIDE[index],
    distances: &t::LSF_DISTANCE_WIDE,
    cosine_order: &t::LSF_ORDER_WIDE,
    step: 9830,
};

/// The indices of both stages.
#[derive(Clone, Copy, Default)]
pub struct Indices {
    vector: usize,
    residual: [i8; MOST_ORDER],
}

/// Frequencies from 0 to 1 in Q15, in rising order.
pub type Frequencies = [i16; MOST_ORDER];
/// A prediction filter in Q12.
pub type Filter = [i16; MOST_ORDER];

impl Codebook {
    pub fn order(&self) -> usize {
        self.cosine_order.len()
    }

    pub fn read(&self, range: &mut RangeDecoder, voiced: bool) -> Indices {
        let vector = range.symbol(&self.stage1[voiced as usize]);
        let mut residual = [0; MOST_ORDER];
        for (index, &letter) in residual.iter_mut().zip((self.letters)(vector)) {
            let symbol = range.symbol(&self.stage2[(letter - self.first_letter) as usize]);
            *index = symbol as i8 - 4;
            if index.abs() == 4 {
                *index += index.signum() * range.symbol(&t::LSF_EXTENSION) as i8;
            }
        }
        Indices { vector, residual }
    }

    /// Sections 4.2.7.5.2 and 4.2.7.5.3.
    pub fn frequencies(&self, indices: &Indices) -> Frequencies {
        let order = self.order();
        let vector = (self.vectors)(indices.vector);
        let lists = (self.lists)(indices.vector);
        let mut frequencies = [0; MOST_ORDER];
        let mut residual = 0;
        for k in (0..order).rev() {
            let predicted = match lists.get(k) {
                Some(&list) => (residual * t::LSF_WEIGHTS[(list - b'A') as usize][k]) >> 8,
                None => 0,
            };
            let index = i32::from(indices.residual[k]);
            residual = predicted + ((((index << 10) - index.signum() * 102) * self.step) >> 16);

            let here = i32::from(vector[k]);
            let before = k.checked_sub(1).map_or(0, |k| vector[k].into());
            let after = vector.get(k + 1).map_or(256, |&next| next.into());
            let value = (here << 7) + (residual << 14) / weight(before, here, after);
            frequencies[k] = value.clamp(0, 32767);
        }
        self.stabilize(&mut frequencies[..order]);
        frequencies.map(|frequency| frequency as i16)
    }

    /// Keeps the frequencies apart from each other (section 4.2.7.5.4).
    fn stabilize(&self, f: &mut [i32]) {
        let (order, least) = (f.len(), self.distances);
        for _ in 0..20 {
            let gap = |i: usize| {
                let below = if i > 0 { f[i - 1] } else { 0 };
                let here = if i < order { f[i] } else { 32768 };
                here - below - least[i]
            };
            // The first of the smallest.
            let i = (0..=order).min_by_key(|&i| gap(i)).unwrap_or(0);
            if gap(i) >= 0 {
                return;
            }
            if i == 0 {
                f[0] = least[0];
            } else if i == order {
                f[order - 1] = 32768 - least[order];
            } else {
                let half = least[i] >> 1;
                let lowest = half + least[..i].iter().sum::<i32>();
                let highest = 32768 - half - least[i + 1..].iter().sum::<i32>();
                let center = ((f[i - 1] + f[i] + 1) >> 1).min(highest).max(lowest);
                f[i - 1] = center - half;
                f[i] = f[i - 1] + least[i];
            }
        }
        f.sort_unstable();
        let mut below = 0;
        for (value, &least) in f.iter_mut().zip(least) {
            // RFC 8251, section 7: no more than 16 bits.
            *value = (*value).max((below + least).min(32767));
            below = *value;
        }
        let mut above = 32768;
        for (value, &least) in f.iter_mut().zip(&least[1..]).rev() {
            *value = (*value).min(above - least);
            above = *value;
        }
    }

    /// Section 4.2.7.5.6.
    pub fn filter(&self, frequencies: &Frequencies) -> Filter {
        let order = self.order();
        let half = order / 2;
        let mut cosines = [0i64; MOST_ORDER];
        for (&to, &frequency) in self.cosine_order.iter().zip(frequencies) {
            let (i, part) = ((frequency >> 8) as usize, i32::from(frequency & 255));
            let (low, high) = (t::COSINE[i], t::COSINE[i + 1]);
            cosines[to as usize] = i64::from((low * 256 + (high - low) * part + 4) >> 3);
        }
        let p = polynomial(&cosines[..order], 0);
        let q = polynomial(&cosines[..order], 1);
        let mut a = [0i32; MOST_ORDER];
        for k in 0..half {
            let sum = p[k + 1].wrapping_add(p[k]);
            let difference = q[k + 1].wrapping_sub(q[k]);
            a[k] = difference.wrapping_neg().wrapping_sub(sum);
            a[order - k - 1] = difference.wrapping_sub(sum);
        }
        let a = &mut a[..order];
        limit_range(a);
        let mut filter = [0; MOST_ORDER];
        for round in 0..16 {
            for (coefficient, &a) in filter.iter_mut().zip(&*a) {
                *coefficient = ((a + 16) >> 5) as i16;
            }
            if is_stable(&filter[..order]) {
                return filter;
            }
            expand(a, 65536 - (2 << round));
        }
        [0; MOST_ORDER]
    }
}

/// The square root of the weight of a residual, in Q9.
fn weight(before: i32, here: i32, after: i32) -> i32 {
    let square = (1024 / (here - before) + 1024 / (after - here)) << 16;
    let length = 32 - square.leading_zeros() as i32;
    let part = (square >> (length - 8)) & 127;
    let root = if length & 1 != 0 { 32768 } else { 46214 } >> ((32 - length) >> 1);
    root + ((213 * part * root) >> 16)
}

/// The first coefficients of the product of every second pair of roots, in Q16.
fn polynomial(cosines: &[i64], first: usize) -> [i32; MOST_ORDER / 2 + 1] {
    let mut product = [0i32; MOST_ORDER / 2 + 1];
    product[0] = 1 << 16;
    for (k, &cosine) in cosines[first..].iter().step_by(2).enumerate() {
        let before = product;
        // The products are symmetric.
        let at = |j: usize| {
            if j == k + 1 {
                k.checked_sub(1).map_or(0, |j| before[j])
            } else {
                before[j]
            }
        };
        for j in 1..=k + 1 {
            let middle = (cosine * i64::from(before[j - 1]) + 32768) >> 16;
            let low = if j >= 2 { before[j - 2] } else { 0 };
            product[j] = at(j).wrapping_add(low).wrapping_sub(middle as i32);
        }
    }
    product
}

/// Multiplies each coefficient with the next power of `chirp`, in Q16.
fn expand(a: &mut [i32], chirp: i32) {
    let mut factor = i64::from(chirp);
    for a in a {
        *a = ((i64::from(*a) * factor) >> 16) as i32;
        factor = (i64::from(chirp) * factor + 32768) >> 16;
    }
}

/// Makes the coefficients fit in 16 bits in Q12 (section 4.2.7.5.7).
fn limit_range(a: &mut [i32]) {
    for _ in 0..10 {
        let mut largest = (0, 0);
        for (k, a) in a.iter().enumerate() {
            let size = a.unsigned_abs();
            if size > largest.1 {
                largest = (k, size);
            }
        }
        let size = ((i64::from(largest.1) + 16) >> 5).min(163_838) as i32;
        if size <= 32767 {
            return;
        }
        let over = (size - 32767) << 14;
        expand(a, 65470 - over / ((size * (largest.0 as i32 + 1)) >> 2));
    }
    for a in a {
        *a = (((i64::from(*a) + 16) >> 5).clamp(-32768, 32767) as i32) << 5;
    }
}

/// Whether the filter has a gain that is not too high (section 4.2.7.5.8).
fn is_stable(filter: &[i16]) -> bool {
    let mut a = [0i32; MOST_ORDER];
    let mut response = 0;
    for (a, &coefficient) in a.iter_mut().zip(filter) {
        *a = i32::from(coefficient) << 12;
        response += i32::from(coefficient);
    }
    if response > 4096 {
        return false;
    }
    let mut inverse_gain = 1i64 << 30;
    for k in (0..filter.len()).rev() {
        if a[k].abs() > 16_773_022 {
            return false;
        }
        let reflection = -i64::from(a[k]) << 7;
        let divisor = (1i64 << 30) - ((reflection * reflection) >> 32);
        inverse_gain = ((inverse_gain * divisor) >> 32) << 2;
        if inverse_gain < 107_374 {
            return false;
        }
        let bits = 64 - divisor.leading_zeros();
        let rough = ((1i64 << 29) - 1) / (divisor >> (bits - 15));
        let error = (1i64 << 29) - (((divisor << (31 - bits)) * rough) >> 16);
        let gain = (rough << 16) + ((error * rough) >> 13);
        let row = a;
        for n in 0..k {
            let product = i64::from(row[k - n - 1]) * reflection;
            let numerator = i64::from(row[n]) - ((product + (1 << 30)) >> 31);
            // RFC 8251, section 6: numbers that do not fit are not stable.
            let numerator = numerator.clamp(i32::MIN.into(), i32::MAX.into());
            let value = (numerator * gain + (1i64 << (bits - 1))) >> bits;
            match i32::try_from(value) {
                Ok(value) => a[n] = value,
                Err(_) => return false,
            }
        }
    }
    true
}
