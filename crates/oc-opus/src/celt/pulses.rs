//! The codebook of pulses: all vectors of `n` whole numbers whose sizes have the
//! sum `k` (RFC 6716, sections 4.3.4.1 and 4.3.4.2).

use crate::range::RangeDecoder;

/// The widest band: 20 ms of the last one.
pub const WIDEST: usize = 176;
/// The most pulses of any codebook that is used.
const MOST_PULSES: usize = 128;
/// So many numbers of pulses a band can choose from at most.
const MOST_CHOICES: usize = 40;

/// V(n, k), the size of the codebook, or 2^32 for all that are not smaller.
const fn next_sizes(row: &[u64; MOST_PULSES + 2]) -> [u64; MOST_PULSES + 2] {
    // V(n, k) = V(n - 1, k) + V(n, k - 1) + V(n - 1, k - 1)
    let mut next = [1; MOST_PULSES + 2];
    let mut k = 1;
    while k < next.len() {
        let sum = row[k] + next[k - 1] + row[k - 1];
        next[k] = if sum < 1 << 32 { sum } else { 1 << 32 };
        k += 1;
    }
    next
}

const fn sizes_of_0() -> [u64; MOST_PULSES + 2] {
    let mut row = [0; MOST_PULSES + 2];
    row[0] = 1;
    row
}

/// Where the rows of [`PREFIXES`] start.
static ROWS: [u16; WIDEST + 2] = count().0;
const TOTAL: usize = count().1;

const fn count() -> ([u16; WIDEST + 2], usize) {
    let mut starts = [0; WIDEST + 2];
    let mut total = 0;
    let mut row = sizes_of_0();
    let mut n = 1;
    while n <= WIDEST {
        row = next_sizes(&row);
        starts[n] = total as u16;
        let mut k = 0;
        while k <= MOST_PULSES && (k == 0 || row[k] < 1 << 32) {
            total += 1;
            k += 1;
        }
        n += 1;
    }
    starts[n] = total as u16;
    (starts, total)
}

/// For each `n` and `k`: (V(n - 1, k) + V(n, k)) / 2, the number of vectors that
/// do not start with a negative number. With `k - 1` in place of `k` it is the
/// number of those that start with a positive one.
static PREFIXES: [u32; TOTAL] = {
    let mut all = [0; TOTAL];
    let mut at = 0;
    let mut row = sizes_of_0();
    let mut n = 1;
    while n <= WIDEST {
        let before = row;
        row = next_sizes(&row);
        let mut k = 0;
        while k <= MOST_PULSES && (k == 0 || row[k] < 1 << 32) {
            all[at] = ((before[k] + row[k]) / 2) as u32;
            at += 1;
            k += 1;
        }
        n += 1;
    }
    all
};

fn prefixes(n: usize) -> &'static [u32] {
    &PREFIXES[ROWS[n] as usize..ROWS[n + 1] as usize]
}

/// 8 log2(value), rounded up. The value itself is rounded up to 16 bits before,
/// like in the reference.
pub const fn log2_eighths(value: u32) -> i16 {
    let length = 32 - value.leading_zeros();
    if value & (value - 1) == 0 {
        return (8 * (length - 1)) as i16;
    }
    // From 1 to 2, in Q15.
    let short = if length > 16 {
        let low = length - 16;
        ((value as u64 + (1 << low) - 1) >> low) as u32
    } else {
        value << (16 - length)
    };
    // The eighth power, whose logarithm is the whole part of the result.
    let (mut log, mut power) = (length - 1, (short as u128) << 47);
    let mut round = 0;
    while round < 3 {
        power = (power * power) >> 62;
        log *= 2;
        if power >= 1 << 63 {
            power >>= 1;
            log += 1;
        }
        round += 1;
    }
    log as i16 + (power > 1 << 62) as i16
}

/// The number of pulses of each choice.
pub const fn pulses(choice: usize) -> usize {
    match choice {
        0..=7 => choice,
        _ => (8 + (choice & 7)) << ((choice >> 3) - 1),
    }
}

/// The widths of bands and of their parts.
const WIDTHS: [usize; 23] = [
    1, 2, 3, 4, 6, 8, 9, 11, 12, 16, 18, 22, 24, 32, 36, 44, 48, 64, 72, 88, 96, 144, 176,
];

/// What each choice of pulses costs in eighths of a bit, and their number.
struct Costs {
    bits: [i16; MOST_CHOICES + 1],
    most: u8,
}

static COSTS: [Costs; WIDTHS.len()] = {
    const NONE: Costs = Costs {
        bits: [0; MOST_CHOICES + 1],
        most: 0,
    };
    let mut all = [NONE; WIDTHS.len()];
    let mut row = sizes_of_0();
    let (mut n, mut index) = (0, 0);
    while index < WIDTHS.len() {
        while n < WIDTHS[index] {
            row = next_sizes(&row);
            n += 1;
        }
        let mut choice = 1;
        while choice <= MOST_CHOICES && row[pulses(choice)] < 1 << 32 {
            all[index].bits[choice] = log2_eighths(row[pulses(choice)] as u32);
            all[index].most = choice as u8;
            choice += 1;
        }
        index += 1;
    }
    all
};

/// Which of [`WIDTHS`] a width is.
static INDEX: [u8; WIDEST + 1] = {
    let mut table = [0; WIDEST + 1];
    let mut index = 0;
    while index < WIDTHS.len() {
        table[WIDTHS[index]] = index as u8;
        index += 1;
    }
    table
};

/// The costs of 0 and more pulses in a band of this width.
pub fn costs(width: usize) -> &'static [i16] {
    let costs = &COSTS[INDEX[width] as usize];
    &costs.bits[..=costs.most as usize]
}

/// The choice whose cost is the nearest to `bits`, the smaller one of two.
pub fn nearest(costs: &[i16], bits: i32) -> usize {
    let above = costs.partition_point(|&cost| i32::from(cost) < bits);
    match above {
        0 => 0,
        _ if above == costs.len() => above - 1,
        _ => {
            let (low, high) = (i32::from(costs[above - 1]), i32::from(costs[above]));
            above - (bits - low <= high - bits) as usize
        }
    }
}

/// Reads a vector with `k` pulses, and returns the sum of its squares.
#[inline]
pub fn read(range: &mut RangeDecoder, vector: &mut [i32], mut k: usize) -> i32 {
    let n = vector.len();
    let row = prefixes(n);
    let mut index = range.uniform(row[k] + row[k - 1]);
    let mut energy = 0;
    // The rows of n, n - 1 and so on are one before the other.
    let starts = ROWS[1..=n].iter().rev();
    for (value, &start) in vector.iter_mut().zip(starts) {
        *value = 0;
        if k == 0 {
            continue;
        }
        // Up to `k` in place, which every row has that gets here.
        let row = &PREFIXES[usize::from(start)..][..=k];
        let mut first = row[k];
        let negative = index >= first;
        if negative {
            index -= first;
        }
        let before = k;
        // The vectors with larger numbers here come first.
        loop {
            first = if k > 0 { row[k - 1] } else { 0 };
            if first <= index {
                break;
            }
            k -= 1;
        }
        index -= first;
        if k != before {
            let size = (before - k) as i32;
            energy += size * size;
            *value = if negative { -size } else { size };
        }
    }
    energy
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(n: usize, k: usize) -> u64 {
        match (n, k) {
            (_, 0) => 1,
            (0, _) => 0,
            _ => size(n - 1, k) + size(n, k - 1) + size(n - 1, k - 1),
        }
    }

    #[test]
    fn sizes_follow_from_their_definition() {
        for n in 1..7 {
            for k in 1..7 {
                let row = prefixes(n);
                assert_eq!(u64::from(row[k]) + u64::from(row[k - 1]), size(n, k));
            }
        }
        assert_eq!(costs(1), [&[0][..], &[8; 40]].concat());
        assert_eq!(costs(176), [0, 68, 128, 183, 235]);
        // Rounding to 16 bits matters here only.
        assert_eq!(costs(11)[9], 178);
        for &width in &WIDTHS {
            let most = pulses(costs(width).len() - 1);
            assert!(prefixes(width).len() > most);
        }
    }

    #[test]
    fn logarithms_are_rounded_up() {
        for value in 1..40_000u32 {
            let exact = 8.0 * f64::from(value).log2();
            assert_eq!(f64::from(log2_eighths(value)), exact.ceil(), "{value}");
        }
    }

    #[test]
    fn every_vector_has_its_index() {
        // The inverse, from section 5.3.8.2.
        fn index(vector: &[i32]) -> u64 {
            let half = |n: usize, k: usize| (size(n - 1, k) + size(n, k)) / 2;
            let (mut i, mut k) = (0, 0usize);
            for (j, &x) in vector.iter().enumerate().rev() {
                let n = vector.len() - j;
                if k > 0 {
                    i += half(n, k - 1);
                }
                k += x.unsigned_abs() as usize;
                if x < 0 {
                    i += half(n, k);
                }
            }
            i
        }
        let data: Vec<u8> = (0..3000u32).map(|i| ((i * 7919) >> 5) as u8).collect();
        for (n, k) in [(2, 5), (3, 4), (5, 3), (4, 7), (6, 1)] {
            let (mut a, mut b) = (RangeDecoder::new(&data), RangeDecoder::new(&data));
            for _ in 0..200 {
                let mut vector = vec![0; n];
                let energy = read(&mut a, &mut vector, k);
                assert_eq!(energy, vector.iter().map(|x| x * x).sum::<i32>());
                assert_eq!(vector.iter().map(|x| x.abs()).sum::<i32>(), k as i32);
                assert_eq!(index(&vector), b.uniform(size(n, k) as u32).into());
            }
        }
    }
}
