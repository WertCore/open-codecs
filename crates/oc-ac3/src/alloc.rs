//! How many bits each mantissa has: the parametric bit allocation (clause 6.2.2),
//! in integers as the specification has it.

use crate::tables::*;

/// Adjustments to the masking curve that the encoder sends (clause 6.2.2.6).
#[derive(Clone, Copy, Default)]
pub struct Delta {
    pub count: usize,
    /// Bands to skip, bands that follow, and what these get.
    pub segments: [(u8, u8, i16); 8],
}

/// What is the same for all channels of a block.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Model {
    pub slow_decay: i32,
    pub fast_decay: i32,
    pub slow_gain: i32,
    pub knee: i32,
    pub floor: i32,
}

impl Model {
    pub fn new(slow_decay: u32, fast_decay: u32, slow_gain: u32, knee: u32, floor: u32) -> Model {
        Model {
            slow_decay: SLOW_DECAY[slow_decay as usize & 3],
            fast_decay: FAST_DECAY[fast_decay as usize & 3],
            slow_gain: SLOW_GAIN[slow_gain as usize & 3],
            knee: DB_PER_BIT[knee as usize & 3],
            floor: FLOOR[floor as usize & 7],
        }
    }
}

/// What differs from channel to channel.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Params {
    /// `fgaincod`
    pub fast_gain: u32,
    /// `snroffset`
    pub offset: i32,
    /// Where the fast and the slow leak of the coupling channel start.
    pub leak: (i32, i32),
}

/// The bands of a channel with the bins `start..end`.
fn bands(start: usize, end: usize) -> (usize, usize) {
    let band = |bin: usize| BAND_START.partition_point(|&first| usize::from(first) <= bin) - 1;
    (band(start), band(end - 1) + 1)
}

/// The power in each band, from the exponents of the bins `start..end`.
pub fn integrate(exps: &[u8; 256], start: usize, end: usize, power: &mut [i16; BANDS]) {
    let (first, last) = bands(start, end);
    for (band, power) in power.iter_mut().enumerate().take(last).skip(first) {
        let from = usize::from(BAND_START[band]).max(start);
        let to = usize::from(BAND_START[band + 1]).min(end);
        let mut sum = density(exps[from]);
        for &exp in &exps[from + 1..to] {
            let next = density(exp);
            let more = LOG_ADD[((sum - next).unsigned_abs() as usize >> 1).min(255)];
            sum = sum.max(next) + i32::from(more);
        }
        *power = sum as i16;
    }
}

fn density(exp: u8) -> i32 {
    3072 - (i32::from(exp) << 7)
}

/// Raises the curve below loud low bands, `calc_lowcomp()`.
fn compensation(now: i32, power: i32, next: i32, band: usize) -> i32 {
    match band {
        0..=19 if power + 256 == next => [384, 320][usize::from(band >= 7)],
        0..=19 if power > next => (now - 64).max(0),
        0..=19 => now,
        _ => (now - 128).max(0),
    }
}

/// The level in each band below which nothing is heard.
pub fn mask(
    power: &[i16; BANDS],
    (start, end): (usize, usize),
    model: &Model,
    params: &Params,
    hearing: &[i16; BANDS],
    delta: &Delta,
    mask: &mut [i16; BANDS],
) {
    let (first, last) = bands(start, end);
    let fast_gain = 0x80 * (params.fast_gain as i32 + 1);
    let level = |band: usize| i32::from(power[band]);
    let mut excite = [0; BANDS];
    let (mut fast, mut slow) = params.leak;
    // For low bands only. The specification has it for channels that start at band 0,
    // and leaves it out for the last one of the low frequency channel. Enhanced coupling
    // can start at band 13, where CoreAudio does the same for what ends and what starts.
    let mut low = 0;
    let compensate = |low: &mut i32, band: usize| {
        if band + 1 < last {
            *low = compensation(*low, level(band), level(band + 1), band);
        }
    };
    let mut begin = first;
    if first == 0 {
        for band in 0..2 {
            compensate(&mut low, band);
            excite[band] = level(band) - fast_gain - low;
        }
        begin = 7;
        for band in 2..7 {
            compensate(&mut low, band);
            fast = level(band) - fast_gain;
            slow = level(band) - model.slow_gain;
            excite[band] = fast - low;
            if band + 1 < last && level(band) <= level(band + 1) {
                begin = band + 1;
                break;
            }
        }
    }
    for band in begin..last {
        fast = (fast - model.fast_decay).max(level(band) - fast_gain);
        slow = (slow - model.slow_decay).max(level(band) - model.slow_gain);
        if band < 22 {
            compensate(&mut low, band);
            excite[band] = (fast - low).max(slow);
        } else {
            excite[band] = fast.max(slow);
        }
    }
    for band in first..last {
        let knee = (model.knee - level(band)).max(0) >> 2;
        mask[band] = (excite[band] + knee).max(i32::from(hearing[band])) as i16;
    }
    // Counted from the first band of the coupling channel, which CoreAudio does too.
    // The pseudo code starts from 0, as only the other channels do.
    let mut band = first;
    for &(skip, count, change) in &delta.segments[..delta.count] {
        band += usize::from(skip);
        for _ in 0..count {
            // Those past the end are an error of their own.
            if let Some(mask) = mask.get_mut(band) {
                *mask += change;
            }
            band += 1;
        }
    }
}

/// The pointers from `table` for the bins `start..end`.
pub fn allocate(
    exps: &[u8; 256],
    (start, end): (usize, usize),
    mask: &[i16; BANDS],
    offset: i32,
    floor: i32,
    table: &[u8; 64],
    pointers: &mut [u8; 256],
) {
    let (first, last) = bands(start, end);
    for (band, &mask) in mask.iter().enumerate().take(last).skip(first) {
        let from = usize::from(BAND_START[band]).max(start);
        let to = usize::from(BAND_START[band + 1]).min(end);
        let mask = ((i32::from(mask) - offset - floor).max(0) & 0x1fe0) + floor;
        for (pointer, &exp) in pointers[from..to].iter_mut().zip(&exps[from..to]) {
            *pointer = table[((density(exp) - mask) >> 5).clamp(0, 63) as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_cover_the_bins() {
        assert_eq!(bands(0, 7), (0, 7));
        assert_eq!(bands(0, 253), (0, 50));
        // Table 6.13
        assert_eq!(bands(37, 73), (31, 39));
        assert_eq!(bands(27, 32), (27, 30));
        assert!(BAND_START.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn the_table_adds_powers() {
        // 128 is a factor of 4 in power.
        for (half, &more) in LOG_ADD.iter().enumerate() {
            let exact = 64.0 * (1.0 + 2f64.powf(-(half as f64) / 32.0)).log2();
            assert!(
                (f64::from(more) - exact).abs() <= 1.0,
                "{half}: {more}, {exact}"
            );
        }
        assert!(LOG_ADD.windows(2).all(|pair| pair[0] >= pair[1]));
    }

    #[test]
    fn pointers_grow_with_the_level() {
        assert!(BAP.windows(2).all(|p| p[0] <= p[1] && p[1] - p[0] <= 1));
        assert!(HEBAP.windows(2).all(|p| p[0] <= p[1] && p[1] - p[0] <= 1));
        assert_eq!((BAP[63], HEBAP[63]), (15, 19));
    }
}
