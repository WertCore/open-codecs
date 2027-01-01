//! How many bits each band gets (RFC 6716, section 4.3.3). The prose leaves out
//! how bands are skipped and how the bits are shared between fine energy and
//! shape; that follows `rate.c` of the appendix. All bits are in eighths.

use super::pulses::log2_eighths;
use super::tables::{ALLOCATION, BANDS, CAPS, EDGES};
use super::Shape;
use crate::range::RangeDecoder;

const BIT: i32 = 8;
/// The most bits of fine energy per channel.
pub const MOST_FINE: i32 = 8;
/// Bands need this many eighths less for shape, per degree of freedom.
const FINE_OFFSET: i32 = 21;
/// The steps between two rows of [`ALLOCATION`], as a power of 2.
const STEPS: u32 = 6;

#[derive(Default)]
pub struct Allocation {
    /// For the shape of each band.
    pub shape: [i32; BANDS],
    /// Whole bits for the fine energy of each band and channel.
    pub fine: [i32; BANDS],
    /// Bands that come second when bits are left at the end.
    pub second: [bool; BANDS],
    /// The end of the bands that have a shape.
    pub coded: usize,
    /// What is over and can go to any band.
    pub balance: i32,
    /// The first band with intensity stereo.
    pub intensity: usize,
    pub dual: bool,
}

/// The width of a band of 2.5 ms.
fn width(band: usize) -> i32 {
    (EDGES[band + 1] - EDGES[band]) as i32
}

/// The most that a band can use.
pub fn caps(shape: &Shape) -> [i32; BANDS] {
    let (lm, channels) = (shape.lm, shape.channels);
    let mut caps = [0; BANDS];
    for (band, cap) in caps.iter_mut().enumerate() {
        let size = (channels as i32 * width(band)) << lm;
        *cap = ((i32::from(CAPS[lm][channels - 1][band]) + 64) * size) >> 2;
    }
    caps
}

/// Reads which bands get more than others, and returns the sum too.
pub fn read_boosts(
    range: &mut RangeDecoder,
    shape: &Shape,
    caps: &[i32; BANDS],
) -> ([i32; BANDS], i32) {
    let mut boosts = [0; BANDS];
    let (mut log, mut left) = (6, range.size() * BIT);
    let mut sum = 0;
    for band in shape.start..shape.end {
        let size = (shape.channels as i32 * width(band)) << shape.lm;
        let step = (size * BIT).min((6 * BIT).max(size));
        let mut next = log;
        while range.used_eighths() + next as i32 * BIT < left && boosts[band] < caps[band] {
            if !range.bit(next) {
                break;
            }
            boosts[band] += step;
            sum += step;
            left -= step;
            next = 1;
        }
        if boosts[band] > 0 {
            log = (log - 1).max(2);
        }
    }
    (boosts, sum)
}

/// What is known before the bits are shared out.
pub struct Request<'a> {
    pub caps: &'a [i32; BANDS],
    pub boosts: &'a [i32; BANDS],
    /// From 0, for more bits in low bands, to 10.
    pub trim: i32,
    /// All there is.
    pub total: i32,
}

impl Allocation {
    pub fn read(range: &mut RangeDecoder, shape: &Shape, request: &Request) -> Allocation {
        let &Shape {
            start,
            end,
            lm,
            channels,
            ..
        } = shape;
        let bands = start..end;
        let floor = channels as i32 * BIT;
        let caps = request.caps;

        let mut total = request.total.max(0);
        let mut reserve = |bits: i32| {
            let there = total >= bits;
            total -= if there { bits } else { 0 };
            if there {
                bits
            } else {
                0
            }
        };
        let for_skip = reserve(BIT);
        let (mut for_intensity, mut for_dual) = (0, 0);
        if channels == 2 {
            for_intensity = reserve(choice_bits(end - start));
            if for_intensity > 0 {
                for_dual = reserve(BIT);
            }
        }

        // Less than this is not enough for a shape.
        let mut least = [0; BANDS];
        let mut tilt = [0; BANDS];
        for band in bands.clone() {
            least[band] = floor.max(((3 * width(band)) << lm << 3) >> 4);
            let slope = request.trim - 5 - lm as i32;
            let above = (end - band - 1) as i32;
            tilt[band] = (channels as i32 * width(band) * slope * above * (1 << (lm + 3))) >> 6;
            if width(band) << lm == 1 {
                tilt[band] -= floor;
            }
        }
        // The bits of a quality without and with its boosts.
        let plain = |row: usize, band: usize| {
            let bits = i32::from(ALLOCATION[band][row]);
            match (channels as i32 * width(band) * bits) << lm >> 2 {
                0 => 0,
                bits => (bits + tilt[band]).max(0),
            }
        };
        // From the highest band that gets enough on, all bands get what they want.
        let settle = |want: &dyn Fn(usize) -> i32, bits: &mut [i32; BANDS]| {
            let mut enough = false;
            let mut sum = 0;
            for band in bands.clone().rev() {
                let want = want(band);
                enough |= want >= least[band];
                bits[band] = if enough {
                    want.min(caps[band])
                } else if want >= floor {
                    floor
                } else {
                    0
                };
                sum += bits[band];
            }
            sum
        };

        let mut bits = [0; BANDS];
        let rows = ALLOCATION[0].len();
        let (mut low, mut high) = (1, rows - 1);
        while low <= high {
            let middle = (low + high) / 2;
            let want = |band: usize| plain(middle, band) + request.boosts[band];
            if settle(&want, &mut bits) > total {
                high = middle - 1;
            } else {
                low = middle + 1;
            }
        }
        // Between the last row that fits and the next.
        let (high, low) = (low, low - 1);
        let mut from = [0; BANDS];
        let mut span = [0; BANDS];
        // Bands that were boosted, and all below, are not skipped.
        let mut keep = start;
        for band in bands.clone() {
            let boost = request.boosts[band];
            from[band] = plain(low, band) + if low > 0 { boost } else { 0 };
            let to = if high < rows {
                plain(high, band)
            } else {
                (caps[band] + if caps[band] > 0 { tilt[band] } else { 0 }).max(0)
            };
            span[band] = (to + boost - from[band]).max(0);
            if boost > 0 {
                keep = band;
            }
        }
        let want = |part: i32| move |band: usize| from[band] + ((part * span[band]) >> STEPS);
        let (mut low, mut high) = (0, 1 << STEPS);
        for _ in 0..STEPS {
            let middle = (low + high) / 2;
            if settle(&want(middle), &mut bits) > total {
                high = middle;
            } else {
                low = middle;
            }
        }
        let mut sum = settle(&want(low), &mut bits);

        let bins = |coded: usize| (EDGES[coded] - EDGES[start]) as i32;
        let mut coded = end;
        loop {
            let band = coded - 1;
            if band <= keep {
                // The bit that would have ended the skipping is not needed.
                total += for_skip;
                break;
            }
            let left = total - sum;
            let per_bin = left / bins(coded);
            let rest = left - per_bin * bins(coded) - bins(band);
            let mut here = bits[band] + per_bin * width(band) + rest.max(0);
            if here >= least[band].max(floor + BIT) {
                if range.bit(1) {
                    break;
                }
                sum += BIT;
                here -= BIT;
            }
            sum -= bits[band] + for_intensity;
            if for_intensity > 0 {
                for_intensity = choice_bits(band - start);
            }
            sum += for_intensity;
            bits[band] = if here >= floor { floor } else { 0 };
            sum += bits[band];
            coded -= 1;
        }

        let mut intensity = 0;
        if for_intensity > 0 {
            intensity = start + range.uniform((coded + 1 - start) as u32) as usize;
        }
        if intensity <= start {
            total += for_dual;
            for_dual = 0;
        }
        let dual = for_dual > 0 && range.bit(1);

        // What is left goes to all bins alike, and the rest to the lowest.
        let left = total - sum;
        let per_bin = left / bins(coded);
        let mut rest = left - per_bin * bins(coded);
        for (band, bits) in bits.iter_mut().enumerate().take(coded).skip(start) {
            let more = rest.min(width(band));
            *bits += per_bin * width(band) + more;
            rest -= more;
        }

        let mut result = Allocation {
            coded,
            intensity,
            dual,
            ..Allocation::default()
        };
        for (band, &bits) in bits.iter().enumerate().take(coded).skip(start) {
            let joint = channels == 2 && !dual && band < intensity;
            result.share(band, bits, caps[band], lm, channels as i32, joint);
        }
        for (band, &bits) in bits.iter().enumerate().take(end).skip(coded) {
            result.fine[band] = bits / floor;
            result.second[band] = result.fine[band] < 1;
        }
        result
    }

    /// Shares the bits of a band between fine energy and shape, and passes on what
    /// neither can use.
    fn share(&mut self, band: usize, bits: i32, cap: i32, lm: usize, channels: i32, joint: bool) {
        let size = width(band) << lm;
        let passed_on = self.balance;
        let mut bits = bits + passed_on;
        let over;
        if size > 1 {
            over = (bits - cap).max(0);
            bits -= over;
            // Mid and side have a degree of freedom more.
            let freedom = channels * size + (joint && size > 2) as i32;
            let log = i32::from(log2_eighths(width(band) as u32)) + lm as i32 * BIT;
            let all_logs = freedom * log;
            let mut offset = (all_logs >> 1) - freedom * FINE_OFFSET;
            if size == 2 {
                offset += (freedom * BIT) >> 2;
            }
            // The second and third bit come later.
            if bits + offset < freedom * 2 * BIT {
                offset += all_logs >> 2;
            } else if bits + offset < freedom * 3 * BIT {
                offset += all_logs >> 3;
            }
            let rounded = bits + offset + ((freedom * BIT) >> 1);
            let fine = (rounded / (freedom * BIT)).max(0);
            let fine = fine.min(bits / BIT / channels).min(MOST_FINE);
            self.fine[band] = fine;
            self.second[band] = fine * freedom * BIT >= bits + offset;
            bits -= channels * fine * BIT;
        } else {
            over = (bits - channels * BIT).max(0);
            bits -= over;
            self.second[band] = true;
        }
        self.balance = over;
        if over > 0 {
            let more = (over / BIT / channels).min(MOST_FINE - self.fine[band]);
            self.fine[band] += more;
            let more = more * channels * BIT;
            self.second[band] = more >= over - passed_on;
            self.balance -= more;
        }
        self.shape[band] = bits;
    }
}

/// The bits of a choice between `bands + 1` bands.
fn choice_bits(bands: usize) -> i32 {
    log2_eighths(bands as u32 + 1).into()
}
