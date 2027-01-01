//! Quantisation (4.6.2) and noiseless coding (4.6.3).

use std::sync::OnceLock;

use oc_aac::tables::{SCALEFACTOR_BITS, SCALEFACTOR_CODES, SPECTRAL_BITS, SPECTRAL_CODES};
use oc_bitstream::BitWriter;

use crate::model::{decibels, Layout, Spectrum};
use crate::Error;

const LARGEST: usize = 8191;
/// Added before a value is cut to an integer. Less than a half, as small values are
/// more frequent than larger ones.
const ROUND: f32 = 0.4054;
/// Between scale factors that follow each other.
const MOST_STEP: i32 = 60;
const NEVER: u32 = 1 << 24;

struct Powers {
    /// n to the power of 4/3.
    back: Vec<f32>,
    /// 2 to the power of -3/16 (s - 100), and of (s - 100) / 4.
    fine: Vec<f32>,
    step: Vec<f32>,
}

fn powers() -> &'static Powers {
    static POWERS: OnceLock<Powers> = OnceLock::new();
    POWERS.get_or_init(|| Powers {
        back: (0..=LARGEST + 1).map(|n| (n as f64).powf(4.0 / 3.0) as f32).collect(),
        fine: (0..256).map(|s| 2f64.powf(-0.1875 * (s - 100) as f64) as f32).collect(),
        step: (0..256).map(|s| 2f64.powf(0.25 * (s - 100) as f64) as f32).collect(),
    })
}

/// A channel of a packet, ready to be written.
pub struct Coded {
    values: Vec<i16>,
    /// By band; for books of 0 it is not written.
    scales: Vec<i32>,
    books: Vec<u8>,
    global: i32,
    /// Bands of each group up to the last that has anything.
    pub used_bands: usize,
}

impl Coded {
    /// `margin` decibels are taken off the noise allowed.
    pub fn new(spectrum: &Spectrum, margin: f32) -> Coded {
        let layout = &spectrum.layout;
        let bands = layout.starts.len() - 1;
        let factor = decibels(-margin);
        let mut coded = Coded {
            values: vec![0; spectrum.values.len()],
            scales: vec![0; bands],
            books: vec![0; bands],
            global: 100,
            used_bands: 0,
        };
        let mut raised = [0f32; 1024];
        for (raised, value) in raised.iter_mut().zip(&spectrum.values) {
            let size = value.abs();
            *raised = (size * size.sqrt()).sqrt();
        }
        let mut full = vec![false; bands];
        for (band, (full, scale)) in full.iter_mut().zip(&mut coded.scales).enumerate() {
            let lines = layout.lines(band);
            let (exact, raised) = (&spectrum.values[lines.clone()], &raised[lines]);
            if let Some(coarsest) = coarsest(exact, raised, spectrum.allowed[band] * factor) {
                *scale = coarsest;
                *full = true;
            }
        }
        let quantise = |values: &mut [i16], scales: &[i32], band: usize| {
            let lines = layout.lines(band);
            let fine = powers().fine[scales[band] as usize];
            for ((value, raised), exact) in values[lines.clone()].iter_mut().zip(&raised[lines.clone()]).zip(&spectrum.values[lines]) {
                let size = ((raised * fine + ROUND) as i32).min(LARGEST as i32) as i16;
                *value = if *exact < 0.0 { -size } else { size };
            }
        };
        (0..bands).filter(|&band| full[band]).for_each(|band| quantise(&mut coded.values, &coded.scales, band));
        // Bands that are written one after the other may differ by 60, and loud ones
        // win. A band without values has no scale of its own, and a larger scale can
        // take the values from a band, so this goes on until nothing changes.
        loop {
            let used: Vec<usize> = (0..bands).filter(|&band| coded.filled(layout, band)).collect();
            let before = coded.scales.clone();
            for pair in used.windows(2) {
                coded.scales[pair[1]] = coded.scales[pair[1]].max(coded.scales[pair[0]] - MOST_STEP);
            }
            for pair in used.windows(2).rev() {
                coded.scales[pair[0]] = coded.scales[pair[0]].max(coded.scales[pair[1]] - MOST_STEP);
            }
            if before == coded.scales {
                break;
            }
            used.into_iter().filter(|&band| before[band] != coded.scales[band]).for_each(|band| quantise(&mut coded.values, &coded.scales, band));
        }
        for group in 0..layout.groups.len() {
            let group = layout.group(group);
            let filled = group.clone().rev().find(|&band| coded.values[layout.lines(band)].iter().any(|&v| v != 0));
            coded.used_bands = coded.used_bands.max(filled.map_or(0, |band| band + 1 - group.start));
        }
        coded
    }

    /// individual_channel_stream() (table 4.50). `info` writes what follows the
    /// global gain.
    pub fn write(&self, out: &mut BitWriter, layout: &Layout, info: impl Fn(&mut BitWriter)) -> Result<(), Error> {
        let long = layout.groups.len() == 1 && layout.groups[0] == 1;
        let sections: Vec<Vec<(u8, usize)>> =
            (0..layout.groups.len()).map(|group| self.sections(layout, group, long)).collect();
        let mut books = self.books.clone();
        for (group, sections) in sections.iter().enumerate() {
            let mut band = layout.group(group).start;
            for &(book, count) in sections {
                books[band..band + count].fill(book);
                band += count;
            }
        }
        // A band without values in a section with a book has the scale of the one
        // before, or the first.
        let first = (0..books.len()).find(|&band| books[band] != 0 && self.filled(layout, band));
        let global = first.map_or(self.global, |band| self.scales[band]);
        out.u(u8::try_from(global).map_err(|_| Error::Scale)? as u32, 8);
        info(out);
        for sections in &sections {
            let bits = if long { 5 } else { 3 };
            let all = (1usize << bits) - 1;
            for &(book, count) in sections {
                out.u(book as u32, 4);
                (0..count / all).for_each(|_| out.u(all as u32, bits));
                out.u((count % all) as u32, bits);
            }
        }
        let mut last = global;
        for group in 0..layout.groups.len() {
            for band in layout.group(group).take(self.used_bands).filter(|&band| books[band] != 0) {
                let scale = if self.filled(layout, band) { self.scales[band] } else { last };
                let index = usize::try_from(scale - last + MOST_STEP).ok().filter(|_| (0..256).contains(&scale));
                let code = index.and_then(|index| Some((*SCALEFACTOR_CODES.get(index)?, *SCALEFACTOR_BITS.get(index)?)));
                let (code, bits) = code.ok_or(Error::Scale)?;
                out.u(code, bits as u32);
                last = scale;
            }
        }
        // No pulses, no TNS, no gain control.
        out.u(0, 3);
        for group in 0..layout.groups.len() {
            for band in layout.group(group).take(self.used_bands).filter(|&band| books[band] != 0) {
                write_values(out, &self.values[layout.lines(band)], books[band] as usize);
            }
        }
        Ok(())
    }

    fn filled(&self, layout: &Layout, band: usize) -> bool {
        self.values[layout.lines(band)].iter().any(|&v| v != 0)
    }

    /// The shortest choice of books for a group.
    fn sections(&self, layout: &Layout, group: usize, long: bool) -> Vec<(u8, usize)> {
        let head = if long { 9 } else { 7 };
        // What it takes up to a band when that has a book, and where its section began.
        let mut best: Vec<[(u32, u16); 12]> = Vec::with_capacity(self.used_bands);
        for (n, band) in layout.group(group).take(self.used_bands).enumerate() {
            let costs = costs(&self.values[layout.lines(band)]);
            let before = best.last().map_or((0, [(NEVER, 0); 12]), |row| (row.iter().map(|b| b.0).min().unwrap_or(0), *row));
            best.push(std::array::from_fn(|book| {
                let new = (before.0 + head, n as u16);
                let (cost, start) = if before.1[book].0 <= new.0 { before.1[book] } else { new };
                ((cost + costs[book]).min(NEVER), start)
            }));
        }
        let mut sections = Vec::new();
        let mut end = best.len();
        while end > 0 {
            let row = &best[end - 1];
            let book = (0..12).min_by_key(|&book| row[book].0).unwrap_or(11);
            let start = row[book].1 as usize;
            sections.push((book as u8, end - start));
            end = start;
        }
        sections.reverse();
        sections
    }
}

/// The largest scale factor with no more noise than allowed. `None` when silence is
/// no more than that either.
fn coarsest(exact: &[f32], raised: &[f32], allowed: f32) -> Option<i32> {
    let energy: f32 = exact.iter().map(|v| v * v).sum();
    if energy <= allowed {
        return None;
    }
    let powers = powers();
    let peak = raised.iter().fold(0f32, |a, &b| a.max(b));
    // The finest that keeps the largest value within the code.
    let least = (100.0 + (peak / (LARGEST as f32 - 0.5)).max(1e-20).log2() / 0.1875).ceil().clamp(0.0, 255.0) as i32;
    let noise = |scale: i32| {
        let (fine, step) = (powers.fine[scale as usize], powers.step[scale as usize]);
        let mut sum = 0f32;
        for (exact, raised) in exact.iter().zip(raised) {
            let size = (raised * fine + ROUND) as i32 as usize;
            let miss = exact.abs() - powers.back[size.min(LARGEST)] * step;
            sum += miss * miss;
        }
        sum
    };
    // From the slope of the curve: a step of 4/3 x^(1/4) s^(3/4), and the noise of
    // even values a twelfth of its square.
    let roots: f32 = exact.iter().map(|v| v.abs().sqrt()).sum();
    let guess = (allowed * 6.75 / roots.max(1e-9)).log2() / 0.375 + 100.0;
    let mut scale = (guess as i32).clamp(least, 255);
    if noise(scale) <= allowed {
        while scale < 255 && noise(scale + 1) <= allowed {
            scale += 1;
        }
    } else {
        while scale > least && noise(scale) > allowed {
            scale -= 1;
        }
    }
    Some(scale)
}

/// Bits of the values in each of the books, 0 to 11.
fn costs(values: &[i16]) -> [u32; 12] {
    let most = values.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) as usize;
    let mut costs = [NEVER; 12];
    if most == 0 {
        costs[0] = 0;
    }
    for book in 1..=11 {
        let (size, _, largest) = shape(book);
        if most > largest && book != 11 {
            continue;
        }
        let bits = SPECTRAL_BITS[book - 1];
        let mut sum = 0;
        for part in values.chunks_exact(size) {
            let (index, signs) = place(part, book);
            sum += bits[index] as u32 + signs;
        }
        if book == 11 && most > 15 {
            sum += values.iter().map(|v| v.unsigned_abs() as u32).filter(|&v| v > 15).map(|v| 2 * v.ilog2() - 3).sum::<u32>();
        }
        costs[book] = sum;
    }
    costs
}

/// Values in a code word, whether it has the signs, and the largest value.
fn shape(book: usize) -> (usize, bool, usize) {
    match book {
        1 | 2 => (4, true, 1),
        3 | 4 => (4, false, 2),
        5 | 6 => (2, true, 4),
        7 | 8 => (2, false, 7),
        9 | 10 => (2, false, 12),
        _ => (2, false, 16),
    }
}

/// The index of a code word, and the bits of signs after it.
#[inline]
fn place(part: &[i16], book: usize) -> (usize, u32) {
    let (_, signed, largest) = shape(book);
    let radix = if signed { 2 * largest + 1 } else { largest + 1 };
    let (mut index, mut signs) = (0, 0);
    for &value in part {
        let digit = if signed {
            (value as i32 + largest as i32) as usize
        } else {
            signs += (value != 0) as u32;
            (value.unsigned_abs() as usize).min(largest)
        };
        index = index * radix + digit;
    }
    (index, signs)
}

fn write_values(out: &mut BitWriter, values: &[i16], book: usize) {
    let (size, signed, _) = shape(book);
    for part in values.chunks_exact(size) {
        let (index, _) = place(part, book);
        out.u(SPECTRAL_CODES[book - 1][index] as u32, SPECTRAL_BITS[book - 1][index] as u32);
        if !signed {
            part.iter().filter(|&&v| v != 0).for_each(|&v| out.flag(v < 0));
        }
        if book == 11 {
            for size in part.iter().map(|v| v.unsigned_abs() as u32).filter(|&v| v > 15) {
                // Ones, a zero, and the value below its highest bit.
                let bits = size.ilog2();
                out.u((1 << (bits - 3)) - 2, bits - 3);
                out.u(size - (1 << bits), bits);
            }
        }
    }
}
