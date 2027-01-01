//! The hierarchical mode: T.81 Annex J. An image is a sequence of frames here,
//! each of which adds its samples to those of the one before, which can have
//! half as many across and down.

use crate::error::{Error, Result};
use crate::marker::FrameHeader;
use crate::scan::{Layout, Plane};

/// The most samples of all components together. A frame with arithmetic coding
/// can be a few bytes for any number of them, and there can be many.
const MOST_SAMPLES: u64 = 1 << 26;
/// The frames can have this many times the samples of the image, or
/// [`MOST_SAMPLES`] if that is more. Those that double in size up to the image
/// have less than two times as many, which leaves two more to refine it.
const MOST_FRAMES: u64 = 4;

/// The image as far as it is decoded.
pub(crate) struct Hierarchy {
    /// That of the DHP segment, which is the whole image.
    pub header: FrameHeader,
    /// By component, modulo 2^16.
    references: Vec<Option<Reference>>,
    /// Whether the next frame has twice the samples across and down, if an EXP
    /// segment came before it, and whether this one has.
    expand: Option<(bool, bool)>,
    expanded: (bool, bool),
    /// Samples that the frames had.
    work: u64,
}

struct Reference {
    width: usize,
    height: usize,
    samples: Vec<u16>,
}

impl Hierarchy {
    pub fn new(header: FrameHeader) -> Hierarchy {
        let references = header.components.iter().map(|_| None).collect();
        Hierarchy { header, references, expand: None, expanded: (false, false), work: 0 }
    }

    /// The EXP segment (B.3.3).
    pub fn read_expansion(&mut self, segment: &[u8]) -> Result<()> {
        let &[factors] = segment else {
            return Err(Error::Malformed("hierarchical expansion is not one byte"));
        };
        if factors & !0x11 != 0 || self.expand.is_some() {
            return Err(Error::Malformed("hierarchical expansion twice or by other than two"));
        }
        self.expand = Some((factors >> 4 == 1, factors & 15 == 1));
        Ok(())
    }

    /// Checks that a frame can be the next one.
    pub fn admit(&mut self, frame: &FrameHeader) -> Result<()> {
        let whole = &self.header;
        if frame.precision != whole.precision {
            return Err(Error::Malformed("hierarchical frames of different precisions"));
        }
        if !frame.differential && self.expand.is_some() {
            return Err(Error::Malformed("hierarchical expansion before a frame that is none of differences"));
        }
        self.expanded = self.expand.take().unwrap_or_default();
        Ok(())
    }

    /// Checks the size of a frame, which is known with its first scan, and that
    /// there are not too many.
    pub fn charge(&mut self, frame: &FrameHeader) -> Result<()> {
        let whole = &self.header;
        if frame.width > whole.width || (whole.height != 0 && frame.height > whole.height) {
            return Err(Error::Malformed("hierarchical frame larger than the image"));
        }
        let size = |header: &FrameHeader| {
            u64::from(header.width) * u64::from(header.height) * header.components.len() as u64
        };
        let image = size(&self.header).max(size(frame));
        if image > MOST_SAMPLES {
            return Err(Error::Unsupported("hierarchical images over 2^26 samples in all components"));
        }
        self.work += size(frame);
        if self.work > MOST_SAMPLES.max(MOST_FRAMES * image) {
            return Err(Error::Unsupported("hierarchical frames with over four times the samples of the image"));
        }
        Ok(())
    }

    /// J.2.1: adds the samples of a frame.
    pub fn add(&mut self, frame: &FrameHeader, planes: Vec<Plane>) -> Result<()> {
        let signed = frame.precision < 16;
        let (across, down) = self.expanded;
        for (component, plane) in frame.components.iter().zip(planes) {
            let index = self.header.components.iter().position(|other| other.id == component.id);
            let index = index.ok_or(Error::Malformed("hierarchical frame has a component the image does not have"))?;
            let (width, height) = (plane.width(), plane.height());
            let reference = match (self.references[index].take(), frame.differential) {
                (None, false) => Reference { width, height, samples: plane.into_samples() },
                (Some(mut reference), true) => {
                    if across {
                        reference.expand_across(width, signed)?;
                    }
                    if down {
                        reference.expand_down(height, signed)?;
                    }
                    if (reference.width, reference.height) != (width, height) {
                        return Err(Error::Malformed("hierarchical frame and its reference differ in size"));
                    }
                    for (sample, difference) in reference.samples.iter_mut().zip(plane.into_samples()) {
                        *sample = sample.wrapping_add(difference);
                    }
                    reference
                }
                (None, true) => return Err(Error::Malformed("hierarchical differences without a reference")),
                (Some(_), false) => return Err(Error::Malformed("hierarchical component begins twice")),
            };
            self.references[index] = Some(reference);
        }
        if self.header.height == 0 {
            // The last frame has the size of the image.
            self.header.height = frame.height;
        }
        Ok(())
    }

    /// The header of the image, and its planes if the frames made them whole.
    pub fn finish(self) -> Result<(FrameHeader, Vec<Plane>)> {
        let layout = Layout::of(&self.header);
        let bits = self.header.precision;
        let planes = self.references.into_iter().zip(&layout.components).map(|(reference, component)| {
            reference
                .filter(|reference| (reference.width, reference.height) == (component.width, component.height))
                .map(|reference| Plane::of_samples(reference.width, reference.height, bits, reference.samples))
                .ok_or(Error::Truncated("hierarchical frames before the image is whole"))
        });
        let planes = planes.collect::<Result<_>>()?;
        Ok((self.header, planes))
    }
}

/// J.1.1.2. The result can be one sample less than twice as large, as the
/// encoder made the size even first.
impl Reference {
    fn expand_across(&mut self, width: usize, signed: bool) -> Result<()> {
        if width.div_ceil(2) != self.width {
            return Err(Error::Malformed("hierarchical frame is not twice as wide as its reference"));
        }
        let mut samples = Vec::with_capacity(width * self.height);
        for line in self.samples.chunks_exact(self.width) {
            samples.extend((0..width).map(|x| match x % 2 {
                0 => line[x / 2],
                _ => between(line[x / 2], line[(x / 2 + 1).min(self.width - 1)], signed),
            }));
        }
        (self.width, self.samples) = (width, samples);
        Ok(())
    }

    fn expand_down(&mut self, height: usize, signed: bool) -> Result<()> {
        if height.div_ceil(2) != self.height {
            return Err(Error::Malformed("hierarchical frame is not twice as high as its reference"));
        }
        let line = |y: usize| &self.samples[y * self.width..(y + 1) * self.width];
        let mut samples = Vec::with_capacity(self.width * height);
        for y in 0..height {
            let (above, below) = (line(y / 2), line((y / 2 + y % 2).min(self.height - 1)));
            samples.extend(above.iter().zip(below).map(|(&a, &b)| between(a, b, signed)));
        }
        (self.height, self.samples) = (height, samples);
        Ok(())
    }
}

/// The sample between two. An image of fewer than 16 bits can have
/// samples below zero on the way.
fn between(a: u16, b: u16, signed: bool) -> u16 {
    if signed {
        ((i32::from(a as i16) + i32::from(b as i16)) / 2) as u16
    } else {
        ((u32::from(a) + u32::from(b)) / 2) as u16
    }
}

#[cfg(test)]
mod tests {
    use crate::arithmetic::tests::{encode_coefficients, encode_difference, Encoder};
    use crate::lossless::tests::{encode, samples, segment, Frame, Source};
    use crate::{decode, probe, Decoder, Error, Picture, Process};

    /// J.1.1.2, one line after the other.
    fn twice_as_wide(lines: &[Vec<u16>], width: usize) -> Vec<Vec<u16>> {
        let line = |line: &Vec<u16>| {
            let mut wide = Vec::new();
            for (n, &a) in line.iter().enumerate() {
                let b = *line.get(n + 1).unwrap_or(&a);
                wide.extend([a, ((u32::from(a) + u32::from(b)) / 2) as u16]);
            }
            wide.truncate(width);
            wide
        };
        lines.iter().map(line).collect()
    }

    fn turned(lines: &[Vec<u16>]) -> Vec<Vec<u16>> {
        (0..lines[0].len()).map(|x| lines.iter().map(|line| line[x]).collect()).collect()
    }

    fn expanded(lines: &[Vec<u16>], (across, down): (bool, bool), width: usize, height: usize) -> Vec<Vec<u16>> {
        let wide = if across { twice_as_wide(lines, width) } else { lines.to_vec() };
        if down {
            turned(&twice_as_wide(&turned(&wide), height))
        } else {
            wide
        }
    }

    fn half((width, height): (usize, usize), (across, down): (bool, bool)) -> (usize, usize) {
        (width.div_ceil(1 + usize::from(across)), height.div_ceil(1 + usize::from(down)))
    }

    /// A frame header or DHP segment.
    fn header(precision: u8, size: (usize, usize), sampling: &[(usize, usize)]) -> Vec<u8> {
        let mut header = vec![precision];
        header.extend((size.1 as u16).to_be_bytes());
        header.extend((size.0 as u16).to_be_bytes());
        header.push(sampling.len() as u8);
        for (n, &(h, v)) in sampling.iter().enumerate() {
            header.extend([n as u8 + 1, (h << 4 | v) as u8, 0]);
        }
        header
    }

    fn expansion(out: &mut Vec<u8>, (across, down): (bool, bool)) {
        if across || down {
            segment(out, 0xDF, &[u8::from(across) << 4 | u8::from(down)]);
        }
    }

    /// An image of lossless frames, each with samples that have nothing to do
    /// with those before, and the components of the last one.
    fn pyramid(
        size: (usize, usize),
        precision: u8,
        sampling: &[(usize, usize)],
        steps: &[(bool, bool)],
        seed: usize,
    ) -> (Vec<u8>, Vec<Vec<Vec<u16>>>) {
        let mut sizes = vec![size];
        for &step in steps.iter().rev() {
            sizes.insert(0, half(sizes[0], step));
        }
        let mut out = vec![0xFF, 0xD8];
        segment(&mut out, 0xDE, &header(precision, size, sampling));
        let mut before: Vec<Vec<Vec<u16>>> = Vec::new();
        for (n, &size) in sizes.iter().enumerate() {
            let mut sources: Vec<Source> = samples(size, precision, seed + n, sampling);
            let transform = if n == 0 && precision > 3 { 2 } else { 0 };
            let most = sampling.iter().map(|s| s.1).max().unwrap();
            let heights: Vec<usize> = sampling.iter().map(|s| (size.1 * s.1).div_ceil(most)).collect();
            let targets = sources.iter().zip(&heights).map(|(source, &height)| {
                let line = |line: &Vec<u16>| line[..source.width].iter().map(|s| s >> transform << transform).collect();
                source.lines[..height].iter().map(line).collect()
            });
            let targets: Vec<Vec<Vec<u16>>> = targets.collect();
            if n > 0 {
                expansion(&mut out, steps[n - 1]);
                for (c, source) in sources.iter_mut().enumerate() {
                    let reference = expanded(&before[c], steps[n - 1], source.width, heights[c]);
                    for (line, reference) in source.lines.iter_mut().zip(&reference) {
                        line.iter_mut().zip(reference).for_each(|(sample, &b)| *sample = sample.wrapping_sub(b));
                    }
                }
            }
            let frame = Frame {
                size,
                precision,
                predictor: if n == 0 { 1 + (seed % 7) as u8 } else { 0 },
                transform,
                bounds: None,
                interval: [0, 2][seed % 2],
                sources,
            };
            let data = encode(&frame);
            out.extend(&data[2..data.len() - 2]);
            before = targets;
        }
        out.extend([0xFF, 0xD9]);
        (out, before)
    }

    fn lines(picture: &Picture, n: usize) -> Vec<Vec<u16>> {
        let plane = &picture.planes[n];
        let line = |y: usize| match plane.bits() {
            0..=8 => plane.row(y).iter().map(|&sample| sample.into()).collect(),
            _ => plane.wide_row(y).to_vec(),
        };
        (0..plane.height()).map(line).collect()
    }

    #[test]
    fn lossless_frames_add_up_to_the_last_one() {
        let mut seed = 0;
        for precision in [2, 3, 8, 12, 16] {
            for sampling in [&[(1, 1)][..], &[(1, 1); 3], &[(2, 2), (1, 1), (1, 2)]] {
                for steps in [
                    &[(true, true)][..],
                    &[(true, false), (false, true)],
                    &[(false, false)],
                    &[(true, true), (false, false), (true, true), (true, true)],
                ] {
                    seed += 1;
                    let size = (40 + seed % 9, 30 + seed % 7);
                    let (data, expected) = pyramid(size, precision, sampling, steps, seed);
                    let picture = decode(&data).unwrap();
                    assert!(picture.hierarchical && picture.arithmetic && picture.process == Process::Lossless);
                    assert_eq!((picture.width, picture.height, picture.precision), (size.0, size.1, precision));
                    for (n, expected) in expected.iter().enumerate() {
                        assert!(lines(&picture, n) == *expected, "{size:?}, {precision} bits, {steps:?}, {n}");
                    }
                    let info = probe(&data).unwrap();
                    assert!(info.hierarchical && (info.width, info.height) == (size.0 as u32, size.1 as u32));
                }
            }
        }
    }

    #[test]
    fn what_does_not_fit_together_is_malformed() {
        let sampling = [(1, 1)];
        let (data, _) = pyramid((40, 30), 8, &sampling, &[(true, true)], 2);
        let at = |marker: u8| data.windows(2).position(|pair| pair == [0xFF, marker]).unwrap();
        let (whole, first, expansion, second) = (at(0xDE), at(0xCB), at(0xDF), at(0xCF));
        let end = data.len() - 2;
        let malformed = |parts: &[&[u8]]| match decode(&parts.concat()) {
            Err(Error::Malformed(why) | Error::Truncated(why)) => why,
            other => panic!("{:?}", other.map(|picture| picture.planes.len())),
        };
        let (start, frame, factors, rest) =
            (&data[..first], &data[first..expansion], &data[expansion..second], &data[second..]);
        assert_eq!(malformed(&[start, factors, rest]), "hierarchical differences without a reference");
        assert_eq!(malformed(&[start, frame, rest]), "hierarchical frame and its reference differ in size");
        assert_eq!(malformed(&[start, frame, factors, factors, rest]), "hierarchical expansion twice or by other than two");
        assert_eq!(malformed(&[start, frame, frame, rest]), "hierarchical component begins twice");
        assert_eq!(
            malformed(&[start, factors, frame, rest]),
            "hierarchical expansion before a frame that is none of differences"
        );
        assert_eq!(malformed(&[start, frame, &data[end..]]), "hierarchical frames before the image is whole");
        assert_eq!(malformed(&[start, &data[end..]]), "hierarchical frames before the image is whole");
        assert_eq!(
            malformed(&[&data[..whole], rest]),
            "frame of differences outside of the hierarchical mode"
        );
        assert_eq!(
            malformed(&[&data[..whole], factors, frame]),
            "hierarchical expansion outside of the hierarchical mode"
        );
        // Another precision, another component, and a frame larger than all.
        for (offset, value) in [(4, 9), (11, 7), (8, 90)] {
            let mut changed = data.clone();
            changed[second + offset] = value;
            assert!(matches!(decode(&changed), Err(Error::Malformed(_))), "{offset}");
        }
        // Without its last frame, a damaged image is there if it is large enough.
        let (data, _) = pyramid((40, 30), 8, &sampling, &[(false, false)], 2);
        let second = data.windows(2).position(|pair| pair == [0xFF, 0xCF]).unwrap();
        let mut decoder = Decoder::new();
        decoder.tolerate_damage(true);
        let picture = decoder.decode(&data[..second + 6]).unwrap();
        assert!(picture.damage.is_some() && decode(&data[..second + 6]).is_err());
        assert_eq!(picture.planes[0].height(), 30);
    }

    #[test]
    fn small_files_have_limits() {
        let sampling = [(1, 1); 3];
        let (data, _) = pyramid((32, 32), 8, &sampling, &[(false, false)], 4);
        let at = |marker: u8| data.windows(2).position(|pair| pair == [0xFF, marker]).unwrap();
        let (whole, first, second) = (at(0xDE), at(0xCB), at(0xCF));
        let mut large = data[..first].to_vec();
        for _ in 0..40 {
            large.extend(&data[second..data.len() - 2]);
        }
        let frames = (first..large.len()).filter(|&at| large[at..].starts_with(&[0xFF, 0xCF]));
        let starts: Vec<usize> = [whole].into_iter().chain(frames).collect();
        for start in starts {
            large[start + 5..start + 9].copy_from_slice(&[0x10, 0, 0x10, 0]);
        }
        // None of them has a reference, which is only known after the first.
        assert_eq!(decode(&large), Err(Error::Malformed("hierarchical differences without a reference")));
        assert_eq!(
            probe(&large),
            Err(Error::Unsupported("hierarchical frames with over four times the samples of the image"))
        );
    }

    /// What is charged for a frame is what is decoded.
    #[test]
    fn a_number_of_lines_after_a_scan_is_not_free() {
        // 10 frames of 8192 by 1, each with a DNL segment for 8192 lines.
        let lines = |out: &mut Vec<u8>, height: u16| {
            segment(out, 0xDE, &header(8, (8192, 8192), &[(1, 1)]));
            for marker in std::iter::once(0xCB).chain([0xCF; 9]) {
                let mut frame = header(8, (8192, 1), &[(1, 1)]);
                frame[1..3].copy_from_slice(&height.to_be_bytes());
                segment(out, marker, &frame);
                segment(out, 0xDA, &[1, 1, 0, u8::from(marker == 0xCB), 0, 0]);
                segment(out, 0xDC, &8192u16.to_be_bytes());
            }
            out.extend([0xFF, 0xD9]);
        };
        let image = |height: u16| {
            let mut out = vec![0xFF, 0xD8];
            lines(&mut out, height);
            out
        };
        // The number in the header counts, and the image never gets whole.
        let error = Error::Truncated("hierarchical frames before the image is whole");
        assert_eq!(decode(&image(1)), Err(error));
        // Without one, every frame is charged for what the segment says.
        let error = Error::Unsupported("hierarchical frames with over four times the samples of the image");
        assert_eq!(probe(&image(0)), Err(error));
    }

    #[test]
    fn no_mutation_does_harm() {
        let steps = [(true, true), (false, false)];
        let seeds = [1, 2].map(|seed| pyramid((21, 18), 8, &[(2, 1), (1, 1)], &steps, seed).0);
        let mut random = 1u64;
        let mut below = |limit: usize| {
            random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (random >> 33) as usize % limit
        };
        for round in 0..3000 {
            let mut data = seeds[round % 2].clone();
            for _ in 0..=below(3) {
                let at = below(data.len());
                match below(8) {
                    0 => data.truncate(at.max(1)),
                    1 => data[at] = 0xFF,
                    _ => data[at] = below(256) as u8,
                }
            }
            // Large sizes take long and are no other matter.
            if probe(&data).map_or(0, |info| info.width * info.height) > 1 << 16 {
                continue;
            }
            let mut decoder = Decoder::new();
            decoder.tolerate_damage(true);
            match (decode(&data), decoder.decode(&data)) {
                (Ok(strict), tolerant) => assert_eq!(Ok(strict), tolerant),
                (Err(strict), Ok(tolerant)) => assert_eq!(Some(strict), tolerant.damage),
                (Err(_), Err(_)) => {}
            }
        }
    }

    /// The sum of A.3.3 as it is written, rounded to nearest.
    fn transformed(coef: &[i32; 64]) -> [i32; 64] {
        let c = |frequency: usize| if frequency == 0 { 0.5f64.sqrt() } else { 1.0 };
        let cosine = |u: usize, x: usize| ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos();
        std::array::from_fn(|at| {
            let sum: f64 = (0..64)
                .map(|n| c(n % 8) * c(n / 8) * f64::from(coef[n]) * cosine(n % 8, at % 8) * cosine(n / 8, at / 8))
                .sum();
            // Half an eighth of a step is far more than what this is off.
            (sum / 4.0 + 0.5 + 1e-9).floor() as i32
        })
    }

    /// A frame of one component with arithmetic coding, all quantization steps
    /// being 1. `blocks` are in zig-zag order, `marker` is SOF9, SOF13 or the
    /// progressive SOF14, which then has two scans.
    fn dct_frame(marker: u8, precision: u8, size: (usize, usize), blocks: &[[i32; 64]]) -> Vec<u8> {
        let mut out = Vec::new();
        segment(&mut out, 0xDB, &[&[0][..], &[1; 64]].concat());
        segment(&mut out, marker, &header(precision, size, &[(1, 1)]));
        let bands = if marker == 0xCE { vec![(0, 0), (1, 63)] } else { vec![(0, 63)] };
        for (first, last) in bands {
            segment(&mut out, 0xDA, &[1, 1, 0, first, last, 0]);
            let mut encoder = Encoder::new();
            let (mut dc, mut ac) = ([(0, false); 49], [(0, false); 245]);
            let (mut predictor, mut before) = (0, 0);
            for block in blocks {
                if first == 0 {
                    let difference = block[0] - predictor;
                    let context = 4 * crate::arithmetic::tests::classify(before, (0, 1));
                    encode_difference(&mut encoder, &mut dc, context, 20, difference);
                    before = difference;
                    // J.1.3.1: differences are coded as they are.
                    predictor = if marker == 0xC9 { block[0] } else { 0 };
                }
                if last == 63 {
                    encode_coefficients(&mut encoder, &mut ac, 5, block);
                }
            }
            out.extend(encoder.finish());
        }
        out
    }

    #[test]
    fn dct_frames_add_the_transform_without_a_level_shift() {
        let mut seed = 5u32;
        let mut random = |range: i32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 12) as i32 % (2 * range + 1) - range
        };
        for (precision, marker) in [(8, 0xCD), (8, 0xCE), (12, 0xCD), (12, 0xCE)] {
            let scale = 1 << (precision - 8);
            let (small, size) = ((20, 13), (39, 26));
            let mut blocks = |size: (usize, usize), range: i32| -> Vec<[i32; 64]> {
                let count = size.0.div_ceil(8) * size.1.div_ceil(8);
                let mut block = |n: usize| {
                    std::array::from_fn(|k| match k {
                        0 => random(range * 9 * scale),
                        _ if k < 1 + n % 9 || k == 63 && n % 4 == 0 => random(range * scale),
                        _ => 0,
                    })
                };
                (0..count).map(&mut block).collect()
            };
            let (first, second) = (blocks(small, 120), blocks(size, 200));
            let at_start = dct_frame(0xC9, precision, small, &first);
            let alone = decode(&[&[0xFF, 0xD8][..], &at_start, &[0xFF, 0xD9]].concat()).unwrap();
            let mut data = vec![0xFF, 0xD8];
            segment(&mut data, 0xDE, &header(precision, size, &[(1, 1)]));
            data.extend(&at_start);
            expansion(&mut data, (true, true));
            data.extend(dct_frame(marker, precision, size, &second));
            data.extend([0xFF, 0xD9]);
            let picture = decode(&data).unwrap();
            assert_eq!((picture.process, picture.hierarchical), (Process::ExtendedSequential, true));
            let reference = expanded(&lines(&alone, 0), (true, true), size.0, size.1);
            let natural = |block: &[i32; 64]| {
                let mut natural = [0; 64];
                for (&value, &index) in block.iter().zip(&crate::zigzag::ZIGZAG) {
                    natural[usize::from(index)] = value;
                }
                transformed(&natural)
            };
            let differences: Vec<[i32; 64]> = second.iter().map(natural).collect();
            let (mut low, mut high) = (0, 0);
            for (y, line) in lines(&picture, 0).iter().enumerate() {
                for (x, &sample) in line.iter().enumerate() {
                    let difference = differences[y / 8 * size.0.div_ceil(8) + x / 8][y % 8 * 8 + x % 8];
                    let sum = i32::from(reference[y][x]) + difference;
                    let expected = sum.clamp(0, (1 << precision) - 1);
                    (low, high) = (low + i32::from(sum < 0), high + i32::from(sum > expected));
                    assert_eq!(i32::from(sample), expected, "{x}, {y}: {} and {difference}", reference[y][x]);
                }
            }
            assert!(low > 0 && high > 0, "no sample was out of range");
        }
    }
}
