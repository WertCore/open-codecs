//! What an HDR video says about its light: the display that it was made on (SMPTE
//! ST 2086) and its brightest pixel and picture (CTA-861.3).

use oc_mp4::Movie;

/// In the form of HEVC and MP4, which is the same (H.265 D.2.28 and D.2.35, and
/// the `mdcv` and `clli` boxes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Light {
    /// x and y of green, blue, red and white in steps of 0.00002, and the highest
    /// and lowest light in steps of 0.0001 cd/m2.
    pub mastering: Option<[u8; 24]>,
    pub content: Option<[u8; 4]>,
}

const MASTERING_SEI: u32 = 137;
const CONTENT_SEI: u32 = 144;

impl Light {
    /// Values as numbers: x and y of red, green, blue and white, and light.
    fn from_numbers(numbers: [f64; 10]) -> Option<[u8; 24]> {
        let [rx, ry, gx, gy, bx, by, wx, wy, max, min] = numbers;
        if !(max > min && max <= 10_000.0 && min >= 0.0) || numbers[..8].iter().any(|v| !(0.0..=1.0).contains(v)) {
            return None;
        }
        let mut out = Vec::with_capacity(24);
        for v in [gx, gy, bx, by, rx, ry, wx, wy] {
            out.extend(((v * 50_000.0).round() as u16).to_be_bytes());
        }
        for v in [max, min] {
            out.extend(((v * 10_000.0).round() as u32).to_be_bytes());
        }
        out.try_into().ok()
    }

    /// Fills in what is missing.
    fn or(self, other: Light) -> Light {
        Light { mastering: self.mastering.or(other.mastering), content: self.content.or(other.content) }
    }

    /// Of an MP4 file. `first` is the first sample of the video.
    pub fn of_mp4(movie: &Movie, first: &[u8]) -> Light {
        let Some(entry) = movie.video_track().and_then(|track| track.sample_entry.as_ref()) else {
            return Light::default();
        };
        let mut light = Light::default();
        // The fields of a video entry before its boxes.
        let mut rest = entry.raw.get(86..).unwrap_or(&[]);
        while let Some((size, kind)) = rest.get(..8).map(|b| (u32::from_be_bytes([b[0], b[1], b[2], b[3]]), &b[4..])) {
            let Some(payload) = rest.get(8..size as usize) else { break };
            match kind {
                b"mdcv" => light.mastering = payload.get(..24).and_then(|v| v.try_into().ok()),
                b"clli" => light.content = payload.get(..4).and_then(|v| v.try_into().ok()),
                // The older boxes for VP9, with a version before the fields.
                b"SmDm" => light.mastering = payload.get(4..28).and_then(fixed_point),
                b"CoLL" => light.content = payload.get(4..8).and_then(|v| v.try_into().ok()),
                _ => {}
            }
            rest = &rest[size as usize..];
        }
        light.or(match &entry.fourcc {
            b"hvc1" | b"hev1" => {
                let record = entry.hvc_c.as_ref();
                let sets = record.iter().flat_map(|record| &record.arrays).flat_map(|array| &array.2);
                let of_sets = sets.fold(Light::default(), |light, nal| light.or(Light::of_nal(nal)));
                let size = record.map_or(4, |record| record.length_size_minus_one as usize + 1);
                of_sets.or(Light::of_hevc(first, size))
            }
            b"av01" => {
                let head = entry.av1_c.as_ref().and_then(|config| config.get(4..)).unwrap_or(&[]);
                Light::of_av1(head).or(Light::of_av1(first))
            }
            _ => Light::default(),
        })
    }

    /// Of a Matroska track.
    pub fn of_matroska(track: &oc_mkv::Track, first: &[u8]) -> Light {
        let said = Light {
            mastering: track.mastering.and_then(Light::from_numbers),
            content: track.content_light.map(|[pixel, picture]| {
                let ([a, b], [c, d]) = (pixel.to_be_bytes(), picture.to_be_bytes());
                [a, b, c, d]
            }),
        };
        said.or(match track.codec_id.as_str() {
            "V_MPEGH/ISO/HEVC" => {
                let size = track.codec_private.get(21).map_or(4, |v| (v & 3) as usize + 1);
                Light::of_hevc(first, size)
            }
            "V_AV1" => Light::of_av1(track.codec_private.get(4..).unwrap_or(&[])).or(Light::of_av1(first)),
            _ => Light::default(),
        })
    }

    /// Of the SEI messages before the first slice of a sample whose units have
    /// lengths of `size` bytes.
    fn of_hevc(sample: &[u8], size: usize) -> Light {
        let mut light = Light::default();
        for nal in oc_bitstream::nal::split_length_prefixed(sample, size) {
            if nal[0] >> 1 & 63 < 32 {
                break;
            }
            light = light.or(Light::of_nal(nal));
        }
        light
    }

    fn of_nal(nal: &[u8]) -> Light {
        let mut light = Light::default();
        // A prefix SEI.
        if nal.len() < 3 || nal[0] >> 1 & 63 != 39 {
            return light;
        }
        let data = oc_hevc::bitreader::ebsp_to_rbsp(&nal[2..]);
        let mut rest = &data[..];
        let number = |rest: &mut &[u8]| {
            let mut sum = 0u32;
            loop {
                let (&byte, more) = rest.split_first()?;
                *rest = more;
                sum = sum.checked_add(byte as u32)?;
                if byte != 255 {
                    return Some(sum);
                }
            }
        };
        // What ends the unit is one byte.
        while rest.len() > 2 {
            let (Some(kind), Some(size)) = (number(&mut rest), number(&mut rest)) else { break };
            let Some(payload) = rest.get(..size as usize) else { break };
            match kind {
                MASTERING_SEI => light.mastering = payload.get(..24).and_then(|v| v.try_into().ok()),
                CONTENT_SEI => light.content = payload.get(..4).and_then(|v| v.try_into().ok()),
                _ => {}
            }
            rest = &rest[size as usize..];
        }
        light
    }

    /// Of the metadata units in an AV1 sample (AV1 5.8).
    fn of_av1(mut data: &[u8]) -> Light {
        let leb = |data: &mut &[u8]| {
            let mut value = 0u64;
            for i in 0..8 {
                let (&byte, rest) = data.split_first()?;
                *data = rest;
                value |= ((byte & 0x7F) as u64) << (7 * i);
                if byte & 0x80 == 0 {
                    return Some(value);
                }
            }
            None
        };
        let mut light = Light::default();
        while let Some((&header, rest)) = data.split_first() {
            data = rest;
            if header & 4 != 0 {
                data = data.get(1..).unwrap_or(&[]);
            }
            if header & 2 == 0 {
                break;
            }
            let Some(size) = leb(&mut data).and_then(|size| usize::try_from(size).ok()) else { break };
            let Some(mut unit) = data.get(..size) else { break };
            data = &data[size..];
            if header >> 3 & 15 == 5 {
                match leb(&mut unit) {
                    Some(1) => light.content = unit.get(..4).and_then(|v| v.try_into().ok()),
                    Some(2) => light.mastering = unit.get(..24).and_then(fixed_point),
                    _ => {}
                }
            }
        }
        light
    }

    /// The highest light in cd/m2.
    pub fn peak(&self) -> Option<f64> {
        let v = self.mastering?;
        Some(u32::from_be_bytes([v[16], v[17], v[18], v[19]]) as f64 / 10_000.0)
    }

    /// Whether there is something to say, and nothing in it is impossible.
    pub fn sensible(self) -> Light {
        Light {
            mastering: self.mastering.filter(|_| self.peak().is_some_and(|peak| (1.0..=10_000.0).contains(&peak))),
            // Zero stands for unknown.
            content: self.content.filter(|v| *v != [0; 4]),
        }
    }

    /// The boxes for the entry of an MP4 track.
    pub fn boxes(&self) -> Vec<Vec<u8>> {
        let mastering = self.mastering.map(|v| crate::video_edit::bx(b"mdcv", &v));
        let content = self.content.map(|v| crate::video_edit::bx(b"clli", &v));
        mastering.into_iter().chain(content).collect()
    }

    /// The same as an SEI unit, for decoders that only see the video.
    pub fn sei(&self) -> Option<Vec<u8>> {
        let mut data = Vec::new();
        if let Some(v) = self.mastering {
            data.extend([MASTERING_SEI as u8, 24]);
            data.extend(v);
        }
        if let Some(v) = self.content {
            data.extend([CONTENT_SEI as u8, 4]);
            data.extend(v);
        }
        if data.is_empty() {
            return None;
        }
        data.push(0x80);
        Some([vec![39 << 1, 1], oc_bitstream::rbsp::rbsp_to_ebsp(&data)].concat())
    }
}

/// The numbers of AV1 and of the older boxes: x and y of red, green, blue and
/// white in 0.16 bits, light in 24.8 and 18.14 bits.
fn fixed_point(v: &[u8]) -> Option<[u8; 24]> {
    let mut numbers = [0.0; 10];
    for (to, v) in numbers.iter_mut().zip(v[..16].chunks_exact(2)) {
        *to = u16::from_be_bytes([v[0], v[1]]) as f64 / 65536.0;
    }
    let word = |at: usize| u32::from_be_bytes([v[at], v[at + 1], v[at + 2], v[at + 3]]) as f64;
    numbers[8] = word(16) / 256.0;
    numbers[9] = word(20) / 16384.0;
    Light::from_numbers(numbers)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BT2020: [f64; 10] = [0.708, 0.292, 0.17, 0.797, 0.131, 0.046, 0.3127, 0.329, 1000.0, 0.005];

    fn light() -> Light {
        Light { mastering: Light::from_numbers(BT2020), content: Some([3, 232, 1, 144]) }
    }

    #[test]
    fn sei_units_come_back() {
        let nal = light().sei().unwrap();
        assert_eq!(Light::of_nal(&nal), light());
        assert_eq!(light().peak(), Some(1000.0));
        let sample = [&(nal.len() as u32).to_be_bytes()[..], &nal, &[0, 0, 0, 3, 0x26, 1, 2]].concat();
        assert_eq!(Light::of_hevc(&sample, 4), light());
        for len in 0..sample.len() {
            Light::of_hevc(&sample[..len], 4);
        }
        assert_eq!(Light::default().sei(), None);
    }

    #[test]
    fn metadata_of_av1() {
        let mut unit = vec![2];
        for v in &BT2020[..8] {
            unit.extend(((v * 65536.0) as u16).to_be_bytes());
        }
        unit.extend((1000u32 << 8).to_be_bytes());
        unit.extend(((0.005 * 16384.0) as u32).to_be_bytes());
        unit.push(0x80);
        let mut data = vec![0x12, 0, 0x2A, unit.len() as u8];
        data.extend(&unit);
        data.extend([0x2A, 6, 1, 3, 232, 1, 144, 0x80]);
        let found = Light::of_av1(&data);
        assert_eq!(found.content, light().content);
        assert_eq!(found.peak(), Some(1000.0));
        for (a, b) in found.mastering.unwrap().chunks(2).zip(light().mastering.unwrap().chunks(2)).take(8) {
            assert!(u16::from_be_bytes([a[0], a[1]]).abs_diff(u16::from_be_bytes([b[0], b[1]])) <= 1);
        }
        for len in 0..data.len() {
            Light::of_av1(&data[..len]);
        }
    }

    #[test]
    fn nonsense_is_left_out() {
        let dark = Light { mastering: Some([0; 24]), content: Some([0; 4]) };
        assert_eq!(dark.sensible(), Light::default());
        assert_eq!(light().sensible(), light());
    }
}
