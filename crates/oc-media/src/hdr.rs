//! High dynamic range: what an SDR screen shows of it, and gain maps, which turn
//! an SDR picture into an HDR one.

use std::sync::OnceLock;

use crate::Color;

/// How to apply a gain map (ISO 21496-1, and the Ultra HDR image format 1.1).
///
/// With `g` from 0 to 1 in the map, linear light of the picture changes to
/// `(sdr + offset_sdr) * 2^(min + (max - min) * g^(1 / gamma)) - offset_hdr`.
/// Values are for red, green and blue; `min`, `max` and the capacities are
/// logarithms to the base of 2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainInfo {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub gamma: [f32; 3],
    pub offset_sdr: [f32; 3],
    pub offset_hdr: [f32; 3],
    /// How much brighter than its white a screen must be able to get for any
    /// effect, and for all of it.
    pub capacity_min: f32,
    pub capacity_max: f32,
}

/// A picture of the gains, mostly smaller than the picture it belongs to.
#[derive(Clone, Debug, PartialEq)]
pub struct GainMap {
    pub width: usize,
    pub height: usize,
    /// Three bytes for each pixel.
    pub rgb: Vec<u8>,
    pub info: GainInfo,
}

impl GainInfo {
    /// The map that [`Hdr::gain`] makes.
    pub fn of_hdr() -> GainInfo {
        GainInfo::uniform((PEAK / SDR_WHITE).log2() as f32)
    }

    /// Gains from 1 to `2^max`, without anything special.
    pub fn uniform(max: f32) -> GainInfo {
        GainInfo {
            min: [0.0; 3],
            max: [max; 3],
            gamma: [1.0; 3],
            offset_sdr: [0.0; 3],
            offset_hdr: [0.0; 3],
            capacity_min: 0.0,
            capacity_max: max,
        }
    }

    /// Reads the metadata of ISO 21496-1 from its version number on. `None` for
    /// damaged data, and for a picture that is HDR and has a map to SDR.
    pub fn parse_iso(data: &[u8]) -> Option<GainInfo> {
        let mut words = data.get(5..)?.chunks_exact(4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        // Files that need a newer version cannot be read.
        if data[..2] != [0, 0] {
            return None;
        }
        let channels = if data[4] & 0x80 != 0 { 3 } else { 1 };
        let mut number = |signed: bool| {
            let (n, d) = (words.next()?, words.next()?);
            let n = if signed { n as i32 as f64 } else { n as f64 };
            Some((n / d as f64) as f32)
        };
        let mut info = GainInfo::uniform(0.0);
        info.capacity_min = number(false)?;
        info.capacity_max = number(false)?;
        for channel in 0..channels {
            info.min[channel] = number(true)?;
            info.max[channel] = number(true)?;
            info.gamma[channel] = number(false)?;
            info.offset_sdr[channel] = number(true)?;
            info.offset_hdr[channel] = number(true)?;
        }
        if channels == 1 {
            for values in [&mut info.min, &mut info.max, &mut info.gamma, &mut info.offset_sdr, &mut info.offset_hdr] {
                *values = [values[0]; 3];
            }
        }
        info.checked()
    }

    /// `None` when the values make no sense.
    pub fn checked(self) -> Option<GainInfo> {
        let finite = [self.min, self.max, self.gamma, self.offset_sdr, self.offset_hdr];
        let good = finite.iter().flatten().all(|v| v.is_finite() && v.abs() <= 64.0)
            && (0..3).all(|c| self.min[c] <= self.max[c] && self.gamma[c] > 0.0)
            && (0.0..64.0).contains(&self.capacity_min)
            && self.capacity_max > self.capacity_min
            && self.capacity_max <= 64.0;
        good.then_some(self)
    }

    /// The gain of `value` in the map for a colour channel, on a screen that can
    /// show all of it.
    pub fn gain(&self, channel: usize, value: u8) -> f32 {
        let g = (value as f32 / 255.0).powf(1.0 / self.gamma[channel]);
        (self.min[channel] + (self.max[channel] - self.min[channel]) * g).exp2()
    }
}

/// The gain map of an iPhone photo, which has the type
/// `urn:com:apple:photo:2020:aux:hdrgainmap`, as one with a [`GainInfo`]. Light
/// is multiplied by `1 + (headroom - 1) * v` there, `v` being the value in the
/// map without the curve of BT.709 ("Applying Apple HDR effect to your photos").
pub fn from_apple(width: usize, height: usize, map: &[u8], headroom: f32) -> Option<GainMap> {
    let max = headroom.log2();
    if !(0.01..=8.0).contains(&max) || map.len() != width * height {
        return None;
    }
    let table: Vec<u8> = (0..256)
        .map(|v| {
            let v = v as f32 / 255.0;
            let v = if v < 0.081 { v / 4.5 } else { ((v + 0.099) / 1.099).powf(1.0 / 0.45) };
            ((1.0 + (headroom - 1.0) * v).log2() / max * 255.0).round() as u8
        })
        .collect();
    let rgb = map.iter().flat_map(|&v| [table[v as usize]; 3]).collect();
    Some(GainMap { width, height, rgb, info: GainInfo::uniform(max) })
}

/// How much brighter than white the brightest light of an iPhone photo is, from
/// its EXIF data: entries 33 and 48 of the maker note, by the same document.
pub fn apple_headroom(exif: &[u8]) -> Option<f32> {
    const SIGNATURE: &[u8] = b"Apple iOS\0\0\x01MM";
    let at = exif.windows(SIGNATURE.len()).position(|w| w == SIGNATURE)?;
    let note = &exif[at..];
    let word = |at: usize| Some(i32::from_be_bytes(note.get(at..at.checked_add(4)?)?.try_into().ok()?));
    let count = u16::from_be_bytes(note.get(14..16)?.try_into().ok()?) as usize;
    // Signed fractions, somewhere in the note.
    let number = |tag: u8| {
        let entry = note.get(16..)?.chunks_exact(12).take(count).position(|e| e[..4] == [0, tag, 0, 10])?;
        let at = usize::try_from(word(16 + entry * 12 + 8)?).ok()?;
        let value = word(at)? as f32 / word(at.checked_add(4)?)? as f32;
        value.is_finite().then_some(value)
    };
    let (a, b) = (number(33)?, number(48)?);
    let stops = match (a < 1.0, b <= 0.01) {
        (true, true) => -20.0 * b + 1.8,
        (true, false) => -0.101 * b + 1.601,
        (false, true) => -70.0 * b + 3.0,
        (false, false) => -0.303 * b + 2.303,
    };
    Some(stops.clamp(0.0, 8.0).exp2())
}

/// The largest value that [`Hdr`] takes.
pub const HDR_MAX: i32 = 1023;
/// Steps of linear light in the table for sRGB, enough for the darkest ones.
const LINEAR_MAX: f32 = 16383.0;

/// The way from HDR to sRGB. A pixel is dimmed as a whole, so that its hue
/// stays, by a factor that its brightest colour decides.
pub struct Hdr {
    /// Linear light by sample.
    linear: Vec<f32>,
    /// The factor, by the largest of the three samples.
    factor: Vec<f32>,
    /// How much brighter than its place in SDR a pixel is, by the largest of the
    /// three samples: from 0 for the same to 255 for [`PEAK`], logarithmic.
    gain: Vec<u8>,
    /// sRGB by linear light, from 0 to [`LINEAR_MAX`].
    srgb: Vec<u8>,
    /// To the primaries of BT.709.
    primaries: [[f32; 3]; 3],
}

/// Light of the white of SDR in HDR video, in cd/mÃ‚Â² (BT.2408).
pub const SDR_WHITE: f64 = 203.0;
/// The brightest light that HDR video is expected to have. That above is cut.
pub const PEAK: f64 = 1000.0;

impl Hdr {
    /// `None` for SDR.
    pub fn of(color: Color) -> Option<&'static Hdr> {
        // By curve, and by whether primaries are those of BT.2020 or P3.
        static TABLES: [[OnceLock<Hdr>; 2]; 2] = [
            [OnceLock::new(), OnceLock::new()],
            [OnceLock::new(), OnceLock::new()],
        ];
        let hlg = match color.transfer {
            16 => false,
            18 => true,
            _ => return None,
        };
        let p3 = matches!(color.primaries, 11 | 12);
        Some(TABLES[hlg as usize][p3 as usize].get_or_init(|| Hdr::new(hlg, p3)))
    }

    fn new(hlg: bool, p3: bool) -> Hdr {
        // Linear light, 1 being the white of SDR for PQ, and the peak for HLG
        // before the gamma of the screen; and light in cd/mÃ‚Â².
        let light = |sample: usize| {
            let v = sample as f64 / HDR_MAX as f64;
            if hlg {
                let scene = hlg_to_linear(v);
                (scene, PEAK * scene.powf(1.2))
            } else {
                let light = pq_to_light(v);
                (light / SDR_WHITE, light)
            }
        };
        let samples = 0..=HDR_MAX as usize;
        Hdr {
            linear: samples.clone().map(|v| light(v).0 as f32).collect(),
            factor: samples
                .clone()
                .map(|v| match light(v) {
                    (0.0, _) => 0.0,
                    (linear, light) => (dimmed(light) / SDR_WHITE / linear) as f32,
                })
                .collect(),
            gain: samples
                .map(|v| match light(v).1 {
                    0.0 => 0,
                    light => {
                        let ratio = light.min(PEAK) / dimmed(light);
                        (ratio.log2() / (PEAK / SDR_WHITE).log2() * 255.0).round() as u8
                    }
                })
                .collect(),
            srgb: (0..=LINEAR_MAX as usize)
                .map(|v| {
                    let v = v as f64 / LINEAR_MAX as f64;
                    let v = match v <= 0.003_130_8 {
                        true => 12.92 * v,
                        false => 1.055 * v.powf(1.0 / 2.4) - 0.055,
                    };
                    (v * 255.0).round() as u8
                })
                .collect(),
            // From the chromaticities in H.273, all with the white D65.
            primaries: if p3 {
                [
                    [1.224_94, -0.224_94, 0.0],
                    [-0.042_057, 1.042_057, 0.0],
                    [-0.019_638, -0.078_636, 1.098_274],
                ]
            } else {
                [
                    [1.660_491, -0.587_641, -0.072_85],
                    [-0.124_55, 1.132_9, -0.008_349],
                    [-0.018_151, -0.100_579, 1.118_73],
                ]
            },
        }
    }

    #[inline(always)]
    pub fn map(&self, rgb: [i32; 3]) -> [u8; 3] {
        let brightest = rgb[0].max(rgb[1]).max(rgb[2]) as usize;
        let factor = self.factor[brightest] * LINEAR_MAX;
        let [r, g, b] = rgb.map(|v| self.linear[v as usize] * factor);
        self.primaries.map(|[x, y, z]| {
            // The conversion to an integer cuts off what is below zero.
            let v = (x * r + y * g + z * b + 0.5) as usize;
            self.srgb[v.min(LINEAR_MAX as usize)]
        })
    }
}

impl Hdr {
    /// The entry of a gain map that turns the result of [`Hdr::map`] into the
    /// HDR pixel again; see [`GainInfo::of_hdr`].
    #[inline(always)]
    pub fn gain(&self, rgb: [i32; 3]) -> u8 {
        self.gain[rgb[0].max(rgb[1]).max(rgb[2]) as usize]
    }
}

/// The inverse of the HLG curve (BT.2100, table 5), from 0 to 1.
pub fn hlg_to_linear(v: f64) -> f64 {
    const A: f64 = 0.178_832_77;
    let b = 1.0 - 4.0 * A;
    let c = 0.5 - A * (4.0 * A).ln();
    if v <= 0.5 {
        v * v / 3.0
    } else {
        (((v - c) / A).exp() + b) / 12.0
    }
}

/// The HLG curve, from 0 to 1.
pub fn linear_to_hlg(v: f64) -> f64 {
    const A: f64 = 0.178_832_77;
    let b = 1.0 - 4.0 * A;
    let c = 0.5 - A * (4.0 * A).ln();
    if v <= 1.0 / 12.0 {
        (3.0 * v).sqrt()
    } else {
        A * (12.0 * v - b).ln() + c
    }
}

const PQ: [f64; 5] = [
    2610.0 / 16384.0,
    2523.0 / 32.0,
    3424.0 / 4096.0,
    2413.0 / 128.0,
    2392.0 / 128.0,
];

/// The PQ curve (BT.2100, table 4): light in cd/mÃ‚Â² of a value from 0 to 1.
pub fn pq_to_light(v: f64) -> f64 {
    let [m1, m2, c1, c2, c3] = PQ;
    let v = v.powf(1.0 / m2);
    10_000.0 * ((v - c1).max(0.0) / (c2 - c3 * v)).powf(1.0 / m1)
}

/// The inverse of [`pq_to_light`].
pub fn light_to_pq(light: f64) -> f64 {
    let [m1, m2, c1, c2, c3] = PQ;
    let v = (light / 10_000.0).powf(m1);
    ((c1 + c2 * v) / (1.0 + c3 * v)).powf(m2)
}

/// The light on a screen that is only as bright as [`SDR_WHITE`], for light up
/// to [`PEAK`]: the same up to a knee, and less and less above it (BT.2390,
/// section 5.4.1).
fn dimmed(light: f64) -> f64 {
    let peak = light_to_pq(PEAK);
    let max = light_to_pq(SDR_WHITE) / peak;
    let knee = 1.5 * max - 0.5;
    let v = (light_to_pq(light) / peak).min(1.0);
    if v <= knee {
        return light;
    }
    let t = (v - knee) / (1.0 - knee);
    let (t2, t3) = (t * t, t * t * t);
    let v = (2.0 * t3 - 3.0 * t2 + 1.0) * knee
        + (t3 - 2.0 * t2 + t) * (1.0 - knee)
        + (3.0 * t2 - 2.0 * t3) * max;
    pq_to_light(v * peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curves_have_the_values_of_bt2100() {
        assert!((pq_to_light(1.0) - 10_000.0).abs() < 1e-6);
        assert!((light_to_pq(100.0) - 0.508).abs() < 1e-3);
        assert!((light_to_pq(1000.0) - 0.752).abs() < 1e-3);
        assert!((pq_to_light(light_to_pq(203.0)) - 203.0).abs() < 1e-6);
        assert!((hlg_to_linear(0.5) - 1.0 / 12.0).abs() < 1e-9);
        assert!((hlg_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert!((0..=100).all(|v| (linear_to_hlg(hlg_to_linear(v as f64 / 100.0)) - v as f64 / 100.0).abs() < 1e-6));
        // White of SDR is at 75 % of HLG on a screen of 1000 cd/mÃ‚Â² (BT.2408).
        assert!((PEAK * hlg_to_linear(0.75).powf(1.2) - 203.0).abs() < 1.0);
    }

    #[test]
    fn dark_hdr_keeps_its_light() {
        for light in [0.0, 1.0, 20.0, 80.0] {
            assert_eq!(dimmed(light), light);
        }
        assert!((dimmed(PEAK) - SDR_WHITE).abs() < 0.1);
        assert!(dimmed(4000.0) <= SDR_WHITE + 0.1);
    }

    #[test]
    fn the_gain_brings_the_light_back() {
        for (transfer, light) in [
            (16, (|v| pq_to_light(v)) as fn(f64) -> f64),
            (18, |v| PEAK * hlg_to_linear(v).powf(1.2)),
        ] {
            let hdr = Hdr::of(Color { primaries: 9, transfer, matrix: 9, full_range: true }).unwrap();
            for sample in [200, 400, 600, 700, 750, 800, 1000] {
                let light = light(sample as f64 / HDR_MAX as f64).min(PEAK);
                let sdr = hdr.map([sample; 3])[1] as f64 / 255.0;
                let sdr = if sdr <= 0.04045 { sdr / 12.92 } else { ((sdr + 0.055) / 1.055).powf(2.4) };
                let gain = GainInfo::of_hdr().gain(0, hdr.gain([sample; 3])) as f64;
                let back = sdr * gain * SDR_WHITE;
                assert!((back - light).abs() < 0.04 * light + 0.5, "{transfer} {sample}: {back} {light}");
            }
        }
    }

    #[test]
    fn maps_of_iphones() {
        let map = from_apple(2, 1, &[0, 255], 4.0).unwrap();
        assert_eq!(map.rgb, [0, 0, 0, 255, 255, 255]);
        assert_eq!(map.info.max, [2.0; 3]);
        let half = from_apple(1, 1, &[128], 4.0).unwrap();
        // 128 is 0.26 without the curve.
        assert!((half.info.gain(0, half.rgb[0]) - (1.0 + 3.0 * 0.2606)).abs() < 0.02);
        assert_eq!(from_apple(1, 1, &[1], 1.0), None);
        assert_eq!(from_apple(1, 1, &[1], f32::NAN), None);

        let mut exif = b"Exif Apple iOS\0\0\x01MM\0\x02".to_vec();
        exif.extend([0, 33, 0, 10, 0, 0, 0, 1, 0, 0, 0, 40, 0, 48, 0, 10, 0, 0, 0, 1, 0, 0, 0, 48]);
        exif.extend([[0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 5], [0, 0, 4, 0]].concat());
        let headroom = apple_headroom(&exif).unwrap();
        assert!((headroom - (-20.0 * 5.0 / 1024.0 + 1.8f32).exp2()).abs() < 1e-4);
        for len in 0..exif.len() {
            assert_eq!(apple_headroom(&exif[..len]), None);
        }
    }

    #[test]
    fn iso_metadata() {
        let pair = |n: i32, d: u32| [n.to_be_bytes(), d.to_be_bytes()].concat();
        let mut data = vec![0, 0, 0, 0, 0];
        data.extend([pair(0, 1), pair(23, 10)].concat());
        data.extend([pair(-1, 2), pair(23, 10), pair(1, 1), pair(1, 64), pair(1, 32)].concat());
        let info = GainInfo::parse_iso(&data).unwrap();
        assert_eq!((info.min, info.max, info.gamma), ([-0.5; 3], [2.3; 3], [1.0; 3]));
        assert_eq!((info.offset_sdr, info.offset_hdr), ([1.0 / 64.0; 3], [1.0 / 32.0; 3]));
        assert_eq!((info.capacity_min, info.capacity_max), (0.0, 2.3));
        for len in 0..data.len() {
            assert_eq!(GainInfo::parse_iso(&data[..len]), None);
        }
        // Three channels, of which two are missing; and a denominator of zero.
        data[4] = 0x80;
        assert_eq!(GainInfo::parse_iso(&data), None);
        data[4] = 0;
        data[12] = 0;
        assert_eq!(GainInfo::parse_iso(&data), None);
    }
}
