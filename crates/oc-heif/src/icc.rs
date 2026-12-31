//! ICC colour profile support: converts RGB images described by a
//! matrix/TRC display profile to sRGB (IEC 61966-2-1).
//!
//! The parser and transform are implemented from the ICC.1 specification.
//! For 8-bit input/output the matrix-shaper path follows the standard
//! fixed-point layout used by colour management engines: 256-entry input
//! shaper tables in signed 1.14 fixed point, a 3x3 matrix in 1.14, and
//! 16385-entry inverse output shaper tables.  LUT-based profiles (A2B0 /
//! B2A0) are rejected by name rather than decoded incorrectly.

use crate::{Error, Result};

fn ierr<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(format!("ICC profile: {}", message.into())))
}

/// Standard sRGB primaries adapted to the D50 ICC PCS, as stored in the
/// sRGB ICC profile's rXYZ/gXYZ/bXYZ tags (s15Fixed16 values divided by
/// 65536).
const SRGB_D50: [[f64; 3]; 3] = [
    [0.436_035_156_25, 0.385_116_577_148_437_5, 0.143_051_147_460_937_5],
    [0.222_488_403_320_312_5, 0.716_903_686_523_437_5, 0.060_607_910_156_25],
    [0.013_916_015_625, 0.097_061_157_226_562_5, 0.713_912_963_867_187_5],
];

const SRGB_GAMMA: f64 = 2.399_993_896_484_375;
const SRGB_A: f64 = 0.947_860_717_773_437_5;
const SRGB_B: f64 = 0.052_139_282_226_562_5;
const SRGB_C: f64 = 0.077_392_578_125;
const SRGB_D: f64 = 0.040_451_049_804_687_5;

#[derive(Clone, Debug)]
enum Curve {
    /// Parametric curve in the lcms numbering (ICC functionType + 1).
    Parametric { kind: u8, params: Vec<f64> },
    /// Sampled 16-bit curve (curveType with more than one entry).
    Table(Vec<u16>),
    /// Single gamma value (curveType with one entry).
    Gamma(f64),
}

impl Curve {
    fn eval_f32(&self, v: f32) -> f32 {
        match self {
            Curve::Parametric { kind, params } => {
                eval_parametric(*kind, params, v as f64) as f32
            }
            Curve::Gamma(g) => {
                if v < 0.0 {
                    0.0
                } else {
                    (v as f64).powf(*g) as f32
                }
            }
            Curve::Table(table) => {
                // lcms converts the float input to 16 bits and evaluates
                // the tabulated curve with linear interpolation.
                let x = saturate_word(v as f64 * 65535.0) as usize;
                let n = table.len();
                if n == 0 {
                    return 0.0;
                }
                if n == 1 {
                    return table[0] as f32 / 65535.0;
                }
                let domain = (n - 1) as f64;
                let f = x as f64 / 65535.0 * domain;
                let i = f.floor() as usize;
                let frac = f - i as f64;
                let a = table[i.min(n - 1)] as f64;
                let b = table[(i + 1).min(n - 1)] as f64;
                ((a + (b - a) * frac) / 65535.0) as f32
            }
        }
    }
}

/// lcms `DefaultEvalParametricFn` for the forward curve types 1..=5
/// (ICC functionType 0..=4).
fn eval_parametric(kind: u8, p: &[f64], r: f64) -> f64 {
    const TOL: f64 = 0.0001;
    match kind {
        1 => {
            let g = p[0];
            if r < 0.0 {
                if (g - 1.0).abs() < TOL {
                    r
                } else {
                    0.0
                }
            } else {
                r.powf(g)
            }
        }
        2 => {
            let (g, a, b) = (p[0], p[1], p[2]);
            if a.abs() < TOL {
                0.0
            } else {
                let disc = -b / a;
                if r >= disc {
                    let e = a * r + b;
                    if e > 0.0 {
                        e.powf(g)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }
        }
        3 => {
            let (g, a, b, c) = (p[0], p[1], p[2], p[3]);
            if a.abs() < TOL {
                0.0
            } else {
                let disc = (-b / a).max(0.0);
                if r >= disc {
                    let e = a * r + b;
                    if e > 0.0 {
                        e.powf(g) + c
                    } else {
                        0.0
                    }
                } else {
                    c
                }
            }
        }
        4 => {
            let (g, a, b, c, d) = (p[0], p[1], p[2], p[3], p[4]);
            if r >= d {
                let e = a * r + b;
                if e > 0.0 {
                    e.powf(g)
                } else {
                    0.0
                }
            } else {
                r * c
            }
        }
        5 => {
            let (g, a, b, c, d, e0, f) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
            if r >= d {
                let e = a * r + b;
                if e > 0.0 {
                    e.powf(g) + e0
                } else {
                    e0
                }
            } else {
                r * c + f
            }
        }
        _ => 0.0,
    }
}

/// Inverse of the sRGB parametric curve (ICC functionType 3, lcms type -4):
/// linear luminance in, encoded sRGB in.
fn eval_srgb_inverse(linear: f32) -> f32 {
    let r = linear as f64;
    let disc = (SRGB_A * SRGB_D + SRGB_B).powf(SRGB_GAMMA);
    let v = if r >= disc {
        (r.powf(1.0 / SRGB_GAMMA) - SRGB_B) / SRGB_A
    } else {
        r / SRGB_C
    };
    v as f32
}

fn saturate_word(d: f64) -> u16 {
    let d = d + 0.5;
    if d <= 0.0 {
        0
    } else if d >= 65535.0 {
        0xffff
    } else {
        d.floor() as u16
    }
}

fn fixed14(x: f64) -> i32 {
    (x * 16384.0 + 0.5).floor() as i32
}

struct Profile<'a> {
    data: &'a [u8],
    tags: Vec<([u8; 4], usize, usize)>,
}

impl<'a> Profile<'a> {
    fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 132 {
            return ierr("profile is too short");
        }
        let size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
        if size < 132 || size > data.len() {
            return ierr("profile size is invalid");
        }
        if &data[36..40] != b"acsp" {
            return ierr("missing acsp signature");
        }
        let count = u32::from_be_bytes([data[128], data[129], data[130], data[131]]) as usize;
        if 132 + count.saturating_mul(12) > size {
            return ierr("tag table is truncated");
        }
        let mut tags = Vec::with_capacity(count);
        for i in 0..count {
            let at = 132 + i * 12;
            let sig = [data[at], data[at + 1], data[at + 2], data[at + 3]];
            let offset = u32::from_be_bytes([data[at + 4], data[at + 5], data[at + 6], data[at + 7]])
                as usize;
            let len = u32::from_be_bytes([data[at + 8], data[at + 9], data[at + 10], data[at + 11]])
                as usize;
            if offset > size || len > size - offset {
                return ierr("tag extends past the profile");
            }
            tags.push((sig, offset, len));
        }
        Ok(Profile {
            data: &data[..size],
            tags,
        })
    }

    fn tag(&self, sig: &[u8; 4]) -> Option<&'a [u8]> {
        self.tags
            .iter()
            .find(|(s, _, _)| s == sig)
            .map(|&(_, off, len)| &self.data[off..off + len])
    }

    fn color_space(&self) -> [u8; 4] {
        [self.data[16], self.data[17], self.data[18], self.data[19]]
    }

    fn pcs(&self) -> [u8; 4] {
        [self.data[20], self.data[21], self.data[22], self.data[23]]
    }
}

fn s15_fixed(data: &[u8], at: usize) -> Result<f64> {
    if at + 4 > data.len() {
        return ierr("truncated s15Fixed16 value");
    }
    let v = i32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    Ok(v as f64 / 65536.0)
}

fn read_xyz(data: &[u8]) -> Result<[f64; 3]> {
    if data.len() < 20 || &data[..4] != b"XYZ " {
        return ierr("invalid XYZ tag");
    }
    Ok([
        s15_fixed(data, 8)?,
        s15_fixed(data, 12)?,
        s15_fixed(data, 16)?,
    ])
}

fn read_curve(data: &[u8]) -> Result<Curve> {
    if data.len() < 12 {
        return ierr("truncated curve tag");
    }
    match &data[..4] {
        b"para" => {
            let kind = u16::from_be_bytes([data[8], data[9]]);
            if kind > 4 {
                return ierr(format!("unsupported parametric curve type {kind}"));
            }
            let n = [1usize, 3, 4, 5, 7][kind as usize];
            if data.len() < 12 + 4 * n {
                return ierr("truncated parametric curve");
            }
            let mut params = Vec::with_capacity(n);
            for i in 0..n {
                params.push(s15_fixed(data, 12 + 4 * i)?);
            }
            Ok(Curve::Parametric {
                kind: kind as u8 + 1,
                params,
            })
        }
        b"curv" => {
            let count = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
            if count == 0 {
                Ok(Curve::Gamma(1.0))
            } else if count == 1 {
                if data.len() < 14 {
                    return ierr("truncated gamma curve");
                }
                let raw = u16::from_be_bytes([data[12], data[13]]);
                Ok(Curve::Gamma(raw as f64 / 256.0))
            } else {
                if data.len() < 12 + count * 2 {
                    return ierr("truncated sampled curve");
                }
                let mut table = Vec::with_capacity(count);
                for i in 0..count {
                    let at = 12 + i * 2;
                    table.push(u16::from_be_bytes([data[at], data[at + 1]]));
                }
                Ok(Curve::Table(table))
            }
        }
        other => ierr(format!(
            "unsupported curve type '{}'",
            String::from_utf8_lossy(other)
        )),
    }
}

fn invert3(m: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-12 {
        return ierr("singular matrix");
    }
    Ok([
        [
            (e * i - f * h) / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
        ],
        [
            (f * g - d * i) / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
        ],
        [
            (d * h - e * g) / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ],
    ])
}

fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

/// Rejects any profile carrying a device-to-PCS LUT tag. Colour management
/// engines such as lcms2 prefer `A2B0` over the colorant/TRC tags, so a
/// profile with both must be rejected by name rather than decoded through
/// the matrix-shaper path.
fn reject_lut(profile: &Profile<'_>) -> Result<()> {
    for tag in [b"A2B0", b"A2B1", b"A2B2"] {
        if profile.tag(tag).is_some() {
            return ierr(format!(
                "LUT-based profiles (A2B0/A2B1/A2B2) are not supported: found {}",
                String::from_utf8_lossy(tag)
            ));
        }
    }
    Ok(())
}

struct RgbTransform {
    shaper_in: [[i32; 256]; 3],
    matrix: [[i32; 3]; 3],
    shaper_out: [Vec<u8>; 3],
}

impl RgbTransform {
    fn build(profile: &Profile<'_>) -> Result<Self> {
        if profile.pcs() != *b"XYZ " {
            return ierr("RGB profile PCS is not XYZ");
        }
        reject_lut(profile)?;
        let (r_xyz, g_xyz, b_xyz) = match (
            profile.tag(b"rXYZ"),
            profile.tag(b"gXYZ"),
            profile.tag(b"bXYZ"),
        ) {
            (Some(r), Some(g), Some(b)) => (r, g, b),
            _ => return ierr("RGB profile is missing colorant tags"),
        };
        let rx = read_xyz(r_xyz)?;
        let gx = read_xyz(g_xyz)?;
        let bx = read_xyz(b_xyz)?;
        let m_in = [
            [rx[0], gx[0], bx[0]],
            [rx[1], gx[1], bx[1]],
            [rx[2], gx[2], bx[2]],
        ];
        let curves = [
            read_curve(profile.tag(b"rTRC").ok_or_else(|| {
                Error("ICC profile: missing rTRC tag".into())
            })?)?,
            read_curve(profile.tag(b"gTRC").ok_or_else(|| {
                Error("ICC profile: missing gTRC tag".into())
            })?)?,
            read_curve(profile.tag(b"bTRC").ok_or_else(|| {
                Error("ICC profile: missing bTRC tag".into())
            })?)?,
        ];
        // lcms scales the input matrix by 1/MAX_ENCODEABLE_XYZ and the
        // output inverse by MAX_ENCODEABLE_XYZ before multiplying; the
        // scaling cancels except for floating-point rounding.
        const MAX_ENCODEABLE_XYZ: f64 = 1.0 + 32767.0 / 32768.0;
        let mut m_in_scaled = m_in;
        for row in &mut m_in_scaled {
            for v in row {
                *v /= MAX_ENCODEABLE_XYZ;
            }
        }
        let mut inv_out = invert3(&SRGB_D50)?;
        for row in &mut inv_out {
            for v in row {
                *v *= MAX_ENCODEABLE_XYZ;
            }
        }
        let combined = mul3(&inv_out, &m_in_scaled);

        let mut shaper_in = [[0i32; 256]; 3];
        for c in 0..3 {
            for i in 0..256 {
                let r = (i as f64 / 255.0) as f32;
                let y = curves[c].eval_f32(r);
                shaper_in[c][i] = if y < 131072.0 {
                    fixed14(y as f64)
                } else {
                    i32::MAX
                };
            }
        }
        let mut matrix = [[0i32; 3]; 3];
        for (r, row) in combined.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                matrix[r][c] = fixed14(v);
            }
        }
        let mut shaper_out: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for table in &mut shaper_out {
            table.reserve(16385);
            for i in 0..=16384 {
                let r = (i as f64 / 16384.0) as f32;
                let mut val = eval_srgb_inverse(r);
                if val < 0.0 {
                    val = 0.0;
                }
                if val > 1.0 {
                    val = 1.0;
                }
                let w = saturate_word(val as f64 * 65535.0) as u32;
                let b = ((w * 65281 + 8_388_608) >> 24) & 0xff;
                table.push(b as u8);
            }
        }
        Ok(RgbTransform {
            shaper_in,
            matrix,
            shaper_out,
        })
    }

    fn apply<const N: usize>(&self, pixels: &mut [u8]) {
        for px in pixels.chunks_exact_mut(N) {
            let r = self.shaper_in[0][px[0] as usize] as i64;
            let g = self.shaper_in[1][px[1] as usize] as i64;
            let b = self.shaper_in[2][px[2] as usize] as i64;
            for c in 0..3 {
                let row = self.matrix[c];
                let l = (row[0] as i64 * r
                    + row[1] as i64 * g
                    + row[2] as i64 * b
                    + 0x2000)
                    >> 14;
                let l = l.clamp(0, 16384) as usize;
                px[c] = self.shaper_out[c][l];
            }
        }
    }
}

fn convert_gray<const N: usize>(rgb: &mut [u8], profile: &Profile<'_>) -> Result<()> {
    if profile.pcs() != *b"XYZ " {
        return ierr("gray profile PCS is not XYZ");
    }
    reject_lut(profile)?;
    let trc = read_curve(profile.tag(b"kTRC").ok_or_else(|| {
        Error("ICC profile: gray profile is missing kTRC".into())
    })?)?;
    let mut table = [0u8; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let r = (i as f64 / 255.0) as f32;
        let linear = trc.eval_f32(r);
        let mut val = eval_srgb_inverse(linear);
        if val < 0.0 {
            val = 0.0;
        }
        if val > 1.0 {
            val = 1.0;
        }
        let w = saturate_word(val as f64 * 65535.0) as u32;
        *slot = (((w * 65281 + 8_388_608) >> 24) & 0xff) as u8;
    }
    for px in rgb.chunks_exact_mut(N) {
        let g = table[px[0] as usize];
        px[1] = g;
        px[2] = g;
    }
    Ok(())
}

/// Convert an 8-bit RGB buffer from the colour space described by an ICC
/// profile to sRGB, in place.
pub fn convert_rgb(rgb: &mut [u8], profile_data: &[u8]) -> Result<()> {
    convert::<3>(rgb, profile_data)
}

/// [`convert_rgb`] for pixels of `N` bytes, which begin with red, green and blue.
pub fn convert<const N: usize>(rgb: &mut [u8], profile_data: &[u8]) -> Result<()> {
    if N < 3 || rgb.len() % N != 0 {
        return ierr("RGB buffer length is not a multiple of three");
    }
    let profile = Profile::parse(profile_data)?;
    match profile.color_space() {
        [b'R', b'G', b'B', b' '] => {
            let transform = RgbTransform::build(&profile)?;
            // A part for each thread, of whole pixels.
            let threads = crate::threads_for(rgb.len() / (N << 18)).max(1);
            let part = (rgb.len() / N).div_ceil(threads).max(1) * N;
            std::thread::scope(|scope| {
                let mut parts = rgb.chunks_mut(part);
                let first = parts.next();
                for part in parts {
                    scope.spawn(|| transform.apply::<N>(part));
                }
                if let Some(part) = first {
                    transform.apply::<N>(part);
                }
            });
            Ok(())
        }
        [b'G', b'R', b'A', b'Y'] => convert_gray::<N>(rgb, &profile),
        other => ierr(format!(
            "unsupported profile colour space '{}'",
            String::from_utf8_lossy(&other)
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xyz_tag(x: f64, y: f64, z: f64) -> Vec<u8> {
        let mut out = b"XYZ \0\0\0\0".to_vec();
        for v in [x, y, z] {
            out.extend_from_slice(&((v * 65536.0).round() as i32).to_be_bytes());
        }
        out
    }

    fn para_srgb() -> Vec<u8> {
        let mut out = b"para\0\0\0\0".to_vec();
        out.extend_from_slice(&3u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        for v in [SRGB_GAMMA, SRGB_A, SRGB_B, SRGB_C, SRGB_D] {
            out.extend_from_slice(&((v * 65536.0).round() as i32).to_be_bytes());
        }
        out
    }

    fn build_profile(color_space: &[u8; 4], tags: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let table_size = tags.len() * 12;
        let mut out = vec![0u8; 132 + table_size];
        let mut body_all = Vec::new();
        for (i, (sig, body)) in tags.iter().enumerate() {
            let off = 132 + table_size + body_all.len();
            out[132 + i * 12..132 + i * 12 + 4].copy_from_slice(sig);
            out[132 + i * 12 + 4..132 + i * 12 + 8].copy_from_slice(&(off as u32).to_be_bytes());
            out[132 + i * 12 + 8..132 + i * 12 + 12]
                .copy_from_slice(&(body.len() as u32).to_be_bytes());
            body_all.extend_from_slice(body);
        }
        out.extend_from_slice(&body_all);
        let size = out.len() as u32;
        out[0..4].copy_from_slice(&size.to_be_bytes());
        out[16..20].copy_from_slice(color_space);
        out[20..24].copy_from_slice(b"XYZ ");
        out[36..40].copy_from_slice(b"acsp");
        out[128..132].copy_from_slice(&(tags.len() as u32).to_be_bytes());
        out
    }

    fn srgb_profile() -> Vec<u8> {
        build_profile(
            b"RGB ",
            &[
                (*b"rXYZ", xyz_tag(SRGB_D50[0][0], SRGB_D50[1][0], SRGB_D50[2][0])),
                (*b"gXYZ", xyz_tag(SRGB_D50[0][1], SRGB_D50[1][1], SRGB_D50[2][1])),
                (*b"bXYZ", xyz_tag(SRGB_D50[0][2], SRGB_D50[1][2], SRGB_D50[2][2])),
                (*b"rTRC", para_srgb()),
                (*b"gTRC", para_srgb()),
                (*b"bTRC", para_srgb()),
            ],
        )
    }

    #[test]
    fn srgb_profile_is_identity_on_all_levels() {
        let profile = srgb_profile();
        let mut rgb = Vec::with_capacity(256 * 3);
        for v in 0..=255u8 {
            rgb.extend_from_slice(&[v, v, v]);
        }
        let original = rgb.clone();
        convert_rgb(&mut rgb, &profile).unwrap();
        assert_eq!(rgb, original);
    }

    #[test]
    fn p3_style_profile_changes_saturated_colors() {
        // Wide-gamut red primary (Display P3-like) must map into sRGB.
        let profile = build_profile(
            b"RGB ",
            &[
                (*b"rXYZ", xyz_tag(0.515_12, 0.241_18, -0.001_05)),
                (*b"gXYZ", xyz_tag(0.291_99, 0.692_22, 0.041_89)),
                (*b"bXYZ", xyz_tag(0.157_10, 0.066_58, 0.784_05)),
                (*b"rTRC", para_srgb()),
                (*b"gTRC", para_srgb()),
                (*b"bTRC", para_srgb()),
            ],
        );
        let mut rgb = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
        convert_rgb(&mut rgb, &profile).unwrap();
        assert!(rgb[0] == 255 && rgb[1] < 60 && rgb[2] < 60, "red: {rgb:?}");
        assert!(rgb[4] > 200 && rgb[3] < 100, "green: {rgb:?}");
        assert!(rgb[8] > 200 && rgb[6] < 100, "blue: {rgb:?}");
    }

    #[test]
    fn lut_profile_is_rejected_by_name() {
        let profile = build_profile(
            b"RGB ",
            &[(*b"A2B0", b"mAB \0\0\0\0".to_vec())],
        );
        let mut rgb = [0u8; 3];
        let err = convert_rgb(&mut rgb, &profile).unwrap_err();
        assert!(err.0.contains("LUT-based"), "unexpected error: {err}");
    }

    #[test]
    fn lut_profile_with_colorants_is_rejected_by_name() {
        // A profile carrying both A2B0 and colorant/TRC tags must still be
        // rejected: colour management engines prefer the LUT tag.
        let mut tags = vec![(*b"A2B0", b"mAB \0\0\0\0".to_vec())];
        tags.extend_from_slice(&[
            (*b"rXYZ", xyz_tag(SRGB_D50[0][0], SRGB_D50[1][0], SRGB_D50[2][0])),
            (*b"gXYZ", xyz_tag(SRGB_D50[0][1], SRGB_D50[1][1], SRGB_D50[2][1])),
            (*b"bXYZ", xyz_tag(SRGB_D50[0][2], SRGB_D50[1][2], SRGB_D50[2][2])),
            (*b"rTRC", para_srgb()),
            (*b"gTRC", para_srgb()),
            (*b"bTRC", para_srgb()),
        ]);
        let profile = build_profile(b"RGB ", &tags);
        let mut rgb = [0u8; 3];
        let err = convert_rgb(&mut rgb, &profile).unwrap_err();
        assert!(err.0.contains("LUT-based"), "unexpected error: {err}");
    }

    #[test]
    fn gray_lut_profile_is_rejected_by_name() {
        let profile = build_profile(
            b"GRAY",
            &[
                (*b"kTRC", para_srgb()),
                (*b"A2B0", b"mAB \0\0\0\0".to_vec()),
            ],
        );
        let mut rgb = [0u8; 3];
        let err = convert_rgb(&mut rgb, &profile).unwrap_err();
        assert!(err.0.contains("LUT-based"), "unexpected error: {err}");
    }

    #[test]
    fn malformed_profiles_are_rejected_by_name() {
        let mut rgb = [0u8; 3];
        assert!(convert_rgb(&mut rgb, b"short").unwrap_err().0.contains("ICC profile"));
        let mut bad = srgb_profile();
        bad[36..40].copy_from_slice(b"nope");
        assert!(convert_rgb(&mut rgb, &bad).unwrap_err().0.contains("acsp"));
    }
}
