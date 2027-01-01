//! A JPEG-LS encoder for the tests, written from the code segments of ITU-T
//! T.87 Annex A and with its names.

#![allow(non_snake_case)]

use super::segment;

/// The samples of a component and its `(Hi, Vi)`.
#[derive(Clone)]
pub struct Component {
    pub sampling: (u8, u8),
    pub width: usize,
    pub lines: Vec<Vec<u16>>,
}

#[derive(Clone)]
pub struct Spec {
    pub width: usize,
    pub height: usize,
    pub precision: u8,
    pub near: i32,
    /// `ILV`: 0 for a scan for each component, 1 by line, 2 by sample.
    pub interleaving: u8,
    /// `MAXVAL`, `T1`, `T2`, `T3` and `RESET`, 0 for the defaults.
    pub presets: Option<[u16; 5]>,
    /// In MCUs.
    pub restart_interval: u32,
    /// Shifted out before, as the point transform.
    pub shift: u8,
    pub components: Vec<Component>,
}

#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    byte: u32,
    free: u32,
}

impl Bits {
    fn new() -> Bits {
        Bits { free: 8, ..Bits::default() }
    }

    fn append(&mut self, value: u32, bits: u32) {
        for bit in (0..bits).rev() {
            self.free -= 1;
            self.byte |= ((u64::from(value) >> bit) as u32 & 1) << self.free;
            if self.free == 0 {
                self.bytes.push(self.byte as u8);
                // A.1: a zero bit follows an FF.
                self.free = if self.byte == 0xFF { 7 } else { 8 };
                self.byte = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.free < 8 {
            self.bytes.push(self.byte as u8);
        }
        self.bytes
    }
}

const J: [u32; 32] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15];

struct Coder {
    bits: Bits,
    MAXVAL: i32,
    NEAR: i32,
    RANGE: i32,
    T: [i32; 3],
    RESET: i32,
    qbpp: u32,
    LIMIT: u32,
    A: [i32; 367],
    B: [i32; 365],
    C: [i32; 365],
    N: [i32; 367],
    Nn: [i32; 2],
}

fn log2_up(value: i32) -> u32 {
    (0..).find(|&bits| 1i64 << bits >= i64::from(value)).unwrap()
}

impl Coder {
    fn new(spec: &Spec) -> Coder {
        let presets = spec.presets.unwrap_or_default().map(i32::from);
        let NEAR = spec.near;
        let MAXVAL = if presets[0] == 0 { (1 << spec.precision) - 1 } else { presets[0] };
        let clamp = |i: i32, j: i32| if i > MAXVAL || i < j { j } else { i };
        // Figures C.4 and C.5.
        let mut T = [0; 3];
        if MAXVAL >= 128 {
            let factor = (MAXVAL.min(4095) + 128) / 256;
            T[0] = clamp(factor + 2 + 3 * NEAR, NEAR + 1);
            T[1] = clamp(factor * (7 - 3) + 3 + 5 * NEAR, T[0]);
            T[2] = clamp(factor * (21 - 4) + 4 + 7 * NEAR, T[1]);
        } else {
            let factor = 256 / (MAXVAL + 1);
            T[0] = clamp(2.max(3 / factor + 3 * NEAR), NEAR + 1);
            T[1] = clamp(3.max(7 / factor + 5 * NEAR), T[0]);
            T[2] = clamp(4.max(21 / factor + 7 * NEAR), T[1]);
        }
        for (t, &preset) in T.iter_mut().zip(&presets[1..4]) {
            if preset != 0 {
                *t = preset;
            }
        }
        let RANGE = (MAXVAL + 2 * NEAR) / (2 * NEAR + 1) + 1;
        let bpp = 2.max(log2_up(MAXVAL + 1));
        Coder {
            bits: Bits::new(),
            MAXVAL,
            NEAR,
            RANGE,
            T,
            RESET: if presets[4] == 0 { 64 } else { presets[4] },
            qbpp: log2_up(RANGE),
            LIMIT: 2 * (bpp + 8.max(bpp)),
            A: [2.max((RANGE + 32) / 64); 367],
            B: [0; 365],
            C: [0; 365],
            N: [1; 367],
            Nn: [0; 2],
        }
    }

    fn quantize_gradient(&self, D: i32) -> i32 {
        let [T1, T2, T3] = self.T;
        match D {
            _ if D <= -T3 => -4,
            _ if D <= -T2 => -3,
            _ if D <= -T1 => -2,
            _ if D < -self.NEAR => -1,
            _ if D <= self.NEAR => 0,
            _ if D < T1 => 1,
            _ if D < T2 => 2,
            _ if D < T3 => 3,
            _ => 4,
        }
    }

    fn golomb(&mut self, k: u32, limit: u32, value: i32) {
        let high = value as u32 >> k;
        if high < limit - self.qbpp - 1 {
            self.bits.append(0, high);
            self.bits.append(1, 1);
            self.bits.append(value as u32 & ((1 << k) - 1), k);
        } else {
            self.bits.append(0, limit - self.qbpp - 1);
            self.bits.append(1, 1);
            self.bits.append(value as u32 - 1, self.qbpp);
        }
    }

    /// Code segments A.8 and A.9: the error to code, and the sample that the
    /// decoder will have.
    fn quantize(&self, Errval: i32, Px: i32, SIGN: i32) -> (i32, i32) {
        let step = 2 * self.NEAR + 1;
        let mut error = if Errval > 0 { (Errval + self.NEAR) / step } else { -(self.NEAR - Errval) / step };
        let Rx = (Px + SIGN * error * step).clamp(0, self.MAXVAL);
        if error < 0 {
            error += self.RANGE;
        }
        if error >= (self.RANGE + 1) / 2 {
            error -= self.RANGE;
        }
        (error, Rx)
    }

    fn regular(&mut self, Q: [i32; 3], [Ra, Rb, Rc]: [i32; 3], Ix: i32) -> i32 {
        let first = Q.iter().find(|&&q| q != 0).copied().unwrap_or(0);
        let SIGN = if first < 0 { -1 } else { 1 };
        // One to one into 0..=364 is all that is asked of it.
        let q = (SIGN * (81 * Q[0] + 9 * Q[1] + Q[2])) as usize;
        let mut Px = if Rc >= Ra.max(Rb) {
            Ra.min(Rb)
        } else if Rc <= Ra.min(Rb) {
            Ra.max(Rb)
        } else {
            Ra + Rb - Rc
        };
        Px = (Px + SIGN * self.C[q]).clamp(0, self.MAXVAL);
        let (Errval, Rx) = self.quantize(SIGN * (Ix - Px), Px, SIGN);
        let k = (0..).find(|&k| self.N[q] << k >= self.A[q]).unwrap();
        let MErrval = if self.NEAR == 0 && k == 0 && 2 * self.B[q] <= -self.N[q] {
            if Errval >= 0 { 2 * Errval + 1 } else { -2 * (Errval + 1) }
        } else if Errval >= 0 {
            2 * Errval
        } else {
            -2 * Errval - 1
        };
        self.golomb(k, self.LIMIT, MErrval);
        // Code segments A.12 and A.13.
        self.B[q] += Errval * (2 * self.NEAR + 1);
        self.A[q] += Errval.abs();
        if self.N[q] == self.RESET {
            self.A[q] >>= 1;
            self.B[q] = if self.B[q] >= 0 { self.B[q] >> 1 } else { -((1 - self.B[q]) >> 1) };
            self.N[q] >>= 1;
        }
        self.N[q] += 1;
        if self.B[q] <= -self.N[q] {
            self.B[q] += self.N[q];
            if self.C[q] > -128 {
                self.C[q] -= 1;
            }
            if self.B[q] <= -self.N[q] {
                self.B[q] = -self.N[q] + 1;
            }
        } else if self.B[q] > 0 {
            self.B[q] -= self.N[q];
            if self.C[q] < 127 {
                self.C[q] += 1;
            }
            if self.B[q] > 0 {
                self.B[q] = 0;
            }
        }
        Rx
    }

    /// A.7.2.
    fn interruption(&mut self, Ra: i32, Rb: i32, Ix: i32, joint: bool, run_bits: u32) -> i32 {
        let RItype = usize::from(!joint && (Ra - Rb).abs() <= self.NEAR);
        let Px = if RItype == 1 { Ra } else { Rb };
        let SIGN = if RItype == 0 && Ra > Rb { -1 } else { 1 };
        let (Errval, Rx) = self.quantize(SIGN * (Ix - Px), Px, SIGN);
        let q = 365 + RItype;
        let TEMP = if RItype == 0 { self.A[365] } else { self.A[366] + (self.N[366] >> 1) };
        let k = (0..).find(|&k| self.N[q] << k >= TEMP).unwrap();
        let Nn = self.Nn[RItype];
        let map = (k == 0 && Errval > 0 && 2 * Nn < self.N[q])
            || (Errval < 0 && 2 * Nn >= self.N[q])
            || (Errval < 0 && k != 0);
        let EMErrval = 2 * Errval.abs() - RItype as i32 - i32::from(map);
        self.golomb(k, self.LIMIT - run_bits - 1, EMErrval);
        if Errval < 0 {
            self.Nn[RItype] += 1;
        }
        self.A[q] += (EMErrval + 1 - RItype as i32) >> 1;
        if self.N[q] == self.RESET {
            self.A[q] >>= 1;
            self.N[q] >>= 1;
            self.Nn[RItype] >>= 1;
        }
        self.N[q] += 1;
        Rx
    }

    /// A line of each of the components. `above` and the result have `Rc` or
    /// `Ra` of the first sample in front, and `above` has `Rd` of the last one
    /// behind.
    fn line(&mut self, lines: &[&[u16]], above: &mut [Vec<i32>], RUNindex: &mut usize) {
        let width = lines[0].len();
        let joint = lines.len() > 1;
        let mut done: Vec<Vec<i32>> = above.iter().map(|above| vec![above[1]]).collect();
        let Ix = |n: usize, x: usize| i32::from(lines[n][x - 1]);
        let mut x = 1;
        while x <= width {
            let gradients: Vec<[i32; 3]> = (0..lines.len())
                .map(|n| {
                    let (Ra, Rb, Rc, Rd) = (done[n][x - 1], above[n][x], above[n][x - 1], above[n][x + 1]);
                    [Rd - Rb, Rb - Rc, Rc - Ra]
                })
                .collect();
            if gradients.iter().flatten().any(|D| D.abs() > self.NEAR) {
                for n in 0..lines.len() {
                    let Q = gradients[n].map(|D| self.quantize_gradient(D));
                    let Rx = self.regular(Q, [done[n][x - 1], above[n][x], above[n][x - 1]], Ix(n, x));
                    done[n].push(Rx);
                }
                x += 1;
                continue;
            }
            // Code segments A.14 to A.16.
            let RUNval: Vec<i32> = done.iter().map(|done| done[x - 1]).collect();
            let goes_on = |x: usize| x <= width && (0..lines.len()).all(|n| (Ix(n, x) - RUNval[n]).abs() <= self.NEAR);
            let mut RUNcnt = (0..).find(|&length| !goes_on(x + length)).unwrap();
            for (done, &value) in done.iter_mut().zip(&RUNval) {
                done.extend(std::iter::repeat(value).take(RUNcnt));
            }
            x += RUNcnt;
            while RUNcnt >= 1 << J[*RUNindex] {
                self.bits.append(1, 1);
                RUNcnt -= 1 << J[*RUNindex];
                *RUNindex = (*RUNindex + 1).min(31);
            }
            if x > width {
                if RUNcnt > 0 {
                    self.bits.append(1, 1);
                }
                break;
            }
            let run_bits = J[*RUNindex];
            self.bits.append(0, 1);
            self.bits.append(RUNcnt as u32, run_bits);
            *RUNindex = RUNindex.saturating_sub(1);
            for n in 0..lines.len() {
                let Rx = self.interruption(RUNval[n], above[n][x], Ix(n, x), joint, run_bits);
                done[n].push(Rx);
            }
            x += 1;
        }
        for (above, mut done) in above.iter_mut().zip(done) {
            done.push(done[width]);
            *above = done;
        }
    }
}

/// The image, with a mapping table number for its components if `mapped`, and
/// whatever `segments` has before the frame header.
pub fn encode(spec: &Spec, segments: &[u8], mapped: u8) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    out.extend(segments);
    let mut header = vec![spec.precision];
    header.extend((spec.height as u16).to_be_bytes());
    header.extend((spec.width as u16).to_be_bytes());
    header.push(spec.components.len() as u8);
    for (n, component) in spec.components.iter().enumerate() {
        header.extend([n as u8 + 1, component.sampling.0 << 4 | component.sampling.1, 0]);
    }
    segment(&mut out, 0xF7, &header);
    if let Some(presets) = spec.presets {
        let mut payload = vec![1];
        payload.extend(presets.iter().flat_map(|value| value.to_be_bytes()));
        segment(&mut out, 0xF8, &payload);
    }
    if spec.restart_interval != 0 {
        let bytes = spec.restart_interval.to_be_bytes();
        // Two to four bytes (C.2.5).
        segment(&mut out, 0xDD, &bytes[(spec.restart_interval % 3) as usize % 3..]);
    }
    let all: Vec<usize> = (0..spec.components.len()).collect();
    let scans: Vec<&[usize]> = if spec.interleaving == 0 { all.chunks(1).collect() } else { vec![&all] };
    for scan in scans {
        let mut payload = vec![scan.len() as u8];
        payload.extend(scan.iter().flat_map(|&n| [n as u8 + 1, mapped]));
        payload.extend([spec.near as u8, spec.interleaving, spec.shift]);
        segment(&mut out, 0xDA, &payload);
        // B.4: an MCU is a line, or Vi lines of each component.
        let of = |n: usize| &spec.components[n];
        let down = |n: usize| if spec.interleaving == 1 { usize::from(of(n).sampling.1) } else { 1 };
        let mcus = of(scan[0]).lines.len().div_ceil(down(scan[0]));
        let interval = if spec.restart_interval == 0 { mcus } else { spec.restart_interval as usize };
        for (number, first) in (0..mcus).step_by(interval).enumerate() {
            if number > 0 {
                out.extend([0xFF, 0xD0 + (number as u8 - 1) % 8]);
            }
            let mut coder = Coder::new(spec);
            let mut above: Vec<Vec<i32>> = scan.iter().map(|&n| vec![0; of(n).width + 2]).collect();
            let mut RUNindex = vec![0; scan.len()];
            for mcu in first..(first + interval).min(mcus) {
                let shifted = |n: usize, y: usize| -> Vec<u16> {
                    // Lines that complete an MCU are whatever the encoder likes.
                    let line = of(n).lines.get(y).or(of(n).lines.last()).unwrap();
                    line.iter().map(|&sample| sample >> spec.shift).collect()
                };
                if spec.interleaving == 2 {
                    let lines: Vec<_> = scan.iter().map(|&n| shifted(n, mcu)).collect();
                    let lines: Vec<&[u16]> = lines.iter().map(|line| &line[..]).collect();
                    coder.line(&lines, &mut above, &mut RUNindex[0]);
                    continue;
                }
                for (at, &n) in scan.iter().enumerate() {
                    for y in 0..down(n) {
                        let line = shifted(n, mcu * down(n) + y);
                        coder.line(&[&line], &mut above[at..=at], &mut RUNindex[at]);
                    }
                }
            }
            out.extend(coder.bits.finish());
        }
    }
    out.extend([0xFF, 0xD9]);
    out
}
