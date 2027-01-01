//! Frames to samples (RFC 9639, 9.2 and 9.3).

use crate::bits::Bits;
use crate::predict::{self, Linear};
use crate::{crc, Error, FrameHeader, Result, Stereo, StreamInfo};

/// Residuals that are read before the predictor gets them. The two do not depend
/// on each other, so a CPU that looks ahead works on both at once.
const PIECE: usize = 24;

/// Decodes frames. They do not depend on each other.
pub struct Decoder {
    info: Option<StreamInfo>,
    /// The samples of one channel after the other.
    work: Vec<i32>,
    /// A side channel of 33 bits.
    wide: Vec<i64>,
    simd: bool,
}

impl Decoder {
    /// Without STREAMINFO only frames decode whose headers say everything.
    pub fn new(info: Option<StreamInfo>) -> Decoder {
        Decoder {
            info,
            work: Vec::new(),
            wide: Vec::new(),
            simd: true,
        }
    }

    /// A decoder that keeps to the scalar code, to test the other against.
    #[doc(hidden)]
    pub fn scalar(info: Option<StreamInfo>) -> Decoder {
        Decoder {
            simd: false,
            ..Decoder::new(info)
        }
    }

    pub fn info(&self) -> Option<&StreamInfo> {
        self.info.as_ref()
    }

    /// Decodes the frame at the start of `data` and appends its samples to `out`,
    /// interleaved, as integers of the bit depth in the header. That also says how
    /// many there are. Returns the bytes of the frame, too. Both checksums are
    /// checked, and an error leaves `out` as it was.
    pub fn decode(&mut self, data: &[u8], out: &mut Vec<i32>) -> Result<(FrameHeader, usize)> {
        let header = FrameHeader::parse(data, self.info.as_ref())?;
        let mut bits = Bits::new(data, header.length);
        if let Err(error) = self.subframes(&header, &mut bits) {
            // What is wrong may be that the zeros behind the end were read.
            bits.check()?;
            return Err(error);
        }
        let end = bits.end();
        let sum = data.get(end..end + 2).ok_or(Error::EndsEarly)?;
        if crc::crc16(&data[..end]).to_be_bytes() != sum {
            return Err(Error::Malformed("the checksum of a frame is wrong"));
        }
        let start = out.len();
        let result = self.interleave(&header, out);
        if result.is_err() {
            out.truncate(start);
        }
        result.map(|()| (header, end + 2))
    }

    /// Decodes all channels to `work`.
    fn subframes(&mut self, header: &FrameHeader, bits: &mut Bits) -> Result<()> {
        let length = header.block_size as usize;
        self.work.resize(length * header.channels, 0);
        for (channel, x) in self.work.chunks_exact_mut(length).enumerate() {
            let side = match header.stereo {
                Stereo::Independent => false,
                Stereo::SideRight => channel == 0,
                Stereo::LeftSide | Stereo::MidSide => channel == 1,
            };
            let depth = header.bit_depth + side as u32;
            if depth > 32 {
                self.wide.resize(length, 0);
                subframe(bits, x, Some(&mut self.wide), depth, self.simd)?;
            } else {
                subframe(bits, x, None, depth, self.simd)?;
            }
            bits.check()?;
        }
        Ok(())
    }

    /// Undoes the stereo decorrelation (RFC 9639, 4.2).
    fn interleave(&self, header: &FrameHeader, out: &mut Vec<i32>) -> Result<()> {
        let length = header.block_size as usize;
        let channels = header.channels;
        let start = out.len();
        out.resize(start + length * channels, 0);
        let out = &mut out[start..];
        let (first, rest) = self.work.split_at(length);
        let depth = header.bit_depth;
        if depth == 32 && header.stereo != Stereo::Independent {
            return join_wide(header.stereo, first, rest, &self.wide, out);
        }
        let fits = match (header.stereo, channels) {
            (Stereo::LeftSide, _) => join(first, rest, out, depth, |left, side| {
                (left, left.wrapping_sub(side))
            }),
            (Stereo::SideRight, _) => join(first, rest, out, depth, |side, right| {
                (right.wrapping_add(side), right)
            }),
            (Stereo::MidSide, _) => join(first, rest, out, depth, |mid, side| {
                // The low bit of the sum was dropped, and is that of the
                // difference as well.
                let sum = mid << 1 | (side & 1);
                (sum.wrapping_add(side) >> 1, sum.wrapping_sub(side) >> 1)
            }),
            (Stereo::Independent, 2) => join(first, rest, out, depth, |left, right| (left, right)),
            _ => {
                let mut extra = 0;
                for (channel, x) in self.work.chunks_exact(length).enumerate() {
                    let places = out[channel..].iter_mut().step_by(channels);
                    for (to, &x) in places.zip(x) {
                        *to = x;
                        extra |= x ^ x >> 31;
                    }
                }
                extra >> (depth - 1) == 0
            }
        };
        fits.then_some(()).ok_or(TOO_LARGE)
    }
}

const TOO_LARGE: Error = Error::Malformed("a sample has more bits than the stream");

/// Writes two channels as `decorrelate` makes them, and returns whether all
/// samples have only `depth` bits.
#[inline(always)]
fn join(
    first: &[i32],
    second: &[i32],
    out: &mut [i32],
    depth: u32,
    decorrelate: impl Fn(i32, i32) -> (i32, i32),
) -> bool {
    let mut extra = 0;
    for ((to, &a), &b) in out.chunks_exact_mut(2).zip(first).zip(second) {
        let (left, right) = decorrelate(a, b);
        to[0] = left;
        to[1] = right;
        extra |= (left ^ left >> 31) | (right ^ right >> 31);
    }
    extra >> (depth - 1) == 0
}

/// [`join`] with a side channel of 33 bits.
fn join_wide(
    stereo: Stereo,
    first: &[i32],
    second: &[i32],
    side: &[i64],
    out: &mut [i32],
) -> Result<()> {
    for (i, to) in out.chunks_exact_mut(2).enumerate() {
        let side = side[i];
        let (left, right) = match stereo {
            Stereo::SideRight => {
                let right = i64::from(second[i]);
                (right.wrapping_add(side), right)
            }
            Stereo::MidSide => {
                let sum = i64::from(first[i]) << 1 | (side & 1);
                (sum.wrapping_add(side) >> 1, sum.wrapping_sub(side) >> 1)
            }
            _ => {
                let left = i64::from(first[i]);
                (left, left.wrapping_sub(side))
            }
        };
        to[0] = i32::try_from(left).map_err(|_| TOO_LARGE)?;
        to[1] = i32::try_from(right).map_err(|_| TOO_LARGE)?;
    }
    Ok(())
}

/// Decodes one subframe of `depth` bits into `x`, or into `wide` if that is too
/// many.
fn subframe(
    bits: &mut Bits,
    x: &mut [i32],
    wide: Option<&mut Vec<i64>>,
    depth: u32,
    simd: bool,
) -> Result<()> {
    let kind = bits.u(8);
    if kind & 0x80 != 0 {
        return Err(Error::Malformed("a subframe does not start with a zero"));
    }
    let wasted = match kind & 1 {
        0 => 0,
        _ => bits.unary()?.saturating_add(1),
    };
    if wasted >= depth {
        return Err(Error::Malformed("a subframe wastes all bits"));
    }
    let width = depth - wasted;
    let kind = kind >> 1;
    match wide {
        Some(wide) if width > 32 => subframe_wide(bits, kind, x, wide, width, simd),
        Some(wide) => {
            subframe_narrow(bits, kind, x, width, simd)?;
            for (wide, &x) in wide.iter_mut().zip(x.iter()) {
                *wide = i64::from(x) << wasted;
            }
            Ok(())
        }
        None => {
            subframe_narrow(bits, kind, x, width, simd)?;
            if wasted > 0 {
                x.iter_mut().for_each(|x| *x <<= wasted);
            }
            Ok(())
        }
    }
}

const RESERVED: Error = Error::Malformed("a reserved subframe type");

fn subframe_narrow(
    bits: &mut Bits,
    kind: u32,
    x: &mut [i32],
    width: u32,
    simd: bool,
) -> Result<()> {
    match kind {
        0 => x.fill(bits.i(width) as i32),
        1 => {
            // Too much for the packet is found out before all of it is read.
            for piece in x.chunks_mut(1024) {
                piece.iter_mut().for_each(|x| *x = bits.i(width) as i32);
                bits.check()?;
            }
        }
        8..=12 => {
            let order = kind as usize - 8;
            warm_up(bits, x, order, |bits| bits.i(width) as i32)?;
            residual(bits, x, order, simd, |x, from, to| {
                predict::restore_fixed(order, x, from, to)
            })?;
        }
        32.. => {
            let order = kind as usize - 31;
            warm_up(bits, x, order, |bits| bits.i(width) as i32)?;
            let predictor = linear(bits, order, width)?;
            residual(bits, x, order, simd, |x, from, to| {
                predictor.restore(x, from, to, simd)
            })?;
        }
        _ => return Err(RESERVED),
    }
    Ok(())
}

/// Residuals have 32 bits even here, and wait in `x`.
fn subframe_wide(
    bits: &mut Bits,
    kind: u32,
    x: &mut [i32],
    wide: &mut [i64],
    width: u32,
    simd: bool,
) -> Result<()> {
    match kind {
        0 => wide.fill(bits.i(width)),
        1 => {
            for piece in wide.chunks_mut(1024) {
                piece.iter_mut().for_each(|x| *x = bits.i(width));
                bits.check()?;
            }
        }
        8..=12 => {
            let order = kind as usize - 8;
            warm_up(bits, wide, order, |bits| bits.i(width))?;
            residual(bits, x, order, simd, |_, _, _| {})?;
            predict::restore_fixed_wide(order, x, wide);
        }
        32.. => {
            let order = kind as usize - 31;
            warm_up(bits, wide, order, |bits| bits.i(width))?;
            let predictor = linear(bits, order, width)?;
            residual(bits, x, order, simd, |_, _, _| {})?;
            predictor.restore_wide(x, wide);
        }
        _ => return Err(RESERVED),
    }
    Ok(())
}

/// The samples before the predictor has enough of them.
fn warm_up<T>(
    bits: &mut Bits,
    x: &mut [T],
    order: usize,
    read: impl Fn(&mut Bits) -> T,
) -> Result<()> {
    let first = x.get_mut(..order);
    let first = first.ok_or(Error::Malformed("a block shorter than its predictor"))?;
    first.iter_mut().for_each(|x| *x = read(bits));
    Ok(())
}

fn linear(bits: &mut Bits, order: usize, width: u32) -> Result<Linear> {
    let precision = bits.u(4) + 1;
    if precision == 16 {
        return Err(Error::Malformed("a forbidden coefficient precision"));
    }
    let shift = u32::try_from(bits.i(5));
    let shift = shift.map_err(|_| Error::Malformed("a negative predictor shift"))?;
    let mut coefs = [0; predict::MAX_ORDER];
    for coef in &mut coefs[..order] {
        *coef = bits.i(precision) as i32;
    }
    Ok(Linear::new(&coefs[..order], shift, precision, width))
}

/// Reads the residuals of `x[order..]` (RFC 9639, 9.2.7). `restore` gets the ones
/// from one place up to another as soon as they are there.
fn residual(
    bits: &mut Bits,
    x: &mut [i32],
    order: usize,
    simd: bool,
    mut restore: impl FnMut(&mut [i32], usize, usize),
) -> Result<()> {
    let parameter_bits = match bits.u(2) {
        0 => 4,
        1 => 5,
        _ => return Err(Error::Malformed("a reserved residual coding method")),
    };
    let escape = (1 << parameter_bits) - 1;
    let partitions = bits.u(4);
    let length = x.len() >> partitions;
    if length << partitions != x.len() || length < order {
        return Err(Error::Malformed("a block cannot be split into its partitions"));
    }
    let (mut done, mut at) = (order, order);
    for partition in 1..=1usize << partitions {
        let end = partition * length;
        let parameter = bits.u(parameter_bits);
        let width = if parameter == escape { bits.u(5) } else { 0 };
        while at < end {
            let to = end.min(at + PIECE);
            let piece = &mut x[at..to];
            if parameter == escape {
                bits.escaped(width, piece);
            } else {
                rice(bits, parameter, piece, simd)?;
            }
            at = to;
            // The predictor works on fours.
            let whole = done + (at - done) / 4 * 4;
            if whole - done >= PIECE / 2 {
                restore(x, done, whole);
                done = whole;
            }
        }
        bits.check()?;
    }
    restore(x, done, at);
    Ok(())
}

#[inline]
fn rice(bits: &mut Bits, k: u32, out: &mut [i32], simd: bool) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "bmi1,bmi2,lzcnt")]
        unsafe fn fast(bits: &mut Bits, k: u32, out: &mut [i32]) -> Result<()> {
            bits.rice(k, out)
        }
        if simd && crate::has_avx2() {
            // SAFETY: the CPU has the instructions.
            return unsafe { fast(bits, k, out) };
        }
    }
    let _ = simd;
    bits.rice(k, out)
}
