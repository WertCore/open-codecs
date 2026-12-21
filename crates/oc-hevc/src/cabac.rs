//! HEVC/H.265 CABAC entropy decoder (ITU-T H.265 clause 9.3).
//!
//! The arithmetic coder is the binary arithmetic coder shared with H.264: a
//! 9 bit range register, a 9 bit offset register and a 64 state probability
//! machine per context.

use crate::error::{Error, Result};

#[cfg(feature = "debug-traces")]
fn trace_cabac() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| crate::trace::enabled("OC_CABAC"))
}

/// Release builds have no tracing: the check folds away completely instead of
/// doing a OnceLock load on every bin.
#[cfg(not(feature = "debug-traces"))]
#[inline(always)]
fn trace_cabac() -> bool {
    false
}

/// rangeTabLPS: next range for the least probable symbol (H.265 table 9-44).
const LPS_TABLE: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// transIdxMPS (H.265 table 9-45).
const NEXT_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// transIdxLPS (H.265 table 9-46).
const NEXT_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// One adaptive binary probability model: 64 states plus the MPS bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ContextModel {
    pub state: u8,
    pub mps: u8,
}

impl ContextModel {
    /// Initialises the model from the 8 bit initValue of the standard
    /// (clause 9.3.2.2), with slope and intersection derived from SliceQpY.
    pub fn init(&mut self, init_value: u32, qp: i32) {
        let slope = (init_value >> 4) as i32;
        let intercept = (init_value & 0xf) as i32;
        let m = slope * 5 - 45;
        let n = (intercept << 3) - 16;
        let qp = qp.clamp(0, 51);
        let pre = (((m * qp) >> 4) + n).clamp(1, 126);
        if pre <= 63 {
            self.mps = 0;
            self.state = (63 - pre) as u8;
        } else {
            self.mps = 1;
            self.state = (pre - 64) as u8;
        }
    }

    pub fn set_uninitialised_p(&mut self) {
        self.state = 0;
        self.mps = 0;
    }
}

pub struct CabacDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    range: u32,
    offset: u32,
    pub overread: usize,
    bins: usize,
}

impl<'a> CabacDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut decoder = CabacDecoder {
            data,
            bit_pos: 0,
            range: 510,
            offset: 0,
            overread: 0,
            bins: 0,
        };
        let bits = decoder.read_bits(9);
        decoder.offset = bits;
        if trace_cabac() {
            eprintln!(
                "init r:{} v:{} bytes {:02x?}",
                decoder.range,
                decoder.offset,
                &data[..data.len().min(8)]
            );
        }
        decoder
    }

    pub fn byte_position(&self) -> usize {
        self.bit_pos >> 3
    }

    pub fn bit_position(&self) -> usize {
        self.bit_pos
    }

    /// Number of bins decoded so far, context-coded and bypass.
    #[inline]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Byte-aligns the bit reader for raw PCM samples (H.265 9.3.4.5): the
    /// arithmetic coder's lookahead is discarded and alignment bits are
    /// skipped to the byte boundary the encoder flushed to.  This decoder
    /// holds a 9-bit lookahead; the spec flush convention (two flush bytes
    /// plus one-bits to a byte boundary) assumes a 16-bit lookahead, so
    /// alignment targets the boundary 7 fetched bits beyond that.
    pub fn pcm_align(&mut self) {
        let target = (self.bit_pos + 14) & !7;
        while self.bit_pos < target {
            self.read_bit();
        }
    }

    /// Reads raw PCM sample bits after [`pcm_align`].  Samples are packed
    /// most-significant bit first starting at the byte boundary.
    pub fn read_pcm_bits(&mut self, count: u32) -> u32 {
        self.read_bits(count)
    }

    /// Restarts the arithmetic coder at the current byte position with its
    /// initial state, as after a PCM block's raw samples (H.265 9.3.4.5).
    /// Context models are the caller's and keep their evolved state.
    pub fn pcm_restart(&mut self) {
        debug_assert!(self.bit_pos & 7 == 0);
        self.range = 510;
        self.offset = self.read_bits(9);
        self.overread = 0;
    }

    /// One bit from the stream, MSB first.  The bounds check is on the byte
    /// index rather than the bit index, and the byte is read once.
    #[inline(always)]
    fn read_bit(&mut self) -> u32 {
        let byte_index = self.bit_pos >> 3;
        if byte_index >= self.data.len() {
            self.overread += 1;
            self.bit_pos += 1;
            return 0;
        }
        // SAFETY: byte_index < data.len() checked above.
        let byte = unsafe { *self.data.get_unchecked(byte_index) };
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        ((byte >> shift) & 1) as u32
    }

    pub fn read_bits(&mut self, count: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.read_bit();
        }
        value
    }

    pub fn read_bypass_bits(&mut self, count: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.decode_bypass();
        }
        value
    }

    #[inline(always)]
    fn renormalize(&mut self) {
        while self.range < 256 {
            self.range <<= 1;
            self.offset = ((self.offset << 1) | self.read_bit()) & 0x1ff;
        }
    }

    /// Decodes one bin using an adaptive context.
    pub fn decode_bin(&mut self, ctx: &mut ContextModel) -> u32 {
        let state = ctx.state as usize;
        let (r0, v0) = (self.range, self.offset);
        let mps0 = ctx.mps;
        let lps = LPS_TABLE[state][((self.range >> 6) & 3) as usize] as u32;
        let range_mps = self.range - lps;
        let bit;
        if self.offset < range_mps {
            self.range = range_mps;
            bit = ctx.mps as u32;
            ctx.state = NEXT_MPS[state];
        } else {
            self.offset -= range_mps;
            self.range = lps;
            bit = 1 - ctx.mps as u32;
            // An LPS decoded while the model sits in state zero inverts the
            // most probable symbol (H.265 9.3.4.2.2 / HM updateLPS).  The
            // inversion keys off the current state, not the next one: state
            // one also transitions to zero but must not invert.
            if state == 0 {
                ctx.mps ^= 1;
            }
            ctx.state = NEXT_LPS[state];
        }
        self.renormalize();
        self.bins += 1;
        if trace_cabac() {
            eprintln!("[{}] bin r:{:x} v:{:x} st:{} mps:{} bit={} -> r:{:x} v:{:x}", self.bins, r0, v0, state, mps0, bit, self.range, self.offset);
        }
        bit
    }

    /// Decodes a bin with a fixed probability of one half.
    pub fn decode_bypass(&mut self) -> u32 {
        // offset stays below range, which is at most 510, so no masking is
        // needed here; the shift keeps the 9 bit invariant.
        let (r0, v0) = (self.range, self.offset);
        self.offset = (self.offset << 1) | self.read_bit();
        let bit = if self.offset >= self.range {
            self.offset -= self.range;
            1
        } else {
            0
        };
        self.bins += 1;
        if trace_cabac() {
            eprintln!("[{}] byp r:{:x} v:{:x} bit={} -> r:{:x} v:{:x}", self.bins, r0, v0, bit, self.range, self.offset);
        }
        bit
    }

    /// Decodes the end_of_slice_segment_flag style termination bin.
    pub fn decode_terminate(&mut self) -> u32 {
        let (r0, v0) = (self.range, self.offset);
        self.range = self.range.wrapping_sub(2);
        let bit = if self.offset >= self.range {
            1
        } else {
            self.renormalize();
            0
        };
        self.bins += 1;
        if trace_cabac() {
            eprintln!("[{}] term r:{:x} v:{:x} bit={} -> r:{:x} v:{:x}", self.bins, r0, v0, bit, self.range, self.offset);
        }
        bit
    }

    /// Unary with bypass bins, used for coeff_abs_level_remaining prefix.
    pub fn decode_unary_bypass(&mut self, max: u32) -> Result<u32> {
        let mut value = 0u32;
        while value < max && self.decode_bypass() == 1 {
            value += 1;
        }
        Ok(value)
    }

    /// Exp-Golomb order k with bypass bins (clause 9.3.3.3).
    pub fn decode_bypass_egk(&mut self, k: u32) -> Result<u32> {
        let mut base = 0u32;
        let mut n = k;
        loop {
            if self.decode_bypass() == 0 {
                break;
            }
            if n >= 31 {
                return Err(Error::Cabac("exp-golomb order overflow"));
            }
            base += 1 << n;
            n += 1;
        }
        let suffix = self.read_bypass_bits(n);
        Ok(base + suffix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_machine_is_monotonic() {
        for i in 0..63 {
            // H.265 table 9-45 saturates at state 62 before the final 63.
            assert_eq!(NEXT_MPS[i], (i + 1).min(62) as u8);
        }
        assert_eq!(NEXT_LPS[63], 63);
    }

    #[test]
    fn init_values_map_to_valid_state() {
        let mut model = ContextModel::default();
        for value in 0..256u32 {
            model.init(value, 26);
            assert!(model.state <= 63);
        }
    }

    #[test]
    fn bypass_reads_are_msb_first() {
        let mut decoder = CabacDecoder::new(&[0b1010_0000, 0xff]);
        assert_eq!(decoder.decode_bypass(), 1);
        assert_eq!(decoder.decode_bypass(), 0);
        assert_eq!(decoder.decode_bypass(), 1);
    }
}
