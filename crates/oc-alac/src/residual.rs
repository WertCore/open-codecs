//! The adaptive Rice code of the prediction residuals.

/// The parameters of one channel's code.
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    pub initial_history: u32,
    pub history_mult: u32,
    pub max_rice: u32,
    /// Bits of a residual that is written out instead of coded, up to 32.
    pub escape_bits: u32,
}

/// A run of zeros follows once the history falls below this.
pub const RUN_BELOW: u32 = 128;
/// The unary prefix that announces a number written out.
pub const ESCAPE: u32 = 9;

/// Keeps the next bits of `data` at the top of a word.
struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load.
    next: usize,
    /// The next bits, from the top; below `valid` they are already right too,
    /// or zero.
    word: u64,
    valid: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], bit_pos: usize) -> Self {
        let mut bits = Bits {
            data,
            next: bit_pos >> 3,
            word: 0,
            valid: 0,
        };
        bits.refill();
        bits.skip((bit_pos & 7) as u32);
        bits
    }

    /// Makes at least 56 bits valid.
    #[inline(always)]
    fn refill(&mut self) {
        let tail = self
            .next
            .checked_add(8)
            .and_then(|end| self.data.get(self.next..end));
        let loaded = match tail {
            Some(bytes) => u64::from_be_bytes(bytes.try_into().unwrap_or_default()),
            None => self.load_end(),
        };
        self.word |= loaded >> self.valid;
        self.next += ((63 - self.valid) >> 3) as usize;
        self.valid |= 56;
    }

    #[cold]
    fn load_end(&self) -> u64 {
        let mut bytes = [0u8; 8];
        if let Some(tail) = self.data.get(self.next..) {
            for (to, from) in bytes.iter_mut().zip(tail) {
                *to = *from;
            }
        }
        u64::from_be_bytes(bytes)
    }

    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.word <<= n;
        self.valid -= n;
    }

    fn bit_pos(&self) -> usize {
        self.next * 8 - self.valid as usize
    }

    /// One code with Rice parameter `k` of at least 1, in which a one of the
    /// prefix counts for `(1 << unit) - 1`. Needs 41 valid bits.
    #[inline(always)]
    fn code(&mut self, k: u32, unit: u32, escape_bits: u32) -> u32 {
        let ones = (!self.word).leading_zeros();
        if ones >= ESCAPE {
            let value = (self.word << ESCAPE) >> (64 - escape_bits);
            self.skip(ESCAPE + escape_bits);
            return value as u32;
        }
        self.word <<= ones + 1;
        // The code of a remainder r is k bits of r + 1, except that r = 0
        // takes one bit less: k - 1 zeros.
        let low = (self.word >> (64 - k)) as u32;
        let length = k - (low < 2) as u32;
        self.word <<= length;
        self.valid -= ones + 1 + length;
        (ones << unit) - ones + low.saturating_sub(1)
    }
}

/// Out of line, so that the compiler does not make every `k` wait for the
/// comparison: it is hardly ever over the limit.
#[cold]
#[inline(never)]
fn limited(k: u32, limit: u32) -> u32 {
    k.min(limit)
}

/// Reads `out.len()` residuals starting at `bit_pos` of `data` and returns the
/// bit position after them, or `None` if a run of zeros is longer than the
/// packet. Past the end `data` reads as zeros, so the caller has to look at the
/// position. The limit of the parameter is at least 1 and residuals have 1 to 32
/// bits; `wide` has the rest.
pub fn read(data: &[u8], bit_pos: usize, params: &Params, out: &mut [i32]) -> Option<usize> {
    let mult = params.history_mult;
    // The history is a 32-bit number, so without a limit the parameter would
    // be 22 at most.
    let max_rice = params.max_rice.clamp(1, 22);
    let mut bits = Bits::new(data, bit_pos);
    let mut history = params.initial_history;
    let mut after_run = 0;
    let mut i = 0;
    while i < out.len() {
        bits.refill();
        // floor(log2(history / 512 + 3))
        let mut k = 22 - history.saturating_add(3 << 9).leading_zeros();
        if k > max_rice {
            k = limited(k, max_rice);
        }
        let kept = history.wrapping_sub(history.wrapping_mul(mult) >> 9);
        let code = bits.code(k, k, params.escape_bits).wrapping_add(after_run);
        after_run = 0;
        // Even codes are the positive residuals.
        out[i] = (code >> 1) as i32 ^ -((code & 1) as i32);
        i += 1;
        if code > 0xffff {
            history = 0xffff;
            continue;
        }
        history = kept.wrapping_add(code.wrapping_mul(mult));
        if history < RUN_BELOW && i < out.len() {
            bits.refill();
            // In CoreAudio the limit is not for the number of bits here, only
            // for what the prefix counts. It takes one below 9 to see that.
            let k = history.leading_zeros() - 24 + ((history + 16) >> 6);
            let run = bits.code(k, k.min(max_rice), 16) as usize;
            out.get_mut(i..i + run)?.fill(0);
            i += run;
            history = 0;
            after_run = 1;
        }
    }
    Some(bits.bit_pos())
}
