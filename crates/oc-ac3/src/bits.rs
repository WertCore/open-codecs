/// Reads the bits of a frame. Past its end there are zeros, and whoever reads
/// has to ask now and then whether that happened.
#[derive(Clone)]
pub struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, at: 0 }
    }

    #[cfg(test)]
    pub fn position(&self) -> usize {
        self.at
    }

    pub fn is_past_end(&self) -> bool {
        self.at > 8 * self.data.len()
    }

    #[inline(always)]
    fn ahead(&self) -> u64 {
        let byte = self.at >> 3;
        let word = match self.data.get(byte..byte + 8) {
            Some(bytes) => u64::from_be_bytes(bytes.try_into().unwrap()),
            None => self.last(byte),
        };
        word << (self.at & 7)
    }

    #[cold]
    fn last(&self, byte: usize) -> u64 {
        let mut word = [0; 8];
        let rest = self.data.get(byte..).unwrap_or_default();
        word[..rest.len()].copy_from_slice(rest);
        u64::from_be_bytes(word)
    }

    /// The next `count` bits, 0 to 32.
    #[inline(always)]
    pub fn read(&mut self, count: u32) -> u32 {
        let value = self.ahead() >> 1 >> (63 - count);
        self.at += count as usize;
        value as u32
    }

    /// The next `count` bits, 1 to 32, as two's complement.
    #[inline(always)]
    pub fn signed(&mut self, count: u32) -> i32 {
        let value = self.ahead() as i64 >> (64 - count);
        self.at += count as usize;
        value as i32
    }

    /// The next `count` bits, 0 to 32, as two's complement after a change of the first
    /// ones. Without any bits it is 0 or -1.
    #[inline(always)]
    pub fn signed_or_none(&mut self, count: u32, change: u64) -> i32 {
        let value = (self.ahead() ^ change) as i64 >> 1 >> (63 - count);
        self.at += count as usize;
        value as i32
    }

    #[inline(always)]
    pub fn flag(&mut self) -> bool {
        self.read(1) != 0
    }

    pub fn skip(&mut self, count: usize) {
        self.at += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_across_bytes_and_zeros_after_the_end() {
        let mut bits = Bits::new(&[0x0b, 0x77, 0xa5, 0xff]);
        assert_eq!(bits.read(4), 0);
        assert_eq!(bits.read(0), 0);
        assert_eq!(bits.read(12), 0xb77);
        assert_eq!(bits.signed(4), -6);
        assert!(!bits.flag());
        assert_eq!(bits.read(11), 0x5ff);
        assert!(!bits.is_past_end());
        assert_eq!(bits.read(32), 0);
        assert!(bits.is_past_end());
        bits.skip(1000);
        assert_eq!(bits.read(9), 0);
    }
}
