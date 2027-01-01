//! Entropy-coded data: the byte stuffing of T.81 B.1.1.5 and the bit reader
//! the procedures of Annex F read with.
//!
//! A segment is prepared once, before any block is decoded: the stuffing
//! (the zero after every `FF`) is removed and the restart markers are taken
//! out and remembered with their places. The bit reader then sees plain
//! bytes and the decoder finds a restart marker by position, as T.81 D.2.2
//! describes the resynchronisation: byte align, then expect `RSTn`.

/// An entropy-coded segment, ready to read.
#[derive(Clone, Debug, Default)]
pub(crate) struct Segment {
    /// The bytes with the stuffing removed.
    pub bytes: Vec<u8>,
    /// Every restart marker, in order: its byte-aligned bit position in
    /// [`Segment::bytes`] and its number `n`.
    pub restarts: Vec<(usize, u8)>,
    /// Where the segment ended in the frame: the marker that follows it, or
    /// the end of the data.
    pub end: usize,
}

impl Segment {
    /// Prepares the segment that starts at `start` in `data`, reusing the
    /// buffers. A segment ends at the first marker that is not a restart
    /// marker; `FF` at the very end of the data ends it too. Any marker may
    /// have fill bytes of `FF` before it (T.81 B.1.1.2). In JPEG-LS
    /// (`bit_stuffing`) a byte below `80` after an `FF` is no marker, and both
    /// stay as they are.
    pub fn read(&mut self, data: &[u8], start: usize, bit_stuffing: bool) {
        self.bytes.clear();
        self.restarts.clear();
        let mut i = start;
        while i < data.len() {
            match data[i..].iter().position(|&byte| byte == 0xFF) {
                None => {
                    self.bytes.extend_from_slice(&data[i..]);
                    i = data.len();
                    break;
                }
                Some(run) => {
                    self.bytes.extend_from_slice(&data[i..i + run]);
                    i += run;
                }
            }
            let fill = data[i + 1..].iter().take_while(|&&byte| byte == 0xFF).count();
            let next = i + 1 + fill;
            match data.get(next) {
                Some(&byte @ 0x00..=0x7F) if bit_stuffing && fill == 0 => {
                    self.bytes.extend([0xFF, byte]);
                    i = next + 1;
                }
                Some(0x00) => {
                    self.bytes.push(0xFF);
                    i = next + 1;
                }
                Some(marker @ 0xD0..=0xD7) => {
                    self.restarts.push((self.bytes.len() * 8, marker & 7));
                    i = next + 1;
                }
                _ => break,
            }
        }
        self.end = i;
    }
}

/// Reads bits, most significant first (T.81 F.2.2). What lies beyond the end of
/// the data reads as zero; the position tells when that happened.
#[derive(Clone, Copy)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// The bytes from here on are not in `held` yet.
    next: usize,
    /// The next bits, from the top bit down. Below the first `count` there can
    /// be some of those that come after them.
    held: u64,
    count: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> BitReader<'a> {
        BitReader { data, next: 0, held: 0, count: 0 }
    }

    /// Bits taken so far.
    pub fn position(&self) -> usize {
        self.next * 8 - self.count as usize
    }

    pub fn set_position(&mut self, pos: usize) {
        *self = BitReader { next: pos / 8, ..BitReader::new(self.data) };
        self.fill();
        self.skip((pos % 8) as u32);
    }

    /// Makes `held` have 32 bits at least.
    #[inline(always)]
    fn fill(&mut self) {
        if self.count >= 32 {
            return;
        }
        let word = match self.data.get(self.next..self.next + 8) {
            Some(bytes) => u64::from_be_bytes(bytes.try_into().expect("eight bytes")),
            None => self.last_bytes(),
        };
        self.held |= word >> self.count;
        let bytes = (63 - self.count) / 8;
        self.next += bytes as usize;
        self.count += 8 * bytes;
    }

    /// The next eight bytes where there are fewer.
    #[cold]
    fn last_bytes(&self) -> u64 {
        let mut window = [0; 8];
        let left = self.data.get(self.next..).unwrap_or_default();
        window[..left.len()].copy_from_slice(left);
        u64::from_be_bytes(window)
    }

    /// The next 32 bits, from the top bit down, and some or none below.
    #[inline(always)]
    pub fn ahead(&mut self) -> u64 {
        self.fill();
        self.held
    }

    /// The next `n` bits, 1 to 32, without taking them.
    #[inline(always)]
    pub fn peek(&mut self, n: u32) -> u32 {
        (self.ahead() >> (64 - n)) as u32
    }

    /// Takes `n` bits, no more than were there to see.
    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        debug_assert!(n <= 32 && n <= self.count);
        self.held <<= n;
        self.count -= n;
    }

    /// Takes the next `n` bits, 1 to 32.
    #[inline(always)]
    pub fn receive(&mut self, n: u32) -> u32 {
        let bits = self.peek(n);
        self.skip(n);
        bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_takes_stuffing_out_and_remembers_restarts() {
        // data, FF 00, data, RST3, data, FF D9
        let data = [0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD3, 0x56, 0xFF, 0xD9, 0x99];
        let mut segment = Segment::default();
        segment.read(&data, 0, false);
        assert_eq!(segment.bytes, [0x12, 0xFF, 0x34, 0x56]);
        assert_eq!(segment.restarts, [(24, 3)]);
        assert_eq!(segment.end, 7);
    }

    #[test]
    fn segment_ends_at_the_data_end_when_no_marker_follows() {
        let mut segment = Segment::default();
        segment.read(&[0x11, 0x22], 0, false);
        assert_eq!((segment.bytes.as_slice(), segment.end), (&[0x11, 0x22][..], 2));
        // A lone FF at the end is the start of a marker that is not there.
        segment.read(&[0x11, 0xFF], 0, false);
        assert_eq!((segment.bytes.as_slice(), segment.end), (&[0x11][..], 1));
    }

    #[test]
    fn a_stuffed_ff_byte_is_data() {
        let mut segment = Segment::default();
        segment.read(&[0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0x7F], 0, false);
        assert_eq!(segment.bytes, [0xFF, 0xFF, 0xFF, 0x7F]);
        assert_eq!(segment.end, 7);
    }

    #[test]
    fn bits_come_most_significant_first_and_zeros_follow_the_end() {
        // 0001 0011 0100 ...
        let data = [0b0001_0011, 0b0100_0000];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.receive(3), 0b000);
        assert_eq!(reader.peek(5), 0b10011);
        assert_eq!(reader.position(), 3);
        assert_eq!(reader.receive(5), 0b10011);
        assert_eq!(reader.receive(10), 0b0100_0000_00);
        assert_eq!(reader.position(), 18);
        assert_eq!(reader.peek(25), 0);
    }

    #[test]
    fn a_25_bit_peek_crosses_four_bytes_correctly() {
        // All ones: a peek from bit 0 and one from bit 7 both see 25 ones;
        // from the last bit it sees that one and then the zeros past the end.
        let data = [0xFF; 8];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.peek(25), (1 << 25) - 1);
        reader.set_position(7);
        assert_eq!(reader.peek(25), (1 << 25) - 1);
        reader.set_position(63);
        assert_eq!(reader.peek(25), 1 << 24);
    }
}
