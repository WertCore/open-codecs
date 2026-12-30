//! RBSP bit reading for parameter sets and slice headers: the shared reader,
//! plus the entry point mapping only HEVC needs.

pub use oc_bitstream::rbsp::{ebsp_to_rbsp, rbsp_to_ebsp};
pub use oc_bitstream::BitReader;

/// The RBSP of a NAL unit, and where it differs from the unit itself.
///
/// Entry points count the bytes of the NAL unit (7.4.7.1), so they have to be
/// translated. `removed` holds the positions of the emulation prevention
/// bytes in the NAL unit.
pub struct Rbsp {
    pub data: Vec<u8>,
    removed: Vec<usize>,
}

impl Rbsp {
    pub fn new(nal: &[u8]) -> Rbsp {
        let mut data = Vec::with_capacity(nal.len());
        let mut removed = Vec::new();
        let mut copied = 0;
        let mut i = 2;
        while i < nal.len() {
            // Only a byte of 0 or 3 can still be part of 00 00 03, so any
            // other one moves the search by three.
            match nal[i] {
                0 => i += 1,
                3 if nal[i - 1] == 0 && nal[i - 2] == 0 => {
                    data.extend_from_slice(&nal[copied..i]);
                    removed.push(i);
                    copied = i + 1;
                    i += 3;
                }
                _ => i += 3,
            }
        }
        data.extend_from_slice(&nal[copied..]);
        Rbsp { data, removed }
    }

    /// Position in the NAL unit of the RBSP byte `at`, or of the emulation
    /// prevention byte before it.
    pub fn to_nal(&self, at: usize) -> usize {
        let mut before = 0;
        while before < self.removed.len() && self.removed[before] - before < at {
            before += 1;
        }
        at + before
    }

    /// Position in the RBSP of the byte `at` of the NAL unit.
    pub fn from_nal(&self, at: usize) -> usize {
        at - self.removed.partition_point(|&position| position < at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_translate_across_removed_bytes() {
        let nal = [0x00u8, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x00];
        let rbsp = Rbsp::new(&nal);
        assert_eq!(rbsp.data, ebsp_to_rbsp(&nal));
        // Each byte of the NAL unit, one past the end included.
        let positions: Vec<usize> = (0..=nal.len()).map(|at| rbsp.from_nal(at)).collect();
        assert_eq!(positions, [0, 1, 2, 2, 3, 4, 5, 5, 6]);
        assert_eq!((0..=6).map(|at| rbsp.to_nal(at)).collect::<Vec<_>>(), [0, 1, 2, 4, 5, 6, 8]);
    }

    #[test]
    fn unescaping_matches_the_definition_on_every_short_string() {
        const BYTES: [u8; 4] = [0, 1, 3, 0x80];
        for len in 0..=8u32 {
            for code in 0..4u32.pow(len) {
                let nal: Vec<u8> =
                    (0..len).map(|k| BYTES[(code >> (2 * k) & 3) as usize]).collect();
                assert_eq!(Rbsp::new(&nal).data, ebsp_to_rbsp(&nal), "{nal:?}");
            }
        }
    }
}
