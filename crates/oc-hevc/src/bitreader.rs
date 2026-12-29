//! RBSP bit reading for parameter sets and slice headers: the shared reader,
//! plus the entry point mapping only HEVC needs.

pub use oc_bitstream::rbsp::{ebsp_to_rbsp, rbsp_to_ebsp};
pub use oc_bitstream::BitReader;

/// Maps every byte position of an EBSP payload to the RBSP position it ends
/// up at, plus one extra entry for the end of the data. Needed to translate
/// entry point offsets, which the standard counts in EBSP bytes (7.3.6.1).
pub fn ebsp_map(data: &[u8]) -> Vec<usize> {
    let mut map = Vec::with_capacity(data.len() + 1);
    let mut out = 0usize;
    let mut zeros = 0usize;
    for &byte in data {
        map.push(out);
        if zeros >= 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        if byte == 0 {
            zeros += 1;
        } else {
            zeros = 0;
        }
        out += 1;
    }
    map.push(out);
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_follows_the_removed_bytes() {
        let ebsp = [0x00u8, 0x00, 0x03, 0x01, 0x00, 0x00, 0x03, 0x00];
        let map = ebsp_map(&ebsp);
        assert_eq!(map, vec![0, 1, 2, 2, 3, 4, 5, 5, 6]);
        assert_eq!(map[ebsp.len()], ebsp_to_rbsp(&ebsp).len());
    }
}
