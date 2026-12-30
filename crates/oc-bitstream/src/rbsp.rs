//! Emulation prevention (7.4.1 of H.264, 7.4.2 of H.265 and H.266).

/// Removes emulation prevention bytes: every `00 00 03` loses its `03`.
pub fn ebsp_to_rbsp(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut copied = 0;
    let mut i = 2;
    while i < data.len() {
        // As in the start code scan, only a byte of 0 or 3 can still be
        // part of the pattern, so anything else moves it by three.
        match data[i] {
            0 => i += 1,
            3 if data[i - 1] == 0 && data[i - 2] == 0 => {
                out.extend_from_slice(&data[copied..i]);
                copied = i + 1;
                // The dropped byte breaks the run of zeros.
                i += 3;
            }
            _ => i += 3,
        }
    }
    out.extend_from_slice(&data[copied..]);
    out
}

/// Inserts emulation prevention bytes, so that no `00 00` is followed by a
/// byte of 3 or less.
pub fn rbsp_to_ebsp(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 8);
    let mut zeros = 0;
    for &byte in data {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte-at-a-time process the codecs used before sharing this.
    fn reference(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut zeros = 0;
        for &byte in data {
            if zeros >= 2 && byte == 3 {
                zeros = 0;
                continue;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            out.push(byte);
        }
        out
    }

    #[test]
    fn removal_matches_the_definition_on_every_short_string() {
        const BYTES: [u8; 4] = [0, 1, 3, 0x80];
        for len in 0..=9u32 {
            for code in 0..4u32.pow(len) {
                let data: Vec<u8> = (0..len)
                    .map(|k| BYTES[(code >> (2 * k) & 3) as usize])
                    .collect();
                assert_eq!(ebsp_to_rbsp(&data), reference(&data), "{data:?}");
                let ebsp = rbsp_to_ebsp(&data);
                assert_eq!(ebsp_to_rbsp(&ebsp), data);
                assert!(!ebsp.windows(3).any(|w| w[0] == 0 && w[1] == 0 && w[2] < 3));
            }
        }
    }
}
