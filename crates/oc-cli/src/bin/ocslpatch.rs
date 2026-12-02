//! ocslpatch: injects scaling lists into the parameter sets of a HEVC stream.
//!
//! Encoders rarely emit scaling lists, so exercising the decoder's support for
//! them needs a stream that carries them. This tool rewrites the SPS (setting
//! scaling_list_enabled_flag and inserting scaling_list_data()) and, with the
//! `pps` target, the PPS as well. The patched stream decodes differently from
//! the original only in the inverse quantisation, which makes it a direct test
//! of the scaling list implementation.

use std::error::Error as StdError;

use oc_hevc::bitreader::{ebsp_to_rbsp, rbsp_to_ebsp, BitReader};
use oc_hevc::nal::{split_annex_b, NalHeader};
use oc_hevc::param::{Pps, Sps};

type Result<T> = std::result::Result<T, Box<dyn StdError>>;

fn usage() -> ! {
    eprintln!(
        "usage: ocslpatch <input.hevc> <output.hevc> \
         [explicit|default|mixed|noop|const] [sps|pps]"
    );
    std::process::exit(2);
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ocslpatch: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 || args.len() > 5 {
        usage();
    }
    let mode = args.get(3).map(|s| s.as_str()).unwrap_or("explicit");
    let target = args.get(4).map(|s| s.as_str()).unwrap_or("sps");
    if !matches!(mode, "explicit" | "default" | "mixed" | "noop" | "const")
        || !matches!(target, "sps" | "pps")
    {
        usage();
    }
    let data = std::fs::read(&args[1])?;
    let nals = split_annex_b(&data);
    if nals.is_empty() {
        return Err("no Annex-B NAL units (the input must be a .hevc stream)".into());
    }
    let mut out = Vec::with_capacity(data.len() + 2048);
    let mut patched = 0usize;
    for nal in nals {
        let hdr = NalHeader::parse(nal).ok_or("truncated NAL unit")?;
        out.extend_from_slice(&[0, 0, 0, 1]);
        match hdr.nal_unit_type {
            // With a PPS-carried list the SPS must merely enable scaling
            // lists without changing any factor, so that a changed picture
            // proves that the PPS list was the one that took effect.
            33 => {
                let sps_mode = if target == "pps" { "noop" } else { mode };
                out.extend_from_slice(&patch_sps(nal, sps_mode)?);
                patched += 1;
            }
            34 if target == "pps" => {
                out.extend_from_slice(&patch_pps(nal, mode)?);
                patched += 1;
            }
            _ => out.extend_from_slice(nal),
        }
    }
    if patched == 0 {
        return Err("the stream carries no SPS NAL unit".into());
    }
    std::fs::write(&args[2], &out)?;
    eprintln!("patched {} parameter sets", patched);
    Ok(())
}

fn patch_sps(nal: &[u8], mode: &str) -> Result<Vec<u8>> {
    let rbsp = ebsp_to_rbsp(nal);
    let mut r = BitReader::new(&rbsp);
    r.skip(16)?;
    let sps = Sps::parse_body(&mut r)?;
    if sps.scaling_list_enabled {
        return Err("the SPS already carries scaling lists".into());
    }
    // scaling_list_enabled_flag and sps_scaling_list_data_present_flag.
    let new = patch_nal(&rbsp, sps.scaling_list_bit_pos, 2, 1, mode)?;
    verify_sps(&new)?;
    eprintln!("sps {} -> {} bytes, lists {}", nal.len(), new.len(), mode);
    Ok(new)
}

fn patch_pps(nal: &[u8], mode: &str) -> Result<Vec<u8>> {
    let rbsp = ebsp_to_rbsp(nal);
    let mut r = BitReader::new(&rbsp);
    r.skip(16)?;
    let pps = Pps::parse_body(&mut r)?;
    if pps.scaling_list.is_some() {
        return Err("the PPS already carries scaling lists".into());
    }
    // pps_scaling_list_data_present_flag.
    let new = patch_nal(&rbsp, pps.scaling_list_bit_pos, 1, 1, mode)?;
    verify_pps(&new)?;
    eprintln!("pps {} -> {} bytes, lists {}", nal.len(), new.len(), mode);
    Ok(new)
}

/// Re-parses a patched parameter set, so that a splice at the wrong offset
/// fails here instead of producing a stream that decodes wrongly.
fn verify_sps(nal: &[u8]) -> Result<()> {
    let rbsp = ebsp_to_rbsp(nal);
    let mut r = BitReader::new(&rbsp);
    r.skip(16)?;
    let sps = Sps::parse_body(&mut r)?;
    if !sps.scaling_list_enabled {
        return Err("the patched SPS did not take the scaling list".into());
    }
    Ok(())
}

fn verify_pps(nal: &[u8]) -> Result<()> {
    let rbsp = ebsp_to_rbsp(nal);
    let mut r = BitReader::new(&rbsp);
    r.skip(16)?;
    let pps = Pps::parse_body(&mut r)?;
    if pps.scaling_list.is_none() {
        return Err("the patched PPS did not take the scaling list".into());
    }
    Ok(())
}

/// Replaces the flag at `pos` with a run of `write_flags` ones (all set) plus
/// the scaling list data, then copies the rest of the parameter set.
///
/// `skip` counts the bits that the original stream used up to the point where
/// the copy resumes: the original SPS stores a single `scaling_list_enabled_flag`
/// while the patched one stores that flag plus the data present flag, so the
/// bytes after the splice start one bit later in the output than in the input.
fn patch_nal(rbsp: &[u8], pos: usize, write_flags: usize, skip: usize, mode: &str) -> Result<Vec<u8>> {
    let last = *rbsp.last().ok_or("empty parameter set")?;
    if last == 0 {
        return Err("the parameter set has no rbsp_stop_one_bit".into());
    }
    let stop = (rbsp.len() - 1) * 8 + (7 - last.trailing_zeros() as usize);
    if stop <= pos {
        return Err("the parameter set ends before the flag".into());
    }
    if pos + skip > stop {
        return Err("the parameter set ends inside the flag".into());
    }

    let mut w = BitWriter::new();
    for i in 0..pos {
        w.bit(bit_at(rbsp, i));
    }
    for _ in 0..write_flags {
        w.bit(true);
    }
    write_scaling_lists(&mut w, mode);
    for i in pos + skip..stop {
        w.bit(bit_at(rbsp, i));
    }
    w.bit(true); // rbsp_stop_one_bit
    while w.bits.len() % 8 != 0 {
        w.bit(false);
    }
    Ok(rbsp_to_ebsp(&w.into_bytes()))
}

fn bit_at(data: &[u8], pos: usize) -> bool {
    (data[pos / 8] >> (7 - pos % 8)) & 1 == 1
}

/// Writes scaling_list_data() as defined by clause 7.3.4.
fn write_scaling_lists(w: &mut BitWriter, mode: &str) {
    for size_id in 0..4u32 {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0u32;
        while matrix_id < 6 {
            let explicit = match mode {
                "default" => false,
                // Everything flat: the decoded pictures must not change.
                "noop" => true,
                // A constant per matrix removes the scan order from the
                // test, which isolates the matrix selection and the DC.
                "const" => true,
                // Only the 4x4 and 8x8 intra lists are coded, so that the
                // rest has to come from prediction chains.
                "mixed" => size_id == 0 || (size_id == 1 && matrix_id < 3),
                _ => true,
            };
            if explicit {
                w.bit(true);
                let coef_num = if size_id == 0 { 16 } else { 64 };
                let mut next = if size_id > 1 {
                    let dc = dc_value(size_id, matrix_id, mode);
                    w.se(dc - 8);
                    dc
                } else {
                    8
                };
                for i in 0..coef_num {
                    let want = coef_value(size_id, matrix_id, i, mode);
                    let mut delta = (want - next).rem_euclid(256);
                    if delta > 127 {
                        delta -= 256;
                    }
                    w.se(delta);
                    next = (next + delta).rem_euclid(256);
                }
            } else {
                w.bit(false);
                // Predict from an earlier matrix to exercise the chain and
                // the DC propagation, otherwise fall back to the defaults.
                let delta = match (mode, size_id, matrix_id) {
                    ("mixed", 3, 3) => 1,
                    ("mixed", 2, 3) => 3,
                    _ => 0,
                };
                w.ue(delta);
            }
            matrix_id += step;
        }
    }
}

/// A strongly non-flat factor so that a wrong matrix cannot pass as rounding.
/// The noop mode instead writes the neutral factor and the const mode writes
/// one constant per matrix.
fn coef_value(size_id: u32, matrix_id: u32, i: usize, mode: &str) -> i32 {
    if mode == "noop" {
        return 16;
    }
    if mode == "const" {
        return 40 + 10 * size_id as i32 + matrix_id as i32;
    }
    let base = 26 + 3 * matrix_id as i32 + 2 * size_id as i32;
    (base + ((i as i32 * 11 + 7 * matrix_id as i32) % 17)).clamp(1, 255)
}

fn dc_value(size_id: u32, matrix_id: u32, mode: &str) -> i32 {
    if mode == "noop" || mode == "const" {
        return coef_value(size_id, matrix_id, 0, mode);
    }
    (22 + 2 * matrix_id as i32 + 3 * size_id as i32).clamp(1, 255)
}

struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    fn new() -> Self {
        Self { bits: Vec::new() }
    }

    fn bit(&mut self, value: bool) {
        self.bits.push(value);
    }

    fn u(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.bits.push((value >> i) & 1 == 1);
        }
    }

    fn ue(&mut self, value: u32) {
        let v = value + 1;
        let len = 32 - v.leading_zeros();
        for _ in 0..len - 1 {
            self.bits.push(false);
        }
        self.u(v, len);
    }

    fn se(&mut self, value: i32) {
        let code = if value > 0 {
            (2 * value - 1) as u32
        } else {
            (-2 * value) as u32
        };
        self.ue(code);
    }

    fn into_bytes(self) -> Vec<u8> {
        let mut out = vec![0u8; self.bits.len().div_ceil(8)];
        for (i, bit) in self.bits.iter().enumerate() {
            if *bit {
                out[i / 8] |= 0x80 >> (i % 8);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oc_hevc::param::ScalingList;

    /// Every mode must write exactly the bits that the decoder's parser reads,
    /// otherwise the parameter set fields that follow the lists all shift.
    #[test]
    fn written_scaling_lists_round_trip() {
        for mode in ["noop", "const", "explicit", "default", "mixed"] {
            let mut w = BitWriter::new();
            write_scaling_lists(&mut w, mode);
            let written = w.bits.len();
            let bytes = w.into_bytes();
            let mut r = BitReader::new(&bytes);
            let list = ScalingList::parse(&mut r).expect("the lists must parse");
            assert_eq!(
                r.bit_pos(),
                written,
                "{mode}: the parser consumed {} of {written} written bits",
                r.bit_pos()
            );
            for size_id in 0..4 {
                for matrix_id in 0..6 {
                    if size_id == 3 && matrix_id != 0 && matrix_id != 3 {
                        continue;
                    }
                    let matrix = list.matrix(size_id, matrix_id);
                    assert!(!matrix.is_empty());
                    assert!(matrix[0] >= 1);
                }
            }
        }
    }
}