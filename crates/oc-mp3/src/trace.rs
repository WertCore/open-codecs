//! Development diagnostics, compiled out of release builds.
//!
//! Set `OC_MP3_TRACE=<frame index>` in a build with the `debug-traces` feature
//! and every granule of that frame writes its requantised spectrum and its
//! subband samples as raw little-endian `f32` files, named after the frame,
//! granule and channel.  That is the same data a reference decoder can be
//! instrumented to write, which makes a mismatch easy to localise.

#[cfg(feature = "debug-traces")]
mod imp {
    fn target() -> Option<u64> {
        std::env::var("OC_MP3_TRACE").ok()?.trim().parse().ok()
    }

    fn write(frame: u64, name: &str, data: &[f64]) {
        if target() != Some(frame) {
            return;
        }
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for value in data {
            bytes.extend_from_slice(&(*value as f32).to_le_bytes());
        }
        let _ = std::fs::write(format!("{name}_{frame}.f32"), bytes);
    }

    pub fn spectrum(frame: u64, granule: usize, channel: usize, data: &[f64]) {
        write(frame, &format!("spec_g{granule}_c{channel}"), data);
    }

    pub fn subband(frame: u64, granule: usize, channel: usize, data: &[f64]) {
        write(frame, &format!("sub_g{granule}_c{channel}"), data);
    }

    /// Alias-reduced and reordered spectrum, the exact input of the IMDCT.
    pub fn pre_imdct(frame: u64, granule: usize, channel: usize, data: &[f64]) {
        write(frame, &format!("pre_g{granule}_c{channel}"), data);
    }

    pub fn scalefactors(frame: u64, granule: usize, channel: usize, factors: &crate::scalefac::ScaleFactors) {
        if target() != Some(frame) {
            return;
        }
        let mut text = String::new();
        for value in factors.long.iter() {
            text.push_str(&format!("{value} "));
        }
        for band in factors.short.iter() {
            for value in band.iter() {
                text.push_str(&format!("{value} "));
            }
        }
        let _ = std::fs::write(
            format!("scf_g{granule}_c{channel}_{frame}.txt"),
            text,
        );
    }

    /// Record a bit position so a reference decoder's own trace can be lined
    /// up against ours.  `stage` is `before`, `scf` or `huff`.
    pub fn bits(frame: u64, granule: usize, channel: usize, stage: &str, position: usize) {
        if target() != Some(frame) {
            return;
        }
        use std::io::Write;
        let path = format!("bits_{frame}.txt");
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "g{granule} c{channel} {stage} {position}");
        }
    }
}

#[cfg(not(feature = "debug-traces"))]
mod imp {
    #[inline(always)]
    pub fn spectrum(_frame: u64, _granule: usize, _channel: usize, _data: &[f64]) {}

    #[inline(always)]
    pub fn subband(_frame: u64, _granule: usize, _channel: usize, _data: &[f64]) {}

    #[inline(always)]
    pub fn pre_imdct(_frame: u64, _granule: usize, _channel: usize, _data: &[f64]) {}

    #[inline(always)]
    pub fn scalefactors(
        _frame: u64,
        _granule: usize,
        _channel: usize,
        _factors: &crate::scalefac::ScaleFactors,
    ) {
    }

    #[inline(always)]
    pub fn bits(_frame: u64, _granule: usize, _channel: usize, _stage: &str, _position: usize) {}
}

pub use imp::{bits, pre_imdct, scalefactors, spectrum, subband};
