//! What x86_64 CPUs of the last decade can do beyond SSE2, which is all the
//! target promises: AVX2, and the bit instructions that came with it
//! (x86-64-v3 has both). Without them the kernels next to the scalar code
//! run instead.

// Newer versions of Rust take intrinsics as safe here, but not the oldest one
// these crates support.
#![allow(unused_unsafe)]

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

pub(crate) mod deblock;
pub(crate) mod inter;

const UNKNOWN: u8 = 0;
const BASELINE: u8 = 1;
const AVX2: u8 = 2;

static LEVEL: AtomicU8 = AtomicU8::new(UNKNOWN);

/// Whether the CPU has AVX2, BMI1, BMI2 and LZCNT. This is asked for every
/// block, so it is a load and a comparison.
#[inline(always)]
pub fn available() -> bool {
    match LEVEL.load(Relaxed) {
        UNKNOWN => detect(),
        level => level == AVX2,
    }
}

#[cold]
#[inline(never)]
fn detect() -> bool {
    let all = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt");
    let found = if all { AVX2 } else { BASELINE };
    // Unless another thread was first, and maybe chose to go on without.
    let level = LEVEL.compare_exchange(UNKNOWN, found, Relaxed, Relaxed);
    level.map_or_else(|level| level, |_| found) == AVX2
}

/// Go on without AVX2, to compare the two. Pictures that are being decoded may
/// still finish with it.
pub fn disable() {
    LEVEL.store(BASELINE, Relaxed);
}

/// Whether a test can run the kernels for `what`. If it cannot, it says so
/// even when the output of passing tests is not shown.
#[cfg(test)]
pub fn tested(what: &str) -> bool {
    use std::io::Write;
    let there = available();
    if !there {
        let _ = writeln!(std::io::stderr(), "SKIPPED: AVX2 {what}, no such CPU");
    }
    there
}
