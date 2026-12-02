//! Development diagnostics, compiled out of release builds.
//!
//! Every tracing hook in the decoder is behind this module.  With the
//! `debug-traces` cargo feature disabled (the default) each helper is an
//! inline `false`/`None`, so the optimiser removes the surrounding branch and
//! the hot loops stay free of environment lookups and formatting.

#[cfg(feature = "debug-traces")]
mod imp {
    /// True when the named environment variable is set.
    pub fn enabled(name: &str) -> bool {
        std::env::var_os(name).is_some()
    }

    /// Coordinates selected by `OC_WATCH=x,y`, if that variable is set.
    pub fn watch_target() -> Option<(usize, usize)> {
        let value = std::env::var("OC_WATCH").ok()?;
        let (x, y) = value.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    }
}

#[cfg(not(feature = "debug-traces"))]
mod imp {
    #[inline(always)]
    pub fn enabled(_name: &str) -> bool {
        false
    }

    #[inline(always)]
    pub fn watch_target() -> Option<(usize, usize)> {
        None
    }
}

pub use imp::{enabled, watch_target};
