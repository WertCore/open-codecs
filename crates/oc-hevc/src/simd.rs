//! Loops that compilers vectorise, built for more than one instruction set.

/// Compiles a function a second time with AVX2 enabled, and picks the version
/// for the CPU at run time. The source is the same, so there is no separate
/// algorithm to keep correct. `$body` has to be `#[inline(always)]`.
macro_rules! with_avx2 {
    ($(#[$meta:meta])* pub fn $name:ident / $body:ident / $avx2:ident ($($arg:ident: $ty:ty),* $(,)?)) => {
        $(#[$meta])*
        #[allow(clippy::too_many_arguments)]
        pub fn $name($($arg: $ty),*) {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU has the feature.
                return unsafe { $avx2($($arg),*) };
            }
            $body($($arg),*)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $avx2($($arg: $ty),*) {
            $body($($arg),*)
        }
    };
}

pub(crate) use with_avx2;
