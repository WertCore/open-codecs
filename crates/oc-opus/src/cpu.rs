/// A function that is compiled once for every CPU and once for those with AVX2,
/// which is taken where it runs on one. Both calculate the same. On ARM, NEON is
/// there for all code of 64 bits.
macro_rules! per_cpu {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $body:block) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($arg: $ty),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn any($($arg: $ty),*) $body

            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn wide($($arg: $ty),*) {
                    any($($arg),*)
                }
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU has AVX2.
                    unsafe { wide($($arg),*) };
                    return;
                }
            }
            any($($arg),*)
        }
    };
}
