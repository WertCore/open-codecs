//! Methods that are compiled twice on x86_64. Whole macroblocks are parsed or
//! reconstructed in one of them, so that everything inlined into it can use
//! the newer instructions, and the CPU is asked about them only once.

/// Defines the method `$name`, which calls `$body` compiled for AVX2 and the
/// bit instructions where they are there, and for any CPU otherwise. The body
/// has to be `#[inline(always)]`, and takes as its first generic parameter
/// which of the two it is in.
macro_rules! versions {
    ($(#[$meta:meta])* $vis:vis fn $name:ident / $body:ident (&mut $self:ident $(, $arg:ident: $ty:ty)*) $(-> $ret:ty)?) => {
        $(#[$meta])*
        #[inline]
        $vis fn $name(&mut $self $(, $arg: $ty)*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if crate::avx2::available() {
                /// # Safety
                /// The CPU has the features.
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
                unsafe fn with_avx2(it: &mut SliceDecoder<'_> $(, $arg: $ty)*) $(-> $ret)? {
                    it.$body::<true>($($arg),*)
                }
                // SAFETY: `available` says so.
                return unsafe { with_avx2($self $(, $arg)*) };
            }
            $self.$body::<false>($($arg),*)
        }
    };
}
pub(crate) use versions;
