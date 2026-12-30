//! Rectangles of samples whose bounds are checked once, instead of at every
//! access: the kernels go over them in groups of columns, where a check for
//! each group costs as much as some of the arithmetic.

use std::marker::PhantomData;

/// Rows of values, with the bounds of all of them checked at once.
#[derive(Clone, Copy)]
pub struct View<'a, T> {
    start: *const T,
    stride: usize,
    pub w: usize,
    pub h: usize,
    values: PhantomData<&'a [T]>,
}

impl<'a, T> View<'a, T> {
    #[inline(always)]
    pub fn new(values: &'a [T], stride: usize, w: usize, h: usize) -> Self {
        assert!(h > 0 && (h - 1) * stride + w <= values.len());
        View {
            start: values.as_ptr(),
            stride,
            w,
            h,
            values: PhantomData,
        }
    }

    /// `N` values of row `y` from `x` on.
    ///
    /// # Safety
    /// They have to be inside of the view.
    #[inline(always)]
    pub unsafe fn at<const N: usize>(&self, y: usize, x: usize) -> &'a [T; N] {
        debug_assert!(y < self.h && x + N <= self.w);
        // SAFETY: `new` checked the last row, and the others come before it.
        unsafe { &*self.start.add(y * self.stride + x).cast() }
    }
}

/// [`View`] for writing.
pub struct ViewMut<'a, T> {
    start: *mut T,
    stride: usize,
    pub w: usize,
    pub h: usize,
    values: PhantomData<&'a mut [T]>,
}

impl<'a, T> ViewMut<'a, T> {
    #[inline(always)]
    pub fn new(values: &'a mut [T], stride: usize, w: usize, h: usize) -> Self {
        assert!(h > 0 && (h - 1) * stride + w <= values.len());
        ViewMut {
            start: values.as_mut_ptr(),
            stride,
            w,
            h,
            values: PhantomData,
        }
    }

    /// As for [`View::at`].
    ///
    /// # Safety
    /// The values have to be inside of the view.
    #[inline(always)]
    pub unsafe fn at<const N: usize>(&mut self, y: usize, x: usize) -> &mut [T; N] {
        debug_assert!(y < self.h && x + N <= self.w);
        // SAFETY: as above, and `&mut self` rules out a second reference.
        unsafe { &mut *self.start.add(y * self.stride + x).cast() }
    }

    /// `N` values to read.
    ///
    /// # Safety
    /// As for [`ViewMut::at`].
    #[inline(always)]
    pub unsafe fn get<const N: usize>(&self, y: usize, x: usize) -> &[T; N] {
        debug_assert!(y < self.h && x + N <= self.w);
        // SAFETY: as above, and `&self` rules out writing.
        unsafe { &*self.start.add(y * self.stride + x).cast() }
    }
}
