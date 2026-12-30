//! Per-block side information of a frame, written by the tiles and read by
//! the stages after them.
//!
//! Tiles are parsed on different threads, each writing its own cells of the
//! frame-wide arrays, and the scheduler hands rows on only once their writer
//! is done with them. The compiler cannot see either, so the arrays are made
//! of cells and the two ways to get at them are `unsafe`, with that as their
//! condition. What they return is checked like any slice.

use std::cell::UnsafeCell;

/// A two-dimensional array that different threads fill in disjoint parts.
pub struct Grid<T> {
    cells: Box<[UnsafeCell<T>]>,
    cols: usize,
}

// SAFETY: access goes through `writer` and `row`, whose callers rule out that
// a cell is written while anyone else uses it.
unsafe impl<T: Send> Sync for Grid<T> {}

impl<T: Copy + Default> Grid<T> {
    pub fn new(cols: usize, rows: usize) -> Self {
        let cells = (0..cols * rows)
            .map(|_| UnsafeCell::new(T::default()))
            .collect();
        Grid { cells, cols }
    }

    /// Sets the size and clears every cell, reusing the memory if it fits.
    pub fn reset(&mut self, cols: usize, rows: usize) {
        if self.cells.len() == cols * rows {
            self.cells
                .iter_mut()
                .for_each(|c| *c.get_mut() = T::default());
            self.cols = cols;
        } else {
            *self = Self::new(cols, rows);
        }
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn rows(&self) -> usize {
        self.cells.len().checked_div(self.cols).unwrap_or(0)
    }

    /// One row, or the part of it in `cols`.
    ///
    /// # Safety
    /// Nothing may write these cells while the slice lives.
    pub unsafe fn row(&self, row: usize, cols: std::ops::Range<usize>) -> &[T] {
        assert!(cols.end <= self.cols);
        let cells = &self.cells[row * self.cols + cols.start..row * self.cols + cols.end];
        // SAFETY: UnsafeCell<T> has the layout of T, and the caller rules out
        // writers.
        unsafe { std::slice::from_raw_parts(cells.as_ptr().cast(), cells.len()) }
    }

    /// Like `row`, for writing.
    ///
    /// # Safety
    /// Nothing else may read or write these cells while the slice lives.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn row_mut(&self, row: usize, cols: std::ops::Range<usize>) -> &mut [T] {
        assert!(cols.end <= self.cols);
        let cells = &self.cells[row * self.cols + cols.start..row * self.cols + cols.end];
        // SAFETY: as above, and the caller rules out any other access.
        unsafe {
            std::slice::from_raw_parts_mut(UnsafeCell::raw_get(cells.as_ptr()).cast(), cells.len())
        }
    }

    /// Writes one cell.
    ///
    /// # Safety
    /// Nothing else may use the cell at the same time.
    #[inline]
    pub unsafe fn set(&self, col: usize, row: usize, value: T) {
        // SAFETY: passed on to the caller.
        let cell = unsafe { self.row_mut(row, col..col + 1) };
        cell[0] = value;
    }

    /// Write access to the cells in `cols`, for one tile.
    ///
    /// # Safety
    /// Until the writer is gone, nothing else may use a cell that is written
    /// through it.
    pub unsafe fn writer(&self, cols: std::ops::Range<usize>) -> Writer<'_, T> {
        assert!(cols.end <= self.cols);
        Writer { grid: self, cols }
    }
}

/// Write access to some columns of a [`Grid`].
pub struct Writer<'a, T> {
    grid: &'a Grid<T>,
    cols: std::ops::Range<usize>,
}

impl<T: Copy + Default> Writer<'_, T> {
    /// Sets a rectangle, cut to the columns of the writer and the rows of the
    /// grid.
    #[inline]
    pub fn fill(&mut self, col: usize, row: usize, w: usize, h: usize, value: T) {
        let end = (col + w).min(self.cols.end);
        if col < self.cols.start || col >= end {
            return;
        }
        for row in row..(row + h).min(self.grid.rows()) {
            // SAFETY: the creator of the writer gave it these cells, and
            // `&mut self` rules out a second slice from here.
            unsafe { self.grid.row_mut(row, col..end) }.fill(value);
        }
    }

    #[inline]
    pub fn set(&mut self, col: usize, row: usize, value: T) {
        self.fill(col, row, 1, 1, value);
    }
}
