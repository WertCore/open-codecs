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
    rows: usize,
}

// SAFETY: access goes through `writer` and `row`, whose callers rule out that
// a cell is written while anyone else uses it.
unsafe impl<T: Send> Sync for Grid<T> {}

impl<T: Copy + Default> Grid<T> {
    pub fn new(cols: usize, rows: usize) -> Self {
        let cells = (0..cols * rows)
            .map(|_| UnsafeCell::new(T::default()))
            .collect();
        Grid { cells, cols, rows }
    }

    /// Sets the size and clears every cell, reusing the memory if it fits.
    pub fn reset(&mut self, cols: usize, rows: usize) {
        if self.cells.len() == cols * rows {
            self.cells
                .iter_mut()
                .for_each(|c| *c.get_mut() = T::default());
            self.cols = cols;
            self.rows = rows;
        } else {
            *self = Self::new(cols, rows);
        }
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn rows(&self) -> usize {
        self.rows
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
            run(unsafe { self.grid.row_mut(row, col..end) }, value);
        }
    }

    /// Up to `w` cells of a row, cut like in [`Writer::fill`].
    #[inline]
    pub fn row(&mut self, col: usize, row: usize, w: usize) -> &mut [T] {
        let end = (col + w).min(self.cols.end);
        if col < self.cols.start || col >= end || row >= self.grid.rows() {
            return &mut [];
        }
        // SAFETY: as in `fill`.
        unsafe { self.grid.row_mut(row, col..end) }
    }

    /// Sets the cells of a column from `row` down.
    #[inline]
    pub fn column(&mut self, col: usize, row: usize, values: impl Iterator<Item = T>) {
        if !self.cols.contains(&col) || row >= self.grid.rows() {
            return;
        }
        let cells = &self.grid.cells[row * self.grid.cols + col..];
        for (cell, value) in cells.iter().step_by(self.grid.cols).zip(values) {
            // SAFETY: as in `fill`.
            unsafe { *cell.get() = value };
        }
    }
}

/// Fills a run of cells. Most are short, and a store or two that may overlap
/// cost less than a call.
#[inline(always)]
pub fn run<T: Copy>(cells: &mut [T], value: T) {
    #[inline(always)]
    fn ends<T: Copy, const N: usize>(cells: &mut [T], value: T) {
        let len = cells.len();
        cells[..N].copy_from_slice(&[value; N]);
        cells[len - N..].copy_from_slice(&[value; N]);
    }
    match cells.len() {
        0 => {}
        1 => cells[0] = value,
        2 | 3 => ends::<T, 2>(cells, value),
        4..=7 => ends::<T, 4>(cells, value),
        8..=15 => ends::<T, 8>(cells, value),
        16..=32 => ends::<T, 16>(cells, value),
        _ => cells.fill(value),
    }
}
