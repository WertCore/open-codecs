//! The units in the samples of H.264 and HEVC videos in MP4 files.

/// The units of a sample, each of which has its length in `size` bytes before it.
/// Ends at the first one that is not all there.
pub fn units(mut sample: &[u8], size: usize) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || loop {
        let length = sample.get(..size)?.iter().fold(0usize, |n, &byte| n << 8 | byte as usize);
        let unit = sample.get(size..size.checked_add(length)?)?;
        sample = &sample[size + length..];
        if !unit.is_empty() {
            return Some(unit);
        }
    })
}
