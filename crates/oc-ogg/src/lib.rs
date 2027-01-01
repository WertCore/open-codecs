//! `oc-ogg`: the Ogg container (RFC 3533).
//!
//! [`Reader`] gives the packets of a file one by one, whatever codec they are
//! of, and never holds more than one page and the packets that are not complete.
//! It follows several logical streams at once, chained or interleaved, and finds
//! the next page after damage. [`Page`] is a single page of a byte slice.

mod crc;
mod page;
mod reader;
mod seek;

pub use page::{Page, PageError};
pub use reader::{last_granule, Packet, Reader};
pub use seek::seek;

/// The largest page: a header, 255 segments and 255 bytes in each (section 6).
pub const LARGEST_PAGE: usize = 27 + 255 + 255 * 255;

/// Whether a file starts like an Ogg file.
pub fn is_ogg(data: &[u8]) -> bool {
    data.starts_with(b"OggS")
}
