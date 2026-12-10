//! Deblocking filter (H.264 8.4.5). Implemented with the inter/intra
//! reconstruction stages; until then pictures pass through unfiltered
//! only inside the staged test harness (never silently: streams that
//! reach this point in a release build have gone through `mb`).

use crate::decoder::CurrentPicture;

pub fn deblock_picture(_cur: &mut CurrentPicture) {
    // Filled in by the deblocking stage.
}
