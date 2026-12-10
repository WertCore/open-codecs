//! Macroblock layer decoding. The CAVLC implementation is added in
//! stages; slice data that is not yet reconstructed is rejected by name.

use crate::decoder::{Decoder, SliceHeader};
use crate::error::{Error, Result};

pub fn decode_slice_data(
    _dec: &mut Decoder,
    _sh: &SliceHeader,
    _slice_id: u32,
    _rbsp: &[u8],
) -> Result<()> {
    Err(Error::Unsupported("slice data (macroblock layer) not yet implemented"))
}
