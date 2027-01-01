//! Extension substream header and audio asset descriptors (clause 7.5).

use oc_bitstream::BitReader;

use crate::crc::crc16;
use crate::header::SYNC_SUBSTREAM;
use crate::Error;

/// Coding components of an asset (Table 7-15).
pub mod component {
    pub const CORE: u32 = 0x010;
    pub const XBR: u32 = 0x020;
    pub const XXCH: u32 = 0x040;
    pub const X96: u32 = 0x080;
    pub const LBR: u32 = 0x100;
    pub const XLL: u32 = 0x200;
}

/// Sampling frequencies by index (Tables 7-9 and 8-5).
pub const SAMPLE_RATES: [u32; 16] = [
    8000, 16000, 32000, 64000, 128_000, 22050, 44100, 88200, 176_400, 352_800, 12000, 24000, 48000,
    96000, 192_000, 384_000,
];

/// Channels behind each bit of a speaker activity mask (Table 7-10).
const PAIRS: u32 = 0b1010_1110_0110_0110;

/// Number of channels a speaker activity mask stands for.
pub fn mask_channels(mask: u32) -> usize {
    (mask.count_ones() + (mask & PAIRS).count_ones()) as usize
}

/// The part of the header that stays the same over a stream and is only sent
/// now and then.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StaticFields {
    /// Frame duration in periods of the reference clock.
    pub duration: u32,
    pub clock: u32,
    pub presentations: usize,
    pub assets: usize,
    mix_enabled: bool,
    mix_channels: Vec<usize>,
}

/// One extension substream.
#[derive(Clone, Debug, PartialEq)]
pub struct Substream {
    pub index: u32,
    pub header_size: usize,
    pub size: usize,
    pub fixed: Option<StaticFields>,
    pub assets: Vec<Asset>,
}

/// Lossless data of an asset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XllData {
    pub size: usize,
    /// Set when a lossless frame starts in this substream frame: how many
    /// frames decoding has to wait, and where the frame starts.
    pub start: Option<XllStart>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XllStart {
    pub buffer_kb: u32,
    pub delay: usize,
    pub offset: usize,
}

/// An audio asset descriptor with the place of its data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asset {
    pub index: u32,
    /// Start of the asset data in the substream.
    pub offset: usize,
    pub size: usize,
    /// From this frame or the last one that carried the static fields.
    pub details: Option<AssetDetails>,
    pub coding_mode: u32,
    /// Components in use, as bits of [`component`].
    pub components: u32,
    /// Byte ranges of the fixed-size components in the substream.
    pub core: Option<(usize, usize)>,
    pub xbr: Option<(usize, usize)>,
    pub xxch: Option<(usize, usize)>,
    pub x96: Option<(usize, usize)>,
    pub xll: Option<XllData>,
    pub xll_offset: usize,
    pub stream_id: u32,
}

/// Static metadata of an asset (Table 7-5).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AssetDetails {
    pub kind: Option<u32>,
    pub language: Option<[u8; 3]>,
    pub bits: u32,
    pub sample_rate: u32,
    pub channels: usize,
    pub speaker_feeds: bool,
    pub embedded_stereo: bool,
    pub embedded_six: bool,
    pub speaker_mask: Option<u32>,
}

impl Substream {
    /// Reads the header at the start of `data`. `known` is an earlier frame of
    /// the same substream that had the static fields.
    pub fn read(data: &[u8], known: Option<&Substream>) -> Result<Substream, Error> {
        let mut r = BitReader::new(data);
        if r.u(32)? != SYNC_SUBSTREAM {
            return Err(Error::Malformed("no extension substream sync word"));
        }
        r.skip(8)?;
        let index = r.u(2)?;
        let size_bits = if r.flag()? { (12, 20) } else { (8, 16) };
        let header_size = r.u(size_bits.0)? as usize + 1;
        let size = r.u(size_bits.1)? as usize + 1;
        let size_bits = size_bits.1;
        if header_size > size || header_size < 10 {
            return Err(Error::Malformed("extension substream size"));
        }
        let header = data
            .get(..header_size)
            .ok_or(Error::Malformed("extension substream ends early"))?;
        // The checksum covers everything after the user defined byte.
        if crc16(&header[5..]) != 0 {
            return Err(Error::Malformed("extension substream header checksum"));
        }

        let has_static = r.flag()?;
        let fixed = has_static
            .then(|| StaticFields::read(&mut r, index))
            .transpose()?;
        // Only the mixing setup of earlier frames matters below; the standard
        // sets the counts to one when the fields are absent.
        let (assets, mix) = match &fixed {
            Some(fixed) => (fixed.assets, Some(fixed)),
            None => (1, known.and_then(|known| known.fixed.as_ref())),
        };
        let mut offset = header_size;
        let mut list = Vec::with_capacity(assets);
        for _ in 0..assets {
            let size = r.u(size_bits)? as usize + 1;
            list.push(Asset {
                offset,
                size,
                ..Asset::default()
            });
            offset += size;
        }
        if offset > size {
            return Err(Error::Malformed("asset sizes exceed the substream"));
        }
        for (index, asset) in list.iter_mut().enumerate() {
            if let Some(earlier) = known.and_then(|known| known.assets.get(index)) {
                asset.details.clone_from(&earlier.details);
            }
            let start = r.bit_pos();
            let bytes = asset.read(&mut r, has_static, mix, size_bits)?;
            let end = start + bytes * 8;
            if end < r.bit_pos() || end > header_size * 8 {
                return Err(Error::Malformed("asset descriptor size"));
            }
            r.set_bit_pos(end);
        }
        Ok(Substream {
            index,
            header_size,
            size,
            fixed,
            assets: list,
        })
    }
}

impl StaticFields {
    fn read(r: &mut BitReader, index: u32) -> Result<StaticFields, Error> {
        let clock = r.u(2)?;
        let duration = 512 * (r.u(3)? + 1);
        if r.flag()? {
            r.skip(36)?;
        }
        let presentations = r.u(3)? as usize + 1;
        let assets = r.u(3)? as usize + 1;
        let mut active = Vec::with_capacity(presentations);
        for _ in 0..presentations {
            active.push(r.u(index + 1)?);
        }
        for mask in active {
            r.skip(8 * mask.count_ones())?;
        }
        let mix_enabled = r.flag()?;
        let mut mix_channels = Vec::new();
        if mix_enabled {
            r.skip(2)?;
            let bits = (r.u(2)? + 1) << 2;
            for _ in 0..r.u(2)? + 1 {
                mix_channels.push(mask_channels(r.u(bits)?));
            }
        }
        Ok(StaticFields {
            duration,
            clock,
            presentations,
            assets,
            mix_enabled,
            mix_channels,
        })
    }

    /// Reference clock frequency in Hz (Table 7-3).
    pub fn clock_rate(&self) -> Option<u32> {
        [Some(32000), Some(44100), Some(48000), None][self.clock as usize]
    }
}

impl Asset {
    /// Reads one descriptor and returns its size in bytes.
    fn read(
        &mut self,
        r: &mut BitReader,
        has_static: bool,
        mix: Option<&StaticFields>,
        size_bits: u32,
    ) -> Result<usize, Error> {
        let bytes = r.u(9)? as usize + 1;
        self.index = r.u(3)?;
        if has_static {
            self.details = Some(AssetDetails::read(r)?);
        }
        let details = self.details.clone().unwrap_or_default();

        let has_range = r.flag()?;
        if has_range {
            r.skip(8)?;
        }
        if r.flag()? {
            r.skip(5)?;
        }
        if has_range && details.embedded_stereo {
            r.skip(8)?;
        }
        let mix = mix.filter(|mix| mix.mix_enabled);
        let has_mix = mix.is_some() && r.flag()?;
        if let (true, Some(mix)) = (has_mix, mix) {
            read_mix(r, mix, &details)?;
        }

        self.coding_mode = r.u(2)?;
        let mut offset = self.offset;
        let mut place = |size: usize| {
            let range = (offset, offset + size);
            offset += size;
            range
        };
        match self.coding_mode {
            0 => {
                self.components = r.u(12)?;
                if self.components & component::CORE != 0 {
                    self.core = Some(place(r.u(14)? as usize + 1));
                    if r.flag()? {
                        r.skip(2)?;
                    }
                }
                if self.components & component::XBR != 0 {
                    self.xbr = Some(place(r.u(14)? as usize + 1));
                }
                if self.components & component::XXCH != 0 {
                    self.xxch = Some(place(r.u(14)? as usize + 1));
                }
                if self.components & component::X96 != 0 {
                    self.x96 = Some(place(r.u(12)? as usize + 1));
                }
                if self.components & component::LBR != 0 {
                    place(r.u(14)? as usize + 1);
                    if r.flag()? {
                        r.skip(2)?;
                    }
                }
                if self.components & component::XLL != 0 {
                    let xll = XllData::read(r, size_bits)?;
                    self.xll_offset = place(xll.size).0;
                    self.xll = Some(xll);
                }
                for reserved in [0x400, 0x800] {
                    if self.components & reserved != 0 {
                        r.skip(16)?;
                    }
                }
            }
            1 => {
                self.components = component::XLL;
                let xll = XllData::read(r, size_bits)?;
                self.xll_offset = place(xll.size).0;
                self.xll = Some(xll);
            }
            2 => {
                self.components = component::LBR;
                place(r.u(14)? as usize + 1);
                if r.flag()? {
                    r.skip(2)?;
                }
            }
            _ => {
                place(r.u(14)? as usize + 1);
                r.skip(8)?;
                if r.flag()? {
                    r.skip(3)?;
                }
            }
        }
        if offset > self.offset + self.size {
            return Err(Error::Malformed("asset components exceed the asset"));
        }
        if self.xll.is_some() {
            self.stream_id = r.u(3)?;
        }
        Ok(bytes)
    }
}

impl AssetDetails {
    fn read(r: &mut BitReader) -> Result<AssetDetails, Error> {
        let mut out = AssetDetails::default();
        if r.flag()? {
            out.kind = Some(r.u(4)?);
        }
        if r.flag()? {
            let [_, language @ ..] = r.u(24)?.to_be_bytes();
            out.language = Some(language);
        }
        if r.flag()? {
            let bytes = r.u(10)? + 1;
            r.skip(bytes * 8)?;
        }
        out.bits = r.u(5)? + 1;
        out.sample_rate = SAMPLE_RATES[r.u(4)? as usize];
        out.channels = r.u(8)? as usize + 1;
        out.speaker_feeds = r.flag()?;
        if !out.speaker_feeds {
            r.skip(3)?;
            return Ok(out);
        }
        out.embedded_stereo = out.channels > 2 && r.flag()?;
        out.embedded_six = out.channels > 6 && r.flag()?;
        let mut mask_bits = 0;
        if r.flag()? {
            mask_bits = (r.u(2)? + 1) << 2;
            out.speaker_mask = Some(r.u(mask_bits)?);
        }
        let sets = r.u(3)?;
        if sets > 0 && mask_bits == 0 {
            return Err(Error::Unsupported(
                "speaker remapping without a speaker mask",
            ));
        }
        let mut layouts = Vec::new();
        for _ in 0..sets {
            layouts.push(mask_channels(r.u(mask_bits)?));
        }
        for speakers in layouts {
            let inputs = r.u(5)? + 1;
            for _ in 0..speakers {
                let coefficients = r.u(inputs)?.count_ones();
                r.skip(5 * coefficients)?;
            }
        }
        Ok(out)
    }
}

impl XllData {
    fn read(r: &mut BitReader, size_bits: u32) -> Result<XllData, Error> {
        let size = r.u(size_bits)? as usize + 1;
        let start = if r.flag()? {
            let buffer_kb = r.u(4)? << 4;
            let delay_bits = r.u(5)? + 1;
            Some(XllStart {
                buffer_kb,
                delay: r.u(delay_bits)? as usize,
                offset: r.u(size_bits)? as usize,
            })
        } else {
            None
        };
        Ok(XllData { size, start })
    }
}

/// Skips the mixing metadata of Table 7-6.
fn read_mix(r: &mut BitReader, mix: &StaticFields, details: &AssetDetails) -> Result<(), Error> {
    r.skip(7)?;
    let range_control = r.u(2)?;
    r.skip(if range_control == 3 { 8 } else { 3 })?;
    let per_channel = r.flag()?;
    for &channels in &mix.mix_channels {
        r.skip(6 * if per_channel { channels as u32 } else { 1 })?;
    }
    let mut downmixes = vec![details.channels];
    if details.embedded_six {
        downmixes.push(6);
    }
    if details.embedded_stereo {
        downmixes.push(2);
    }
    for &outputs in &mix.mix_channels {
        for &channels in &downmixes {
            for _ in 0..channels {
                let coefficients = r.u(outputs as u32)?.count_ones();
                r.skip(6 * coefficients)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_counts_pairs_twice() {
        // C, L/R, Ls/Rs, LFE is 5.1; adding Lh/Rh the 7.1 example of 7.5.3.3.
        assert_eq!(mask_channels(0x0f), 6);
        assert_eq!(mask_channels(0x2f), 8);
        assert_eq!(mask_channels(0xffff), 25);
    }

    #[test]
    fn a_damaged_header_is_refused() {
        assert!(Substream::read(&[], None).is_err());
        // A header of 16 bytes in a substream of 128.
        let mut data = vec![0x64, 0x58, 0x20, 0x25, 0, 0x01, 0xe0, 0x0f, 0xe0];
        data.resize(200, 0);
        assert_eq!(
            Substream::read(&data, None),
            Err(Error::Malformed("extension substream header checksum"))
        );
    }
}
