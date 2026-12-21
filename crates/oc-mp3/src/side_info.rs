//! Side information: the per-granule parameters that precede the main data.
//!
//! MPEG-1 frames carry two granules of 576 samples per channel, MPEG-2 and
//! 2.5 frames one granule of 576 samples total.  Everything here comes from
//! the side information block; the spectral data itself lives in the bit
//! reservoir and is decoded later.

use crate::bitreader::BitReader;
use crate::header::{FrameHeader, Version};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockType {
    /// 18 samples per subband, the normal case.
    Long,
    /// Long window rising into a short one.
    Start,
    /// Three 6-sample windows per subband.
    Short,
    /// Short window falling back into a long one.
    Stop,
}

impl BlockType {
    fn from_bits(bits: u32) -> Option<BlockType> {
        match bits {
            0 => Some(BlockType::Long),
            1 => Some(BlockType::Start),
            2 => Some(BlockType::Short),
            3 => Some(BlockType::Stop),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GranuleInfo {
    /// Bits of this granule in the main data, including the scalefactors.
    pub part2_3_length: u16,
    /// Number of Huffman coded pairs; the rest of the spectrum is zero.
    pub big_values: u16,
    pub global_gain: u8,
    pub scalefac_compress: u16,
    pub window_switching: bool,
    pub block_type: BlockType,
    /// Short windows only: the two lowest subbands stay long.
    pub mixed_block: bool,
    pub table_select: [u8; 3],
    pub subblock_gain: [u8; 3],
    pub region0_count: u8,
    pub region1_count: u8,
    pub preflag: bool,
    pub scalefac_scale: u8,
    pub count1table_select: u8,
}

impl GranuleInfo {
    /// Scalefactor bands coded as long blocks: 22 normally, 0 for a pure short
    /// block, and 8 (MPEG-1) or 6 (MPEG-2) for a mixed block.
    pub fn long_bands(&self, header: &FrameHeader) -> usize {
        match self.block_type {
            BlockType::Short if self.mixed_block => {
                if header.version == Version::Mpeg1 {
                    8
                } else {
                    6
                }
            }
            BlockType::Short => 0,
            _ => 22,
        }
    }

    /// First short scalefactor band in use: 0 for a short block, 3 for a mixed
    /// block (bands 0..2 were coded long), and 13 for a long block.
    pub fn short_start(&self) -> usize {
        match self.block_type {
            BlockType::Short if self.mixed_block => 3,
            BlockType::Short => 0,
            _ => 13,
        }
    }

    pub fn is_short(&self) -> bool {
        self.block_type == BlockType::Short
    }
}

#[derive(Clone, Debug)]
pub struct SideInfo {
    /// Bytes of earlier frames that belong to this frame's main data.
    pub main_data_begin: u16,
    /// Scale factor selection: granule 1 reuses the named groups from granule 0.
    pub scfsi: [[bool; 4]; 2],
    /// `granules[granule][channel]`.
    pub granules: [[GranuleInfo; 2]; 2],
    pub granule_count: usize,
    pub channels: usize,
}

impl SideInfo {
    /// Parse the side information block of one frame.
    pub fn parse(header: &FrameHeader, data: &[u8]) -> Option<SideInfo> {
        if data.len() < header.side_info_len {
            return None;
        }
        let mut reader = BitReader::new(&data[..header.side_info_len]);
        let mpeg1 = header.version == Version::Mpeg1;
        let channels = header.channels;
        let granule_count = if mpeg1 { 2 } else { 1 };

        let main_data_begin = if mpeg1 {
            reader.read(9)? as u16
        } else {
            reader.read(8)? as u16
        };
        let private_bits = if mpeg1 {
            if channels == 1 {
                5
            } else {
                3
            }
        } else if channels == 1 {
            1
        } else {
            2
        };
        reader.skip(private_bits)?;

        let mut scfsi = [[false; 4]; 2];
        if mpeg1 {
            for channel in 0..channels {
                for band in 0..4 {
                    scfsi[channel][band] = reader.read_bool()?;
                }
            }
        }

        let mut granules = [[GranuleInfo::default(); 2]; 2];
        for granule in 0..granule_count {
            for channel in 0..channels {
                let part2_3_length = reader.read(12)? as u16;
                let big_values = reader.read(9)? as u16;
                if big_values > 288 {
                    return None;
                }
                let global_gain = reader.read(8)? as u8;
                let scalefac_compress = if mpeg1 {
                    reader.read(4)? as u16
                } else {
                    reader.read(9)? as u16
                };
                let window_switching = reader.read_bool()?;
                let mut info = GranuleInfo {
                    part2_3_length,
                    big_values,
                    global_gain,
                    scalefac_compress,
                    window_switching,
                    block_type: BlockType::Long,
                    mixed_block: false,
                    table_select: [0; 3],
                    subblock_gain: [0; 3],
                    region0_count: 0,
                    region1_count: 0,
                    preflag: false,
                    scalefac_scale: 0,
                    count1table_select: 0,
                };
                if window_switching {
                    let block_type = BlockType::from_bits(reader.read(2)?)?;
                    if block_type == BlockType::Long {
                        // A switched window must actually switch.
                        return None;
                    }
                    info.block_type = block_type;
                    info.mixed_block = reader.read_bool()?;
                    info.table_select[0] = reader.read(5)? as u8;
                    info.table_select[1] = reader.read(5)? as u8;
                    for gain in &mut info.subblock_gain {
                        *gain = reader.read(3)? as u8;
                    }
                    info.region0_count = if block_type == BlockType::Short {
                        8
                    } else {
                        7
                    };
                    info.region1_count = 20;
                } else {
                    info.table_select[0] = reader.read(5)? as u8;
                    info.table_select[1] = reader.read(5)? as u8;
                    info.table_select[2] = reader.read(5)? as u8;
                    info.region0_count = reader.read(4)? as u8;
                    info.region1_count = reader.read(3)? as u8;
                }
                info.preflag = if mpeg1 {
                    reader.read_bool()?
                } else {
                    // MPEG-2 folds the preflag into the high scalefactor
                    // compression range (ISO/IEC 13818-3, 2.4.3.4).
                    info.scalefac_compress >= 500
                };
                info.scalefac_scale = reader.read(1)? as u8;
                info.count1table_select = reader.read(1)? as u8;
                granules[granule][channel] = info;
            }
        }

        Some(SideInfo {
            main_data_begin,
            scfsi,
            granules,
            granule_count,
            channels,
        })
    }
}

impl Default for SideInfo {
    fn default() -> Self {
        SideInfo {
            main_data_begin: 0,
            scfsi: [[false; 4]; 2],
            granules: [[GranuleInfo::default(); 2]; 2],
            granule_count: 0,
            channels: 0,
        }
    }
}
impl Default for GranuleInfo {
    fn default() -> Self {
        GranuleInfo {
            part2_3_length: 0,
            big_values: 0,
            global_gain: 0,
            scalefac_compress: 0,
            window_switching: false,
            block_type: BlockType::Long,
            mixed_block: false,
            table_select: [0; 3],
            subblock_gain: [0; 3],
            region0_count: 0,
            region1_count: 0,
            preflag: false,
            scalefac_scale: 0,
            count1table_select: 0,
        }
    }
}
