//! Writes small DTS streams for the tests, straight from the syntax tables of
//! TS 102 114.

use oc_bitstream::BitWriter;

pub fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0xffff, |mut crc, &byte| {
        crc ^= (byte as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
        crc
    })
}

/// Pads to a byte and appends the checksum of everything from byte `from`.
fn seal(mut w: BitWriter, from: usize) -> Vec<u8> {
    while !w.is_byte_aligned() {
        w.flag(false);
    }
    let mut data = w.into_bytes();
    let crc = crc16(&data[from..]);
    data.extend(crc.to_be_bytes());
    data
}

/// A repeatable source of numbers.
pub struct Random(pub u32);

impl Random {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A number from `low` to `high` inclusive.
    pub fn range(&mut self, low: i32, high: i32) -> i32 {
        low + (self.next() % (high - low + 1) as u32) as i32
    }
}

/// One core channel: a quantiser and scale factor index for each band, and
/// two subsubframes of codes.
#[derive(Clone)]
pub struct CoreChannel {
    pub quantisers: [u32; 32],
    pub scales: [u32; 32],
    /// Prediction book index by band.
    pub predictors: [Option<u32>; 32],
    pub codes: Vec<[i32; 16]>,
}

impl CoreChannel {
    /// Random codes in all bands with quantisers 8 to 12, which are plain
    /// two's complement numbers.
    pub fn noise(random: &mut Random, loudest_scale: i32) -> Self {
        let mut channel = CoreChannel {
            quantisers: [0; 32],
            scales: [0; 32],
            predictors: [None; 32],
            codes: vec![[0; 16]; 32],
        };
        for band in 0..32 {
            let quantiser = random.range(8, 12) as u32;
            let half = 1 << (quantiser - 4);
            channel.quantisers[band] = quantiser;
            channel.scales[band] = random.range(0, loudest_scale) as u32;
            if random.range(0, 5) == 0 {
                channel.predictors[band] = Some(random.next() & 0xfff);
            }
            for code in &mut channel.codes[band] {
                *code = random.range(-half, half - 1);
            }
        }
        channel
    }
}

/// A core frame of 512 samples at 48 kHz, padded to 32 bits, with an LFE
/// channel.
pub fn core_frame(arrangement: u32, channels: &[CoreChannel], lfe: &[i32; 8]) -> Vec<u8> {
    let size = write_core(96, arrangement, channels, lfe).len();
    let size = ((size + 3) & !3).max(96);
    let mut data = write_core(size, arrangement, channels, lfe);
    data.resize(size, 0);
    data
}

fn write_core(size: usize, arrangement: u32, channels: &[CoreChannel], lfe: &[i32; 8]) -> Vec<u8> {
    let count = channels.len() as u32;
    let mut fields = vec![
        (0x7ffe_8001, 32),
        (0b1_1111_10, 7), // Normal frame, no checksums.
        (15, 7),
        (size as u32 - 1, 14),
        (arrangement, 6),
        (13, 4),
        (15, 5),
        (0, 5 + 3 + 2),
        (2, 2), // LFE by 64.
        (1, 1),
        (0, 1), // Non-perfect reconstruction.
        (7, 4),
        (0, 2),
        (6, 3),
        (0, 6),
        (0, 4),
        (count - 1, 3),
    ];
    // By channel: 32 bands, no vector coding, no joint coding, transition book
    // D4, 7-bit scales, 5-bit allocation, no entropy coding.
    for (value, bits) in [(30, 5), (31, 5), (0, 3), (3, 2), (6, 3), (6, 3)] {
        fields.extend((0..count).map(|_| (value, bits)));
    }
    for bits in [1, 2, 2, 2, 2, 3, 3, 3, 3, 3] {
        fields.extend((0..count).map(|_| ((1 << bits) - 1, bits)));
    }
    // One subframe of two parts.
    fields.extend([(1, 2), (0, 3)]);
    let each = || channels.iter();
    fields.extend(each().flat_map(|c| c.predictors.iter().map(|p| (p.is_some() as u32, 1))));
    fields.extend(each().flat_map(|c| c.predictors.iter().flatten().map(|&p| (p, 12))));
    fields.extend(each().flat_map(|c| c.quantisers.iter().map(|&q| (q, 5))));
    fields.extend(each().flat_map(|c| c.quantisers.iter().map(|_| (0, 2))));
    fields.extend(each().flat_map(|c| c.scales.iter().map(|&s| (s, 7))));
    fields.extend(lfe.iter().map(|&v| (v as u32 & 0xff, 8)));
    fields.push((100, 8));
    for part in 0..2 {
        for channel in channels {
            for (quantiser, codes) in channel.quantisers.iter().zip(&channel.codes) {
                let bits = quantiser - 3;
                let mask = (1 << bits) - 1;
                fields.extend(
                    codes[part * 8..][..8]
                        .iter()
                        .map(|&v| (v as u32 & mask, bits)),
                );
            }
        }
    }
    fields.push((0xffff, 16));
    let mut w = BitWriter::new();
    fields.iter().for_each(|&(value, bits)| w.u(value, bits));
    w.into_bytes()
}

/// Lossless coding of one channel set without a core: linear codes, no
/// prediction, four segments. `rate` is a code of Table 8-5.
pub fn xll_frame(channels: &[Vec<i32>], speakers: u32, bits: u32, rate: u32) -> Vec<u8> {
    const SEGMENTS: usize = 4;
    let segment = channels[0].len() / SEGMENTS;
    assert!(segment.is_power_of_two());
    let two_bands = rate == 14;
    let (lower, upper) = channels.split_at(channels.len() / (1 + two_bands as usize));
    let count = lower.len() as u32;

    let mut fields = vec![
        (0, 10), // The size, set below.
        (count - 1, 4),
        ((1u32 << count) - 1, count),
        (bits - 1, 5),
        (bits - 1, 5),
        (rate, 4),
        (0, 4),
        // Primary, no downmix, hierarchical, with a speaker mask.
        (0b1011, 4),
        (speakers, 8),
    ];
    if two_bands {
        fields.push((0, 1));
    }
    for band in 0..1 + two_bands as usize {
        // No channel pairs, no adaptive and no fixed prediction.
        fields.push((0, 1));
        fields.extend((0..count).map(|_| (0, 4)));
        fields.extend((0..count).map(|_| (0, 2)));
        if band > 0 {
            fields.extend([(0, 1), (0, 1)]);
        }
    }
    let size = (fields.iter().map(|f| f.1).sum::<u32>() as usize).div_ceil(8) + 2;
    fields[0].0 = size as u32 - 1;
    let mut set = BitWriter::new();
    fields.iter().for_each(|&(value, bits)| set.u(value, bits));
    let set = seal(set, 0);

    // A parameter of `n` means linear codes of `n + 1` bits.
    let (field, width) = if bits > 16 { (5, 24) } else { (4, 16) };
    let mut pieces = Vec::new();
    let bands = [lower, upper].into_iter().filter(|band| !band.is_empty());
    for (band, index) in bands.flat_map(|band| (0..SEGMENTS).map(move |index| (band, index))) {
        let mut w = BitWriter::new();
        if index > 0 {
            w.flag(false);
        }
        w.flag(true); // The same parameters for all channels.
        w.flag(false); // Linear codes.
        if index == 0 {
            w.u(0, field);
        }
        w.u(width - 1, field);
        for samples in band {
            for &v in &samples[index * segment..][..segment] {
                w.u(
                    if v < 0 {
                        !(v as u32) << 1 | 1
                    } else {
                        (v as u32) << 1
                    },
                    width,
                );
            }
        }
        if two_bands && index == 0 && pieces.len() == SEGMENTS {
            // Silence before the frame.
            w.u(31, 5);
            (0..7 * count).for_each(|_| w.u(0, 32));
        }
        pieces.push(w.into_bytes());
    }

    let mut navigation = BitWriter::new();
    for piece in &pieces {
        navigation.u(piece.len() as u32 - 1, 20);
    }
    let navigation = seal(navigation, 0);
    let body: usize = pieces.iter().map(Vec::len).sum();
    const HEADER: usize = 15;
    let size = HEADER + set.len() + navigation.len() + body;

    let mut w = BitWriter::new();
    for (value, bits) in [
        (0x41a2_9547, 32),
        (0, 4),
        (HEADER as u32 - 1, 8),
        (23, 5),
        (size as u32 - 1, 24),
        (0, 4),
        (SEGMENTS.trailing_zeros(), 4),
        (segment.trailing_zeros(), 4),
        (19, 5),
        (0, 2),
        (0, 1),
        (7, 5),
    ] {
        w.u(value, bits);
    }
    let mut frame = seal(w, 4);
    assert_eq!(frame.len(), HEADER);
    frame.extend(set);
    frame.extend(navigation);
    pieces.iter().for_each(|piece| frame.extend(piece));
    frame
}

/// Where a lossless frame starts in the data of a substream.
#[derive(Clone, Copy)]
pub struct Start {
    /// In units of 16 kB.
    pub buffer: u32,
    pub delay: u32,
}

/// An extension substream with one asset that has only lossless data.
pub fn lossless_substream(data: &[u8], start: Option<Start>, channels: u32, bits: u32) -> Vec<u8> {
    let data_size = data.len() as u32;
    let mut asset = vec![
        (0, 9), // The size, set below.
        (0, 3 + 3),
        (bits - 1, 5),
        (12, 4),
        (channels - 1, 8),
        (1, 1),
        (0, (channels > 2) as u32 + (channels > 6) as u32),
        (0, 1 + 3), // No speaker mask, no remapping.
        (0, 2),     // No range or dialogue control.
        (1, 2),     // Lossless without a core.
        (data_size - 1, 20),
        (start.is_some() as u32, 1),
    ];
    if let Some(start) = start {
        asset.extend([(start.buffer, 4), (31, 5), (start.delay, 32), (0, 20)]);
    }
    asset.push((0, 3 + 2));
    let asset_bits: u32 = asset.iter().map(|f| f.1).sum();
    let asset_size = asset_bits.div_ceil(8);
    asset[0].0 = asset_size - 1;
    asset.push((0, asset_size * 8 - asset_bits));

    // The header without its size, which follows from the rest.
    let mut fields = vec![
        (0x6458_2025, 32),
        (0, 8),
        (0, 2),
        (1, 1),
        (0, 12),
        (0, 20),
        (1, 1),
        (2, 2),
        (0, 3 + 1 + 3 + 3),
        (1, 1),
        (1, 8),
        (0, 1),
        (data_size - 1, 20),
    ];
    fields.extend(asset);
    fields.push((0, 1));
    let bits: u32 = fields.iter().map(|f| f.1).sum();
    let size = bits.div_ceil(8) + 2;
    fields[4].0 = size - 1;
    fields[5].0 = size + data_size - 1;
    let mut w = BitWriter::new();
    fields.iter().for_each(|&(value, bits)| w.u(value, bits));
    let mut out = seal(w, 5);
    out.extend(data);
    out
}
