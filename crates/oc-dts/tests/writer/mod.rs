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

/// What a core frame has besides its channels.
#[derive(Clone, Default)]
pub struct CoreExtras {
    /// For a termination frame: samples that lack at its end, and those of a
    /// partial subsubframe.
    pub end: Option<(u32, u32)>,
    /// A dynamic range code for each subframe.
    pub range: Option<u32>,
    /// `VERNUM` and `DIALNORM`.
    pub level: Option<(u32, u32)>,
    /// Chunks after the audio data, on 32-bit boundaries.
    pub chunks: Vec<u8>,
}

/// A core frame of 512 samples at 48 kHz, padded to 32 bits, with an LFE
/// channel.
pub fn core_frame(arrangement: u32, channels: &[CoreChannel], lfe: &[i32; 8]) -> Vec<u8> {
    core_frame_with(arrangement, channels, lfe, &CoreExtras::default())
}

pub fn core_frame_with(
    arrangement: u32,
    channels: &[CoreChannel],
    lfe: &[i32; 8],
    extras: &CoreExtras,
) -> Vec<u8> {
    let size = write_core(96, arrangement, channels, lfe, extras).len();
    let size = (size.next_multiple_of(4) + extras.chunks.len()).max(96);
    let mut data = write_core(size, arrangement, channels, lfe, extras);
    data.resize(data.len().next_multiple_of(4), 0);
    data.extend(&extras.chunks);
    data.resize(size, 0);
    data
}

fn write_core(
    size: usize,
    arrangement: u32,
    channels: &[CoreChannel],
    lfe: &[i32; 8],
    extras: &CoreExtras,
) -> Vec<u8> {
    let count = channels.len() as u32;
    let partial = extras.end.map_or(0, |end| end.1);
    let (version, level) = extras.level.unwrap_or((7, 0));
    let mut fields = vec![
        (0x7ffe_8001, 32),
        (extras.end.is_none() as u32, 1),
        (extras.end.map_or(31, |end| end.0 - 1), 5),
        (0, 1), // No checksums.
        (15 + partial, 7),
        (size as u32 - 1, 14),
        (arrangement, 6),
        (13, 4),
        (15, 5),
        (0, 1),
        (extras.range.is_some() as u32, 1),
        (0, 3 + 3 + 2),
        (2, 2), // LFE by 64.
        (1, 1),
        (0, 1), // Non-perfect reconstruction.
        (version, 4),
        (0, 2),
        (6, 3),
        (0, 2),
        (level, 4),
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
    fields.extend([(1, 2), (partial, 3)]);
    let each = || channels.iter();
    fields.extend(each().flat_map(|c| c.predictors.iter().map(|p| (p.is_some() as u32, 1))));
    fields.extend(each().flat_map(|c| c.predictors.iter().flatten().map(|&p| (p, 12))));
    fields.extend(each().flat_map(|c| c.quantisers.iter().map(|&q| (q, 5))));
    fields.extend(each().flat_map(|c| c.quantisers.iter().map(|_| (0, 2))));
    fields.extend(each().flat_map(|c| c.scales.iter().map(|&s| (s, 7))));
    fields.extend(extras.range.map(|code| (code, 8)));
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
    // Nobody knows how a partial subsubframe is coded.
    fields.extend((0..partial).map(|_| (0x5555, 16)));
    fields.push((0xffff, 16));
    write(&fields).into_bytes()
}

fn write(fields: &[(u32, u32)]) -> BitWriter {
    let mut w = BitWriter::new();
    fields.iter().for_each(|&(value, bits)| w.u(value, bits));
    w
}

/// Auxiliary data with downmix coefficients (Table 5-31).
pub fn aux_chunk(kind: u32, codes: &[u32]) -> Vec<u8> {
    let mut fields = vec![(0x9a11_05a0, 32), (0, 1), (1, 1), (kind, 3)];
    fields.extend(codes.iter().map(|&code| (code, 9)));
    let mut chunk = seal(write(&fields), 4);
    chunk.resize(chunk.len().next_multiple_of(4), 0);
    chunk
}

/// The second auxiliary chunk (Table 5-33) with dynamic range codes and a
/// dialogue level.
pub fn rev2_chunk(version: u32, range: &[u32], level: u32) -> Vec<u8> {
    let size = 2 + 1 + range.len() as u32 + 1 + 2;
    let mut fields = vec![
        (0x7004_c070, 32),
        (size - 1, 7),
        (0, 1),
        (0b111, 3),
        (version, 4),
    ];
    fields.push((0, 1));
    fields.extend(range.iter().map(|&code| (code, 8)));
    fields.push((level, 5));
    fields.push((0, 3 + 8));
    let mut chunk = seal(write(&fields), 4);
    assert_eq!(chunk.len() as u32, 4 + size);
    chunk.resize(chunk.len().next_multiple_of(4), 0);
    chunk
}

/// A lossless channel set.
#[derive(Clone)]
pub struct Set {
    /// By frequency band and channel.
    pub bands: Vec<Vec<Vec<i32>>>,
    pub speakers: Option<u32>,
    /// Bits of the source, and of the words that it was stored in.
    pub resolution: u32,
    pub width: u32,
    /// A code of Table 8-5.
    pub rate: u32,
    pub interpolation: u32,
    /// Channels that are residuals to the core, as bits.
    pub on_core: u32,
    /// The codes of a mix, which is part of the sets before.
    pub mix: Option<Vec<u32>>,
    /// The kind and the codes of a mix that is only suggested.
    pub suggestion: Option<(u32, Vec<u32>)>,
    /// Bits of every sample that are coded apart.
    pub low_bits: u32,
    /// The fields of a mapping to loudspeakers, for channels that are no feeds.
    pub mapping: Option<Vec<(u32, u32)>>,
}

impl Set {
    pub fn new(source: &[Vec<i32>], speakers: u32, bits: u32, rate: u32) -> Self {
        Set {
            bands: vec![source.to_vec()],
            speakers: Some(speakers),
            resolution: bits,
            width: bits,
            rate,
            interpolation: 0,
            on_core: 0,
            mix: None,
            suggestion: None,
            low_bits: 0,
            mapping: None,
        }
    }

    fn count(&self) -> u32 {
        self.bands[0].len() as u32
    }

    fn low_size(&self) -> usize {
        let segment = self.bands[0][0].len() / SEGMENTS;
        (self.count() * self.low_bits) as usize * segment / 8
    }

    fn header(&self, split: bool) -> Vec<u8> {
        let count = self.count();
        let mut fields = vec![
            (0, 10), // The size, set below.
            (count - 1, 4),
            (((1u32 << count) - 1) & !self.on_core, count),
            (self.resolution - 1, 5),
            (self.width - 1, 5),
            (self.rate, 4),
            (self.interpolation, 2),
            (0, 2),
        ];
        if let Some(mapping) = &self.mapping {
            fields.push((!mapping.is_empty() as u32, 1));
            fields.extend(mapping);
        } else {
            let primary = self.mix.is_none();
            let codes = self.mix.as_ref().or(self.suggestion.as_ref().map(|s| &s.1));
            fields.extend([(primary as u32, 1), (codes.is_some() as u32, 1)]);
            fields.extend(codes.map(|_| (!primary as u32, 1)));
            fields.extend(self.suggestion.as_ref().map(|s| (s.0, 3)));
            fields.push((1, 1));
            fields.extend(codes.into_iter().flatten().map(|&code| (code, 9)));
            fields.push((self.speakers.is_some() as u32, 1));
            match self.speakers {
                Some(mask) => fields.push((mask, MASK_BITS)),
                None => fields.extend((0..count).map(|_| (0, 25))),
            }
        }
        if matches!(self.rate, 4 | 8 | 9 | 14 | 15) {
            fields.push(((self.bands.len() == 4) as u32, 1));
        }
        for band in 0..self.bands.len() {
            // No channel pairs, no adaptive and no fixed prediction.
            fields.push((0, 1));
            fields.extend((0..count).map(|_| (0, 4)));
            fields.extend((0..count).map(|_| (0, 2)));
            if band > 0 && self.mix.is_some() {
                fields.push((0, 1));
            }
            if band > 0 {
                fields.extend([(0, 1), (0, 1)]);
            } else if split {
                fields.push((self.low_size() as u32, 20));
                fields.extend((0..count).map(|_| (self.low_bits, 4)));
                fields.extend((0..count).map(|_| (0, 4)));
            }
        }
        let size = (fields.iter().map(|f| f.1).sum::<u32>() as usize).div_ceil(8) + 2;
        fields[0].0 = size as u32 - 1;
        seal(write(&fields), 0)
    }

    /// The data of a segment in one band.
    fn piece(&self, band: usize, index: usize, several: bool) -> Vec<u8> {
        // A parameter of `n` means linear codes of `n + 1` bits.
        let (field, bits) = match self.width {
            25.. => (5, 32),
            17.. => (5, 24),
            _ => (4 + several as u32, 16),
        };
        let low = if band == 0 { self.low_bits } else { 0 };
        let mut w = BitWriter::new();
        if index > 0 {
            w.flag(false);
        }
        w.flag(true); // The same parameters for all channels.
        w.flag(false); // Linear codes.
        if index == 0 {
            w.u(0, field);
        }
        w.u(bits - 1, field);
        let segment = self.bands[band][0].len() / SEGMENTS;
        for samples in &self.bands[band] {
            for v in samples[index * segment..][..segment]
                .iter()
                .map(|v| v >> low)
            {
                let code = if v < 0 {
                    !(v as u32) << 1 | 1
                } else {
                    (v as u32) << 1
                };
                w.u(code, bits);
            }
        }
        if band % 2 == 1 && index == 0 {
            // Silence before the frame.
            w.u(31, 5);
            (0..7 * self.count()).for_each(|_| w.u(0, 32));
        }
        let mut piece = w.into_bytes();
        let mut w = BitWriter::new();
        for samples in self.bands[band].iter().filter(|_| low > 0) {
            for &v in &samples[index * segment..][..segment] {
                w.u(v as u32 & ((1 << low) - 1), low);
            }
        }
        piece.extend(w.into_bytes());
        piece
    }
}

const SEGMENTS: usize = 4;
const MASK_BITS: u32 = 32;

/// Lossless coding of one channel set without a core: linear codes, no
/// prediction, four segments. `rate` is a code of Table 8-5; for 192 kHz the
/// second half of `channels` is the upper band.
pub fn xll_frame(channels: &[Vec<i32>], speakers: u32, bits: u32, rate: u32) -> Vec<u8> {
    let (lower, upper) = channels.split_at(channels.len() / (1 + (rate == 14) as usize));
    let mut set = Set::new(lower, speakers, bits, rate);
    if !upper.is_empty() {
        set.bands.push(upper.to_vec());
    }
    xll_frame_of(&[set])
}

/// A lossless frame with several sets.
pub fn xll_frame_of(sets: &[Set]) -> Vec<u8> {
    let segment = sets[0].bands[0][0].len() / SEGMENTS;
    assert!(segment.is_power_of_two());
    let split = sets.iter().any(|set| set.low_bits > 0);
    let several = sets.len() > 1;
    let bands = sets.iter().map(|set| set.bands.len()).max().unwrap();
    let mut pieces = Vec::new();
    for band in 0..bands {
        for index in 0..SEGMENTS {
            let sets = sets.iter().filter(|set| set.bands.len() > band);
            pieces.extend(sets.map(|set| set.piece(band, index, several)));
        }
    }
    let mut navigation = BitWriter::new();
    for piece in &pieces {
        navigation.u(piece.len() as u32 - 1, 20);
    }
    let mut rest: Vec<u8> = sets.iter().flat_map(|set| set.header(split)).collect();
    rest.extend(seal(navigation, 0));
    pieces.iter().for_each(|piece| rest.extend(piece));

    const HEADER: usize = 15;
    let mut fields = vec![
        (0x41a2_9547, 32),
        (0, 4),
        (HEADER as u32 - 1, 8),
        (23, 5),
        ((HEADER + rest.len()) as u32 - 1, 24),
        (sets.len() as u32 - 1, 4),
        (SEGMENTS.trailing_zeros(), 4),
        (segment.trailing_zeros(), 4),
        (19, 5),
        (0, 2),
        (split as u32, 1),
        (MASK_BITS - 1, 5),
    ];
    if split {
        fields.push((0, 4));
    }
    let mut frame = seal(write(&fields), 4);
    assert_eq!(frame.len(), HEADER);
    frame.extend(rest);
    frame
}

/// Where a lossless frame starts in the data of a substream.
#[derive(Clone, Copy)]
pub struct Start {
    /// In units of 16 kB.
    pub buffer: u32,
    pub delay: u32,
}

pub const AT_ONCE: Option<Start> = Some(Start {
    buffer: 0,
    delay: 0,
});

/// An audio asset that has only lossless data, or the residual to a core
/// before it.
#[derive(Clone)]
pub struct AssetSpec {
    pub data: Vec<u8>,
    pub start: Option<Start>,
    pub index: u32,
    pub channels: u32,
    pub bits: u32,
    /// Table 7-8 and ISO 639-2.
    pub kind: Option<(u32, [u8; 3])>,
    /// Table 7-11, for channels that are no loudspeaker feeds.
    pub representation: Option<u32>,
    pub range: Option<u32>,
    /// For the embedded stereo mix, which it says is there.
    pub stereo_range: Option<u32>,
    pub level: Option<u32>,
    /// One for 256 periods of the clock.
    pub ranges: Vec<u32>,
    /// The fields of Table 7-6.
    pub mix: Option<Vec<(u32, u32)>>,
}

impl AssetSpec {
    pub fn new(data: Vec<u8>, channels: u32, bits: u32) -> Self {
        AssetSpec {
            data,
            start: AT_ONCE,
            index: 0,
            channels,
            bits,
            kind: None,
            representation: None,
            range: None,
            stereo_range: None,
            level: None,
            ranges: Vec::new(),
            mix: None,
        }
    }

    fn descriptor(&self, has_mixes: bool) -> Vec<(u32, u32)> {
        let feeds = self.representation.is_none();
        let mut fields = vec![(0, 9), (self.index, 3), (self.kind.is_some() as u32, 1)];
        fields.extend(self.kind.map(|(kind, _)| (kind, 4)));
        fields.push((self.kind.is_some() as u32, 1));
        let letters = self.kind.iter().flat_map(|(_, language)| language);
        fields.extend(letters.map(|&letter| (letter.into(), 8)));
        fields.extend([(0, 1), (self.bits - 1, 5), (12, 4), (self.channels - 1, 8)]);
        fields.push((feeds as u32, 1));
        if feeds {
            if self.channels > 2 {
                fields.push((self.stereo_range.is_some() as u32, 1));
            }
            fields.push((0, (self.channels > 6) as u32));
            fields.push((0, 1 + 3)); // No speaker mask, no remapping.
        } else {
            fields.extend(self.representation.map(|code| (code, 3)));
        }
        fields.push((self.range.is_some() as u32, 1));
        fields.extend(self.range.map(|code| (code, 8)));
        fields.push((self.level.is_some() as u32, 1));
        fields.extend(self.level.map(|code| (code, 5)));
        fields.extend(self.stereo_range.map(|code| (code, 8)));
        if has_mixes {
            fields.push((self.mix.is_some() as u32, 1));
            fields.extend(self.mix.iter().flatten());
        }
        fields.extend([
            (1, 2), // Lossless; the core is not part of the asset data.
            (self.data.len() as u32 - 1, 20),
            (self.start.is_some() as u32, 1),
        ]);
        if let Some(start) = self.start {
            fields.extend([(start.buffer, 4), (31, 5), (start.delay, 32), (0, 20)]);
        }
        fields.push((0, 3));
        if has_mixes && feeds && self.mix.is_none() {
            fields.push((0, 1));
        }
        fields.push((0, 1));
        fields.push((!self.ranges.is_empty() as u32, 1));
        if !self.ranges.is_empty() {
            fields.push((1, 4));
        }
        fields.extend(self.ranges.iter().map(|&code| (code, 8)));
        let bits: u32 = fields.iter().map(|f| f.1).sum();
        fields[0].0 = bits.div_ceil(8) - 1;
        fields.push((0, bits.wrapping_neg() % 8));
        fields
    }
}

/// An extension substream with one asset that has only lossless data.
pub fn lossless_substream(data: &[u8], start: Option<Start>, channels: u32, bits: u32) -> Vec<u8> {
    let mut asset = AssetSpec::new(data.to_vec(), channels, bits);
    asset.start = start;
    substream(0, &[asset], &[&[1]], &[])
}

/// An extension substream. `presentations` has the masks of the assets by
/// substream, and `mixes` the loudspeaker masks (Table 7-10) they are mixed for.
pub fn substream(
    index: u32,
    assets: &[AssetSpec],
    presentations: &[&[u32]],
    mixes: &[u32],
) -> Vec<u8> {
    // The header without its size, which follows from the rest.
    let mut fields = vec![
        (0x6458_2025, 32),
        (0, 8),
        (index, 2),
        (1, 1),
        (0, 12),
        (0, 20),
        (1, 1),
        (2, 2),
        (1, 3), // 1024 periods of 48 kHz.
        (0, 1),
        (presentations.len() as u32 - 1, 3),
        (assets.len() as u32 - 1, 3),
    ];
    for masks in presentations {
        let bit = |(n, mask): (usize, &u32)| ((*mask != 0) as u32) << n;
        fields.push((masks.iter().enumerate().map(bit).sum(), index + 1));
    }
    let all = presentations.iter().flat_map(|masks| masks.iter());
    fields.extend(all.filter(|&&mask| mask != 0).map(|&mask| (mask, 8)));
    fields.push((!mixes.is_empty() as u32, 1));
    if !mixes.is_empty() {
        fields.extend([(0, 2), (3, 2), (mixes.len() as u32 - 1, 2)]);
        fields.extend(mixes.iter().map(|&mask| (mask, 16)));
    }
    fields.extend(assets.iter().map(|asset| (asset.data.len() as u32 - 1, 20)));
    fields.extend(
        assets
            .iter()
            .flat_map(|asset| asset.descriptor(!mixes.is_empty())),
    );
    fields.extend(presentations.iter().map(|_| (0, 1)));
    let bits: u32 = fields.iter().map(|f| f.1).sum();
    let size = bits.div_ceil(8) + 2;
    let data: u32 = assets.iter().map(|asset| asset.data.len() as u32).sum();
    fields[4].0 = size - 1;
    fields[5].0 = size + data - 1;
    let mut out = seal(write(&fields), 5);
    assets.iter().for_each(|asset| out.extend(&asset.data));
    out
}
