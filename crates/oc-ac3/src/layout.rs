//! Which channels there are, in which order they come out, and how they are mixed
//! for fewer speakers (clauses 6.8, E.1.3.1.8 and E.2.8).

use crate::header::{Header, MixLevels};
use crate::{Error, Result};

/// Where a channel belongs, in the order that WAVE files have, and after that what
/// these have no place for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Speaker {
    Left,
    Right,
    Center,
    Lfe,
    LeftRear,
    RightRear,
    LeftOfCenter,
    RightOfCenter,
    /// Also the only surround channel, if there is just one.
    BackCenter,
    LeftSurround,
    RightSurround,
    Top,
    LeftTopFront,
    CenterTopFront,
    RightTopFront,
    LeftTopSurround,
    RightTopSurround,
    LeftDirect,
    RightDirect,
    LeftWide,
    RightWide,
    SecondLfe,
}

use Speaker::*;

/// The most channels of a programme (clause E.2.8.2).
pub const MAX_CHANNELS: usize = 16;

/// The speakers that the coded channels are for, by `acmod`.
fn of_mode(mode: u8) -> &'static [Speaker] {
    match mode {
        0 | 2 => &[Left, Right],
        1 => &[Center],
        3 => &[Left, Center, Right],
        4 => &[Left, Right, BackCenter],
        5 => &[Left, Center, Right, BackCenter],
        6 => &[Left, Right, LeftSurround, RightSurround],
        _ => &[Left, Center, Right, LeftSurround, RightSurround],
    }
}

/// The same for the bits of `chanmap` from the highest on (Table E.1.4).
const MAP: [&[Speaker]; 16] = [
    &[Left],
    &[Center],
    &[Right],
    &[LeftSurround],
    &[RightSurround],
    &[LeftOfCenter, RightOfCenter],
    &[LeftRear, RightRear],
    &[BackCenter],
    &[Top],
    &[LeftDirect, RightDirect],
    &[LeftWide, RightWide],
    &[LeftTopFront, RightTopFront],
    &[CenterTopFront],
    &[LeftTopSurround, RightTopSurround],
    &[SecondLfe],
    &[Lfe],
];

/// The speakers for the coded channels of a frame with their places in it, or `None`
/// if its map has another number of channels.
fn of_frame(header: &Header) -> Option<Vec<(Speaker, usize)>> {
    let full = header.full_channels();
    let place = |channel: usize| {
        if channel < full {
            channel
        } else {
            crate::frame::LFE
        }
    };
    let speakers: Vec<Speaker> = match header.channel_map {
        Some(map) => {
            let bits = (0..16).filter(|bit| map >> (15 - bit) & 1 != 0);
            bits.flat_map(|bit| MAP[bit]).copied().collect()
        }
        None => {
            let lfe = header.lfe.then_some(Lfe);
            of_mode(header.mode).iter().copied().chain(lfe).collect()
        }
    };
    let is_right = speakers.len() == header.channels();
    is_right.then(|| speakers.into_iter().zip((0..).map(place)).collect())
}

/// The speakers of a unit in the order in which they come out, each with its
/// substream and the channel of that.
pub fn of_unit<'a>(
    headers: impl IntoIterator<Item = &'a Header>,
) -> Result<Vec<(Speaker, (usize, usize))>> {
    let mut places: Vec<(Speaker, (usize, usize))> = Vec::new();
    for (substream, header) in headers.into_iter().enumerate() {
        let speakers = of_frame(header).ok_or(Error::Malformed("a wrong number of channels"))?;
        for (speaker, channel) in speakers {
            // What dependent substreams have replaces what was there (clause E.2.8.2).
            places.retain(|place| place.0 != speaker);
            places.push((speaker, (substream, channel)));
        }
    }
    if places.len() > MAX_CHANNELS {
        return Err(Error::Malformed("more than 16 channels"));
    }
    places.sort();
    Ok(places)
}

/// The bits of `dwChannelMask` for these speakers, without those that it cannot name.
pub fn channel_mask(speakers: &[Speaker]) -> u32 {
    // Surround channels are at the back, as players expect, unless others are there.
    let with_back = speakers.iter().any(|s| matches!(s, LeftRear | BackCenter));
    let bit = |speaker: &Speaker| match speaker {
        Left => 0x1,
        Right => 0x2,
        Center => 0x4,
        Lfe => 0x8,
        LeftRear => 0x10,
        RightRear => 0x20,
        LeftOfCenter => 0x40,
        RightOfCenter => 0x80,
        BackCenter => 0x100,
        LeftSurround if !with_back => 0x10,
        RightSurround if !with_back => 0x20,
        LeftSurround => 0x200,
        RightSurround => 0x400,
        Top => 0x800,
        LeftTopFront => 0x1000,
        CenterTopFront => 0x2000,
        RightTopFront => 0x4000,
        LeftTopSurround => 0x8000,
        RightTopSurround => 0x20000,
        LeftDirect | RightDirect | LeftWide | RightWide | SecondLfe => 0,
    };
    speakers.iter().map(bit).sum()
}

/// How much of each coded channel an output has.
pub type Row = [f32; MAX_CHANNELS];

const THREE_DB: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// The matrix from the speakers `from` to `to`. What has a speaker goes there and
/// nowhere else. The others are spread as in the general procedure (clause 6.8.1),
/// and then all become quieter until nothing can be too loud.
pub fn mix(from: &[Speaker], to: &[Speaker], levels: &MixLevels) -> Vec<Row> {
    if to == [Center] && from != [Center] {
        // By way of stereo (clause 6.8.2).
        let pair = mix(from, &[Left, Right], levels);
        let mut row = [0.0; MAX_CHANNELS];
        for (channel, sum) in row.iter_mut().enumerate() {
            *sum = pair[0][channel] + pair[1][channel];
        }
        return normalized(vec![row]);
    }
    let mut rows = vec![[0.0; MAX_CHANNELS]; to.len()];
    for (channel, &speaker) in from.iter().enumerate() {
        let places = match to.contains(&speaker) {
            true => [(speaker, 1.0), (speaker, 0.0)],
            false => spread(speaker, from == [Center], to, levels),
        };
        for (row, speaker) in rows.iter_mut().zip(to) {
            let of_row = places.iter().filter(|(place, _)| place == speaker);
            row[channel] = of_row.map(|(_, gain)| gain).sum();
        }
    }
    normalized(rows)
}

/// Where a channel goes that has no speaker, and how loud.
fn spread(
    speaker: Speaker,
    is_mono: bool,
    to: &[Speaker],
    levels: &MixLevels,
) -> [(Speaker, f32); 2] {
    let both = |gain| [(Left, gain), (Right, gain)];
    let has = |speaker| to.contains(&speaker);
    let (center, surround) = levels.stereo;
    // One side only. Behind, that is the surround channel if there is one.
    let side = |front, back| match () {
        _ if has(back) => [(back, 1.0), (back, 0.0)],
        _ if has(BackCenter) => [(BackCenter, THREE_DB), (back, 0.0)],
        _ => [(front, surround), (back, 0.0)],
    };
    match speaker {
        Center if is_mono => both(THREE_DB),
        Center => both(center),
        BackCenter | Top if has(LeftSurround) => {
            [(LeftSurround, THREE_DB), (RightSurround, THREE_DB)]
        }
        BackCenter | Top => both(THREE_DB * surround),
        CenterTopFront => both(THREE_DB),
        LeftSurround | LeftRear | LeftDirect | LeftTopSurround => side(Left, LeftSurround),
        RightSurround | RightRear | RightDirect | RightTopSurround => side(Right, RightSurround),
        Left | LeftOfCenter | LeftWide | LeftTopFront => [(Left, 1.0), (Left, 0.0)],
        Right | RightOfCenter | RightWide | RightTopFront => [(Right, 1.0), (Right, 0.0)],
        Lfe if to == [Left, Right] => both(levels.lfe.unwrap_or(0.0)),
        Lfe | SecondLfe => both(0.0),
    }
}

/// Stereo from which a surround decoder can make center and surround again (Lt/Rt).
pub fn mix_for_matrix(from: &[Speaker], levels: &MixLevels) -> Vec<Row> {
    let mut rows = mix(from, &[Left, Right], levels);
    let (center, surround) = levels.matrix;
    let mut has_surround = false;
    for (channel, speaker) in from.iter().enumerate() {
        let (left, right) = match speaker {
            Left => (1.0, 0.0),
            Right => (0.0, 1.0),
            Center if from.len() > 1 => (center, center),
            LeftSurround | RightSurround | BackCenter => (-surround, surround),
            Lfe => [levels.lfe.unwrap_or(0.0); 2].into(),
            _ => continue,
        };
        has_surround |= left < 0.0;
        (rows[0][channel], rows[1][channel]) = (left, right);
    }
    if !has_surround {
        return mix(from, &[Left, Right], levels);
    }
    normalized(rows)
}

fn normalized(mut rows: Vec<Row>) -> Vec<Row> {
    let loudness = |row: &Row| row.iter().map(|gain| gain.abs()).sum::<f32>();
    let most = rows.iter().map(loudness).fold(1.0, f32::max);
    rows.iter_mut().flatten().for_each(|gain| *gain /= most);
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIVE_ONE: [Speaker; 6] = [Left, Right, Center, Lfe, LeftSurround, RightSurround];

    #[test]
    fn stereo_is_scaled_to_the_worst_case() {
        let rows = mix(&FIVE_ONE, &[Left, Right], &MixLevels::default());
        // Table 6.31
        for (gain, expected) in rows[0]
            .into_iter()
            .zip([0.4142, 0.0, 0.2929, 0.0, 0.2929, 0.0])
        {
            assert!((gain - expected).abs() < 1e-4, "{rows:?}");
        }
        let rows = mix_for_matrix(&FIVE_ONE, &MixLevels::default());
        // Table 6.32
        let expected = [0.3204, 0.0, 0.2265, 0.0, -0.2265, -0.2265];
        for (gain, expected) in rows[0].into_iter().zip(expected) {
            assert!((gain - expected).abs() < 1e-4, "{rows:?}");
        }
    }

    #[test]
    fn what_has_a_speaker_stays_as_it_is() {
        let rows = mix(&[Left, Center, Right], &FIVE_ONE, &MixLevels::default());
        let ones: Vec<usize> = rows
            .iter()
            .flatten()
            .enumerate()
            .filter(|(_, &gain)| gain != 0.0)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(ones, [0, 16 + 2, 32 + 1]);
        let mono = mix(&[Center], &[Left, Right], &MixLevels::default());
        assert_eq!((mono[0][0], mono[1][0]), (THREE_DB, THREE_DB));
        let mono = mix(&[Left, Right], &[Center], &MixLevels::default());
        assert_eq!(mono[0][..3], [0.5, 0.5, 0.0]);
    }

    #[test]
    fn masks_are_those_of_wave_files() {
        assert_eq!(channel_mask(&FIVE_ONE), 0x3f);
        let mut seven = FIVE_ONE.to_vec();
        seven.extend([LeftRear, RightRear]);
        assert_eq!(channel_mask(&seven), 0x63f);
    }
}
