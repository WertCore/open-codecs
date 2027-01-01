//! Speaker positions and the order channels leave the decoder in.

use crate::extension::speaker::*;

/// The speakers of a Table 6-22 mask in coding order.
pub fn from_single_mask(mask: u32) -> Vec<u32> {
    (0..32)
        .map(|bit| mask & 1 << bit)
        .filter(|&s| s != 0)
        .collect()
}

/// The loudspeakers of each bit of Table 7-10.
const PAIRS: [&[u32]; 16] = [
    &[C],
    &[L, R],
    &[LS, RS],
    &[LFE1],
    &[CS],
    &[LH, RH],
    &[LSR, RSR],
    &[CH],
    &[OH],
    &[LC, RC],
    &[LW, RW],
    &[LSS, RSS],
    &[LFE2],
    &[LHS, RHS],
    &[CHR],
    &[LHR, RHR],
];

/// The speakers of a Table 7-10 mask in its order.
pub fn from_pair_mask(mask: u32) -> Vec<u32> {
    let bits = (0..16).filter(|bit| mask >> bit & 1 != 0);
    bits.flat_map(|bit| PAIRS[bit]).copied().collect()
}

/// The place of a speaker in the order of Table 7-10.
pub fn pair_place(speaker: u32) -> usize {
    let mut all = PAIRS.iter().copied().flatten();
    all.position(|&s| s == speaker).unwrap_or(usize::MAX)
}

/// Whether two names stand for the same loudspeaker: a layout with side and
/// rear surrounds calls the surrounds of a 5.1 layout side surrounds.
pub fn same_place(a: u32, b: u32) -> bool {
    a == b || matches!((a, b), (LS, LSS) | (LSS, LS) | (RS, RSS) | (RSS, RS))
}

/// Core channels by `AMODE` (Table 5-4). Where there are two surround channels on
/// each side, the first is taken for the one beside the listener.
pub fn core_speakers(arrangement: u8) -> &'static [u32] {
    match arrangement {
        0 => &[C],
        1..=4 => &[L, R],
        5 => &[C, L, R],
        6 => &[L, R, CS],
        7 => &[C, L, R, CS],
        8 => &[L, R, LS, RS],
        9 => &[C, L, R, LS, RS],
        10 => &[LC, RC, L, R, LS, RS],
        11 => &[C, L, R, LSR, RSR, OH],
        12 => &[C, CS, L, R, LSR, RSR],
        13 => &[LC, C, RC, L, R, LS, RS],
        14 => &[LC, RC, L, R, LSS, LSR, RSS, RSR],
        15 => &[LC, C, RC, L, R, LS, CS, RS],
        _ => &[],
    }
}

/// The `WAVEFORMATEXTENSIBLE` channel bit of a speaker, where one exists.
fn wave_bit(speaker: u32) -> Option<u32> {
    Some(match speaker {
        L => 0x1,
        R => 0x2,
        C => 0x4,
        LFE1 => 0x8,
        LSR => 0x10,
        RSR => 0x20,
        LC => 0x40,
        RC => 0x80,
        CS => 0x100,
        LS | LSS => 0x200,
        RS | RSS => 0x400,
        OH => 0x800,
        LH => 0x1000,
        CH => 0x2000,
        RH => 0x4000,
        LHR => 0x8000,
        CHR => 0x1_0000,
        RHR => 0x2_0000,
        _ => return None,
    })
}

/// Output order of the coded channels, and the channel mask it stands for.
///
/// The order is that of the `WAVE` channel bits, which all crates here use
/// (L, R, C, LFE, surrounds). Speakers without a bit come last, and the mask
/// is then 0 (unspecified).
pub fn output_order(speakers: &[u32]) -> (Vec<usize>, u32) {
    let mut order: Vec<usize> = (0..speakers.len()).collect();
    order.sort_by_key(|&index| wave_bit(speakers[index]).unwrap_or(u32::MAX));
    let bits: Option<Vec<u32>> = speakers.iter().map(|&s| wave_bit(s)).collect();
    let mask = bits.map_or(0, |bits| bits.iter().fold(0, |mask, bit| mask | bit));
    let distinct = mask.count_ones() as usize == speakers.len();
    // A single channel is mono, not a centre speaker with others missing.
    (order, if distinct { mask } else { 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surround_channels_come_out_in_wave_order() {
        let mut speakers = core_speakers(9).to_vec();
        speakers.push(LFE1);
        // Coded C, L, R, Ls, Rs, LFE.
        assert_eq!(output_order(&speakers), (vec![1, 2, 0, 5, 3, 4], 0x60f));
        // C, L, R, LFE, Lsr, Rsr, Lss, Rss: a 7.1 layout.
        assert_eq!(
            output_order(&from_single_mask(0x7a7)),
            (vec![1, 2, 0, 3, 4, 5, 6, 7], 0x63f)
        );
        // Side surrounds under both of their names have no mask.
        assert_eq!(output_order(&[LS, RS, LSS, RSS]).1, 0);
        assert_eq!(from_single_mask(0x180), [LSR, RSR]);
        assert_eq!(output_order(&[C, LW]), (vec![0, 1], 0));
    }
}
