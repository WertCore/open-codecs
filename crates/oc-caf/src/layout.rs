//! Which speaker a channel is for.

/// A `kAudioChannelLabel` of CoreAudio. The first 18 are the speakers of a WAVE
/// file in the order of its `dwChannelMask`.
pub type Label = u32;

const LEFT_SURROUND: Label = 5;
const RIGHT_SURROUND: Label = 6;
const MONO: Label = 42;

/// The layouts that a tag stands for, as `CoreAudioBaseTypes.h` documents them
/// and `kAudioFormatProperty_ChannelLayoutForTag` gives them. Left out are those
/// without speakers: microphones, headphones, Ambisonics and discrete channels.
#[rustfmt::skip]
const LAYOUTS: &[(u32, &[Label])] = &[
    (0x640001, &[42]),
    (0x650002, &[1, 2]),
    (0x670002, &[38, 39]),
    (0x6c0004, &[1, 2, 5, 6]),
    (0x6d0005, &[1, 2, 5, 6, 3]),
    (0x6e0006, &[1, 2, 5, 6, 3, 9]),
    (0x6f0008, &[1, 2, 5, 6, 3, 9, 35, 36]),
    (0x700008, &[1, 2, 5, 6, 13, 15, 52, 54]),
    (0x710003, &[1, 2, 3]),
    (0x720003, &[3, 1, 2]),
    (0x730004, &[1, 2, 3, 9]),
    (0x740004, &[3, 1, 2, 9]),
    (0x750005, &[1, 2, 3, 5, 6]),
    (0x760005, &[1, 2, 5, 6, 3]),
    (0x770005, &[1, 3, 2, 5, 6]),
    (0x780005, &[3, 1, 2, 5, 6]),
    (0x790006, &[1, 2, 3, 4, 5, 6]),
    (0x7a0006, &[1, 2, 5, 6, 3, 4]),
    (0x7b0006, &[1, 3, 2, 5, 6, 4]),
    (0x7c0006, &[3, 1, 2, 5, 6, 4]),
    (0x7d0007, &[1, 2, 3, 4, 5, 6, 9]),
    (0x7e0008, &[1, 2, 3, 4, 5, 6, 7, 8]),
    (0x7f0008, &[3, 7, 8, 1, 2, 5, 6, 4]),
    (0x800008, &[1, 2, 3, 4, 5, 6, 33, 34]),
    (0x810008, &[1, 2, 5, 6, 3, 4, 7, 8]),
    (0x820008, &[1, 2, 3, 4, 5, 6, 38, 39]),
    (0x830003, &[1, 2, 9]),
    (0x840004, &[1, 2, 5, 6]),
    (0x850003, &[1, 2, 4]),
    (0x860004, &[1, 2, 4, 9]),
    (0x870005, &[1, 2, 4, 5, 6]),
    (0x880004, &[1, 2, 3, 4]),
    (0x890005, &[1, 2, 3, 4, 9]),
    (0x8a0005, &[1, 2, 5, 6, 4]),
    (0x8b0006, &[1, 2, 5, 6, 3, 9]),
    (0x8c0007, &[1, 2, 5, 6, 3, 33, 34]),
    (0x8d0006, &[3, 1, 2, 5, 6, 9]),
    (0x8e0007, &[3, 1, 2, 5, 6, 9, 4]),
    (0x8f0007, &[3, 1, 2, 5, 6, 33, 34]),
    (0x900008, &[3, 1, 2, 5, 6, 33, 34, 9]),
    (0x910010, &[1, 2, 3, 14, 10, 11, 5, 6, 13, 15, 35, 36, 44, 9, 4, 37]),
    (0x920015, &[1, 2, 3, 14, 10, 11, 5, 6, 13, 15, 35, 36, 44, 9, 4, 37, 7, 8, 40, 41, 45]),
    (0x940007, &[1, 2, 5, 6, 3, 7, 8]),
    (0x950002, &[3, 4]),
    (0x960003, &[1, 3, 2]),
    (0x970004, &[1, 3, 2, 9]),
    (0x980004, &[1, 3, 2, 4]),
    (0x990004, &[1, 2, 9, 4]),
    (0x9a0005, &[1, 3, 2, 9, 4]),
    (0x9b0006, &[1, 3, 2, 5, 6, 9]),
    (0x9c0007, &[1, 3, 2, 5, 6, 33, 34]),
    (0x9d0007, &[1, 3, 2, 5, 6, 4, 9]),
    (0x9e0007, &[1, 3, 2, 5, 6, 4, 12]),
    (0x9f0007, &[1, 3, 2, 5, 6, 4, 14]),
    (0xa00008, &[1, 3, 2, 5, 6, 4, 33, 34]),
    (0xa10008, &[1, 3, 2, 5, 6, 4, 7, 8]),
    (0xa20008, &[1, 3, 2, 5, 6, 4, 10, 11]),
    (0xa30008, &[1, 3, 2, 5, 6, 4, 35, 36]),
    (0xa40008, &[1, 3, 2, 5, 6, 4, 13, 15]),
    (0xa50008, &[1, 3, 2, 5, 6, 4, 9, 12]),
    (0xa60008, &[1, 3, 2, 5, 6, 4, 9, 14]),
    (0xa70008, &[1, 3, 2, 5, 6, 4, 12, 14]),
    (0xa80004, &[3, 1, 2, 4]),
    (0xa90005, &[3, 1, 2, 9, 4]),
    (0xaa0006, &[7, 8, 1, 2, 5, 6]),
    (0xab0006, &[3, 1, 2, 33, 34, 12]),
    (0xac0006, &[3, 9, 1, 2, 33, 34]),
    (0xad0007, &[7, 8, 1, 2, 5, 6, 4]),
    (0xae0007, &[3, 1, 2, 33, 34, 12, 4]),
    (0xaf0007, &[3, 9, 1, 2, 33, 34, 4]),
    (0xb00007, &[7, 3, 8, 1, 2, 5, 6]),
    (0xb10008, &[7, 3, 8, 1, 2, 5, 6, 4]),
    (0xb20008, &[7, 8, 1, 2, 5, 6, 33, 34]),
    (0xb30008, &[7, 3, 8, 1, 2, 5, 9, 6]),
    (0xb40009, &[7, 8, 1, 2, 5, 6, 33, 34, 4]),
    (0xb50009, &[7, 3, 8, 1, 2, 5, 9, 6, 4]),
    (0xb60007, &[3, 1, 2, 5, 6, 4, 9]),
    (0xb70008, &[3, 1, 2, 5, 6, 33, 34, 4]),
    (0xb80008, &[3, 1, 2, 5, 6, 4, 13, 15]),
    (0xb90004, &[1, 2, 33, 34]),
    (0xba0005, &[1, 2, 3, 33, 34]),
    (0xbb0006, &[1, 2, 3, 4, 33, 34]),
    (0xbc0007, &[1, 2, 3, 4, 9, 5, 6]),
    (0xbd0008, &[1, 2, 3, 4, 33, 34, 5, 6]),
    (0xc0000c, &[1, 2, 3, 4, 5, 6, 33, 34, 13, 15, 52, 54]),
    (0xc10010, &[1, 2, 3, 4, 5, 6, 33, 34, 35, 36, 13, 15, 49, 51, 52, 54]),
    (0xc20008, &[1, 2, 3, 4, 5, 6, 49, 51]),
    (0xc3000a, &[1, 2, 3, 4, 5, 6, 13, 15, 52, 54]),
    (0xc4000a, &[1, 2, 3, 4, 5, 6, 33, 34, 49, 51]),
    (0xc50004, &[1, 2, 9, 3]),
    (0xc60006, &[1, 2, 5, 6, 9, 3]),
    (0xc70007, &[1, 2, 5, 6, 9, 3, 4]),
    (0xc80007, &[1, 3, 2, 5, 9, 6, 4]),
    (0xc90008, &[1, 2, 5, 6, 33, 34, 3, 4]),
    (0xca000c, &[1, 2, 33, 34, 5, 6, 3, 4, 13, 15, 52, 54]),
    (0xcb000e, &[1, 2, 33, 34, 5, 6, 3, 4, 13, 15, 49, 51, 52, 54]),
    (0xd40005, &[1, 3, 2, 33, 34]),
    (0xd50006, &[1, 3, 2, 33, 34, 4]),
    (0xd60007, &[1, 3, 2, 5, 6, 9, 4]),
    (0xd70008, &[1, 3, 2, 5, 6, 33, 34, 4]),
    (0xd80005, &[1, 2, 33, 34, 3]),
    (0xd90006, &[1, 2, 33, 34, 3, 4]),
    (0xda0007, &[1, 2, 5, 6, 3, 9, 4]),
    (0xdb0008, &[1, 2, 33, 34, 5, 6, 3, 4]),
];

/// The channels of a file in their order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The `kAudioChannelLayoutTag`.
    pub tag: u32,
    /// The speaker of each channel, or nothing for a tag without speakers.
    pub labels: Vec<Label>,
}

impl Layout {
    /// Reads the content of a `chan` chunk, or nothing if that is too short.
    pub(crate) fn parse(body: &[u8]) -> Option<Layout> {
        let word = |at| super::be32(body, at);
        let (tag, bitmap, count) = (word(0)?, word(4)?, word(8)?);
        let labels = match tag {
            // Descriptions: a label, flags and three coordinates each.
            0 => (0..(count as usize).min(body.len() / 20))
                .map_while(|i| word(12 + 20 * i))
                .collect(),
            0x1_0000 => (1..=32)
                .filter(|label| bitmap >> (label - 1) & 1 != 0)
                .collect(),
            _ => Layout::of_tag(tag).to_vec(),
        };
        Some(Layout { tag, labels })
    }

    fn of_tag(tag: u32) -> &'static [Label] {
        let found = LAYOUTS.iter().find(|(known, _)| *known == tag);
        found.map_or(&[], |(_, labels)| labels)
    }

    /// The `dwChannelMask` of a WAVE file with these channels, and for each of
    /// its channels which one of these it is. WAVE files have their channels in
    /// the order of the mask. `None` if a channel has no speaker there, or two
    /// have the same.
    pub fn wave_order(&self) -> Option<(u32, Vec<usize>)> {
        let has = |label| self.labels.contains(&label);
        // CoreAudio's surround channels are behind the listener in quadraphony
        // and 5.1, and at the sides if anything else is there.
        let sides = (7..=9).chain(33..=34).any(has);
        let bit = |label| match label {
            LEFT_SURROUND | RIGHT_SURROUND if sides => Some(label + 4),
            1..=18 => Some(label - 1),
            // The rear surround channels of 7.1.
            33 | 34 => Some(label - 29),
            MONO => Some(2),
            // Above the listener, on the left and right as at the back.
            52..=54 => Some(label - 37),
            _ => None,
        };
        let bits: Option<Vec<u32>> = self.labels.iter().map(|&label| bit(label)).collect();
        let bits = bits?;
        let mask = bits.iter().fold(0u32, |mask, bit| mask | 1 << bit);
        if mask.count_ones() as usize != bits.len() {
            return None;
        }
        let mut order: Vec<usize> = (0..bits.len()).collect();
        order.sort_by_key(|&channel| bits[channel]);
        Some((mask, order))
    }

    /// The short names of the speakers, as in `L R C LFE Ls Rs`.
    pub fn names(&self) -> String {
        let name = |&label: &Label| match label {
            1 => "L",
            2 => "R",
            3 | MONO => "C",
            4 => "LFE",
            5 => "Ls",
            6 => "Rs",
            7 => "Lc",
            8 => "Rc",
            9 => "Cs",
            10 => "Lsd",
            11 => "Rsd",
            12 => "Ts",
            13 => "Vhl",
            14 => "Vhc",
            15 => "Vhr",
            16 | 52 => "Ltr",
            17 | 53 => "Ctr",
            18 | 54 => "Rtr",
            33 => "Rls",
            34 => "Rrs",
            35 => "Lw",
            36 => "Rw",
            37 => "LFE2",
            49 => "Ltm",
            51 => "Rtm",
            _ => "?",
        };
        let names: Vec<&str> = self.labels.iter().map(name).collect();
        names.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(tag: u32) -> Option<(u32, Vec<usize>)> {
        let labels = Layout::of_tag(tag).to_vec();
        Layout { tag, labels }.wave_order()
    }

    #[test]
    fn every_tag_has_as_many_speakers_as_it_says() {
        for (tag, labels) in LAYOUTS {
            assert_eq!(labels.len() as u32, tag & 0xffff, "{tag:x}");
            assert_eq!(LAYOUTS.iter().filter(|(other, _)| other == tag).count(), 1);
        }
    }

    #[test]
    fn masks_and_orders_of_wave_files() {
        // L R C LFE Ls Rs, and C L R Ls Rs LFE.
        assert_eq!(order(121 << 16 | 6), Some((0x3f, vec![0, 1, 2, 3, 4, 5])));
        assert_eq!(order(124 << 16 | 6), Some((0x3f, vec![1, 2, 0, 5, 3, 4])));
        // C L R Ls Rs Cs LFE, and C Lc Rc L R Ls Rs LFE: those of ALAC.
        assert_eq!(
            order(142 << 16 | 7),
            Some((0x70f, vec![1, 2, 0, 6, 5, 3, 4]))
        );
        assert_eq!(
            order(127 << 16 | 8),
            Some((0x6cf, vec![3, 4, 0, 7, 1, 2, 5, 6]))
        );
        // L R C LFE Ls Rs Rls Rrs, and what the header calls WAVE_7_1.
        assert_eq!(
            order(128 << 16 | 8),
            Some((0x63f, vec![0, 1, 2, 3, 6, 7, 4, 5]))
        );
        assert_eq!(order(189 << 16 | 8), Some((0x63f, (0..8).collect())));
        assert_eq!(order(100 << 16 | 1), Some((4, vec![0])));
        // Wide speakers and middle heights have no place there.
        assert_eq!(order(163 << 16 | 8), None);
        assert_eq!(order(194 << 16 | 8), None);
        // Two of the same.
        let labels = vec![1, 1];
        assert_eq!(Layout { tag: 0, labels }.wave_order(), None);
    }

    #[test]
    fn layouts_without_a_tag() {
        let words = |words: &[u32]| {
            words
                .iter()
                .flat_map(|w| w.to_be_bytes())
                .collect::<Vec<_>>()
        };
        let bitmap = Layout::parse(&words(&[0x1_0000, 0x60f, 0])).unwrap();
        assert_eq!(bitmap.names(), "L R C LFE Lsd Rsd");
        assert_eq!(bitmap.wave_order(), Some((0x60f, (0..6).collect())));
        let one = |label| [label, 0, 0, 0, 0];
        let body = [&[0, 0, 2][..], &one(2), &one(1)].concat();
        let described = Layout::parse(&words(&body)).unwrap();
        assert_eq!(
            (described.names(), described.wave_order()),
            ("R L".into(), Some((3, vec![1, 0])))
        );
        // More descriptions than there are, and none of the chunk.
        let body = [&[0, 0, u32::MAX][..], &one(3)].concat();
        assert_eq!(Layout::parse(&words(&body)).unwrap().labels, [3]);
        assert_eq!(Layout::parse(&[0; 11]), None);
    }
}
