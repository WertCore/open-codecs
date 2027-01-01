//! The comment header of RFC 7845, for what it says about the loudness.

/// What should have the loudness of EBU R 128: the track alone, or the album it is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loudness {
    Track,
    Album,
}

impl Loudness {
    fn tag(self) -> &'static [u8] {
        match self {
            Loudness::Track => b"R128_TRACK_GAIN=",
            Loudness::Album => b"R128_ALBUM_GAIN=",
        }
    }

    /// The gain that a comment header has for it, for [`crate::Decoder::add_gain`].
    pub fn gain(self, header: &[u8]) -> Option<i16> {
        let mut rest = header.strip_prefix(b"OpusTags")?;
        string(&mut rest)?;
        let count = number(&mut rest)?;
        (0..count)
            .map_while(|_| string(&mut rest))
            .find_map(|comment| {
                let name = comment.get(..self.tag().len())?;
                let value = &comment[name.len()..];
                if !name.eq_ignore_ascii_case(self.tag()) || value.len() > 6 {
                    return None;
                }
                std::str::from_utf8(value).ok()?.parse().ok()
            })
    }
}

fn number(rest: &mut &[u8]) -> Option<usize> {
    let bytes = rest.get(..4)?;
    *rest = &rest[4..];
    Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize)
}

fn string<'a>(rest: &mut &'a [u8]) -> Option<&'a [u8]> {
    let size = number(rest)?;
    let string = rest.get(..size)?;
    *rest = &rest[size..];
    Some(string)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(comments: &[&str]) -> Vec<u8> {
        let mut header = b"OpusTags\x03\0\0\0abc".to_vec();
        header.extend((comments.len() as u32).to_le_bytes());
        for comment in comments {
            header.extend((comment.len() as u32).to_le_bytes());
            header.extend(comment.bytes());
        }
        header
    }

    #[test]
    fn the_gain_of_a_track_and_of_its_album() {
        let both = [
            "TITLE=x",
            "r128_track_gain=-573",
            "R128_ALBUM_GAIN=+00111",
            "",
        ];
        let mut both = header(&both);
        assert_eq!(Loudness::Track.gain(&both), Some(-573));
        assert_eq!(Loudness::Album.gain(&both), Some(111));
        // A list that is longer than the packet.
        both.truncate(both.len() - 10);
        assert_eq!(Loudness::Track.gain(&both), Some(-573));
        assert_eq!(Loudness::Album.gain(&both), None);
    }

    #[test]
    fn what_is_no_gain() {
        for value in ["", "1.5", " 12", "32768", "0000001", "-", "1\0"] {
            let header = header(&[&format!("R128_TRACK_GAIN={value}")]);
            assert_eq!(Loudness::Track.gain(&header), None, "{value}");
        }
        for header in [&b""[..], b"OpusTags", b"OpusTags\xff\xff\xff\xff"] {
            assert_eq!(Loudness::Track.gain(header), None);
        }
    }
}
