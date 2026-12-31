//! Apple Lossless tracks of MP4, QuickTime, Matroska and CAF files.

use oc_alac::{Config, Decoder};

/// A track that is ready to decode.
pub struct Track<'a> {
    pub config: Config,
    pub container: &'static str,
    pub packets: Vec<&'a [u8]>,
    /// Samples per channel to drop at the start.
    pub skip: u64,
    /// Samples per channel to present after that, if the container says so.
    pub length: Option<u64>,
}

/// The first audio track of `data`, if that is Apple Lossless. `None` is for
/// files of other formats and codecs, which are not looked at any further.
pub fn find(data: &[u8]) -> Result<Option<Track<'_>>, String> {
    if oc_caf::is_caf(data) {
        return caf(data).map(Some);
    }
    if oc_mkv::is_mkv(data) {
        return mkv(data);
    }
    // QuickTime files can do without a `ftyp`.
    if matches!(
        data.get(4..8),
        Some(b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip")
    ) {
        return mp4(data);
    }
    Ok(None)
}

fn config(cookie: &[u8]) -> Result<Config, String> {
    Config::parse(cookie).map_err(|error| format!("ALAC cookie: {error}"))
}

fn caf(data: &[u8]) -> Result<Track<'_>, String> {
    let file = oc_caf::File::parse(data).map_err(|error| error.to_string())?;
    if &file.description.format != b"alac" {
        return Err(format!(
            "unsupported CAF audio format {}",
            oc_mp4::bytes::fourcc(&file.description.format)
        ));
    }
    Ok(Track {
        config: config(file.cookie)?,
        container: "CAF",
        packets: file.packets.iter().map(|packet| packet.data).collect(),
        skip: file.frames.map_or(0, |frames| frames.priming as u64),
        length: file.frames.map(|frames| frames.valid),
    })
}

fn mkv(data: &[u8]) -> Result<Option<Track<'_>>, String> {
    let movie = oc_mkv::Movie::open(data).map_err(|error| error.to_string())?;
    let Some(track) = movie.audio_track().filter(|t| t.codec_id == "A_ALAC") else {
        return Ok(None);
    };
    let config = config(track.codec_private)?;
    let index = movie.track_index(track.number);
    let samples = movie
        .samples
        .iter()
        .filter(|s| Some(s.track) == index && !s.discardable);
    Ok(Some(Track {
        packets: samples.map(|s| s.data).collect(),
        skip: rescale(
            track.codec_delay_ns,
            config.sample_rate as u64,
            1_000_000_000,
        ),
        length: None,
        container: "Matroska",
        config,
    }))
}

fn mp4(data: &[u8]) -> Result<Option<Track<'_>>, String> {
    let movie = oc_mp4::parse(data).map_err(|error| error.to_string())?;
    if movie.tracks.is_empty() {
        let first = data
            .get(movie.moov_offset as usize + 12..)
            .and_then(|moov| moov.get(..4));
        if first == Some(b"cmov") {
            return Err("unsupported: a compressed movie header".to_string());
        }
    }
    let Some(track) = movie.audio_track() else {
        return Ok(None);
    };
    let Some(entry) = track.sample_entry.as_ref().filter(|e| &e.fourcc == b"alac") else {
        return Ok(None);
    };
    let cookie = entry
        .alac_cookie
        .as_deref()
        .ok_or("the ALAC track has no cookie")?;
    let packets = track
        .sample_table()
        .into_iter()
        .map(|(offset, size)| {
            let start = usize::try_from(offset).ok()?;
            data.get(start..start.checked_add(size as usize)?)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or("a sample runs past the end of the file")?;
    if packets.is_empty() {
        return Err("the ALAC track has no samples (fragmented files are not supported)".into());
    }
    let config = config(cookie)?;
    let (skip, length) = presented(track, movie.timescale, config.sample_rate);
    Ok(Some(Track {
        config,
        container: "MP4",
        packets,
        skip,
        length,
    }))
}

/// The samples per channel to skip and to present, from the time table and the
/// edit list. These can count in ticks coarser than samples, so an end that is
/// less than a tick away from that of the track only got rounded.
fn presented(track: &oc_mp4::Track, movie_timescale: u32, rate: u32) -> (u64, Option<u64>) {
    let (scale, movie, rate) = (track.timescale as u64, movie_timescale as u64, rate as u64);
    if scale == 0 {
        return (0, None);
    }
    let held = rescale(track.sum_stts(), rate, scale);
    let edit = track.edit.unwrap_or_default();
    let skip = rescale(edit.start, rate, scale).min(held);
    let left = held - skip;
    if edit.duration > 0 && movie > 0 {
        let wanted = rescale(edit.duration, rate, movie);
        if left.saturating_sub(wanted) >= rate.div_ceil(movie).max(1) {
            return (skip, Some(wanted));
        }
    }
    (skip, (scale == rate).then_some(left))
}

/// `value * to / from`, rounded.
fn rescale(value: u64, to: u64, from: u64) -> u64 {
    let rounded = (value as u128 * to as u128 + from as u128 / 2) / from as u128;
    rounded.try_into().unwrap_or(u64::MAX)
}

impl Track<'_> {
    /// Decodes everything, handing the samples to `sink` packet by packet.
    /// Returns the samples per channel. After an error `sink` has had what
    /// came before it.
    pub fn decode(
        &self,
        mut sink: impl FnMut(&[i32]) -> std::io::Result<()>,
    ) -> Result<u64, String> {
        let channels = self.config.channels;
        let mut decoder = Decoder::new(self.config.clone());
        let mut samples = Vec::new();
        let mut skip = self.skip;
        let mut left = self.length.unwrap_or(u64::MAX);
        let mut total = 0;
        for (number, packet) in self.packets.iter().enumerate() {
            if left == 0 {
                break;
            }
            samples.clear();
            let frames = decoder
                .decode_packet(packet, &mut samples)
                .map_err(|error| format!("packet {number}: {error}"))?
                as u64;
            let from = skip.min(frames);
            let to = frames.min(from.saturating_add(left));
            skip -= from;
            left -= to - from;
            total += to - from;
            sink(&samples[from as usize * channels..to as usize * channels])
                .map_err(|error| error.to_string())?;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_cut_only_what_they_can_tell_apart() {
        let track = |scale: u32, start, duration| oc_mp4::Track {
            timescale: scale,
            stts: vec![(188, 4096 * scale / 48000)],
            edit: Some(oc_mp4::Edit { start, duration }),
            ..Default::default()
        };
        let check =
            |start, duration, ticks| presented(&track(48000, start, duration), ticks, 48000);
        // 770048 samples; the movie counts 80 of them at a time.
        assert_eq!(check(0, 9600, 600), (0, Some(768000)));
        assert_eq!(check(0, 9625, 600), (0, Some(770048)));
        assert_eq!(check(0, 9626, 600), (0, Some(770048)));
        assert_eq!(check(100, 0, 600), (100, Some(769948)));
        assert_eq!(check(1024, 5000, 48000), (1024, Some(5000)));
        assert_eq!(check(0, 770047, 48000), (0, Some(770047)));
        assert_eq!(check(u64::MAX, 5000, 48000), (770048, Some(0)));
        assert_eq!(check(0, u64::MAX, 1), (0, Some(770048)));
        // A track that does not count in samples does not know its last one.
        assert_eq!(presented(&track(48000, 0, 0), 600, 96000).1, None);
        assert_eq!(
            presented(&track(24000, 50, 9600), 600, 48000),
            (100, Some(768000))
        );
    }
}
