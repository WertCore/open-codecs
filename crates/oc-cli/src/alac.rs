//! Apple Lossless tracks of MP4, QuickTime, Matroska and CAF files.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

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
    let track = if oc_caf::is_caf(data) {
        Some(caf(data)?)
    } else if oc_mkv::is_mkv(data) {
        mkv(data)?
    } else if is_mp4(data) {
        mp4(data)?
    } else {
        None
    };
    // The packets of an MP4 file can be anywhere, so its table could name the
    // same ones over and over, and a small file hold endless audio.
    let size = |track: &Track| track.packets.iter().map(|p| p.len() as u64).sum::<u64>();
    if track.as_ref().map_or(0, size) > data.len() as u64 {
        return Err("the packets of the ALAC track are larger than the file".into());
    }
    Ok(track)
}

/// QuickTime files can do without a `ftyp`.
fn is_mp4(data: &[u8]) -> bool {
    matches!(
        data.get(4..8),
        Some(b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free" | b"skip")
    )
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
    // A pause has no media. Lists with more than one other edit are not modelled.
    let mut edits = track.edit_list.iter().filter(|edit| edit.media_time >= 0);
    let edit = match (edits.next(), edits.next()) {
        (Some(&edit), None) => edit,
        _ => oc_mp4::Edit::default(),
    };
    let skip = rescale(edit.media_time as u64, rate, scale).min(held);
    let left = held - skip;
    if edit.segment_duration > 0 && movie > 0 {
        let wanted = rescale(edit.segment_duration, rate, movie);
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
    /// The most samples per channel there can be: what the container says, but
    /// no more than the packets have room for.
    pub fn most_frames(&self) -> u64 {
        let room = self.packets.len() as u64 * self.config.frame_length as u64;
        self.length.unwrap_or(u64::MAX).min(room)
    }

    /// Decodes everything, handing the samples to `sink` packet by packet.
    /// Returns the samples per channel. After an error `sink` has had what
    /// came before it.
    pub fn decode(
        &self,
        mut sink: impl FnMut(&[i32]) -> Result<(), String>,
    ) -> Result<u64, String> {
        let channels = self.config.channels;
        let mut decoder = Decoder::new(self.config.clone());
        let mut samples = Vec::new();
        let mut skip = self.skip;
        let mut left = self.most_frames();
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
            sink(&samples[from as usize * channels..to as usize * channels])?;
        }
        Ok(total)
    }

    /// Decodes into a WAVE file of the bit depth of the stream, or with `raw`
    /// into floats. Returns the samples per channel. After an error there is no
    /// file.
    pub fn write(&self, path: &Path, raw: bool) -> Result<u64, String> {
        let mut output = Output::new(&self.config, raw);
        if self.length.is_some() {
            // Audio that is too long is an error before writing any of it. If
            // the container has the length wrong, `add` notices on the way.
            let samples = self.most_frames() * self.config.channels as u64;
            Output::new(&self.config, raw).add(samples)?;
        }
        let failed = |error: std::io::Error| format!("{}: {error}", path.display());
        let create = |header: &[u8]| -> std::io::Result<BufWriter<File>> {
            let mut file = BufWriter::new(File::create(path)?);
            // Not a WAVE file until it is complete.
            file.write_all(&vec![0; header.len()])?;
            Ok(file)
        };
        // Not before the first packet turned out to be good.
        let mut file: Option<BufWriter<File>> = None;
        let result = self
            .decode(|samples| {
                output.pack(samples)?;
                let file = match &mut file {
                    Some(file) => file,
                    none => none.insert(create(&output.header()?).map_err(failed)?),
                };
                file.write_all(&output.bytes).map_err(failed)
            })
            .and_then(|frames| {
                let header = output.header()?;
                let file = match &mut file {
                    Some(file) => file,
                    none => none.insert(create(&header).map_err(failed)?),
                };
                let padding = &[0][..(output.written % 2) as usize];
                file.write_all(padding)
                    .and_then(|()| file.seek(SeekFrom::Start(0)))
                    .and_then(|_| file.write_all(&header))
                    .and_then(|()| file.flush())
                    .map_err(failed)?;
                Ok(frames)
            });
        if result.is_err() && file.take().is_some() && path.is_file() {
            std::fs::remove_file(path).map_err(failed)?;
        }
        result
    }
}

/// Counts and converts what goes into a file.
struct Output<'a> {
    config: &'a Config,
    raw: bool,
    /// Bytes of samples so far.
    written: u64,
    bytes: Vec<u8>,
}

impl<'a> Output<'a> {
    fn new(config: &'a Config, raw: bool) -> Output<'a> {
        Output {
            config,
            raw,
            written: 0,
            bytes: Vec::new(),
        }
    }

    /// The header of a WAVE file with what is written so far, or nothing.
    fn header(&self) -> Result<Vec<u8>, String> {
        if self.raw {
            return Ok(Vec::new());
        }
        let c = self.config;
        let mask = c.channel_mask();
        oc_wav::pcm_header(
            c.channels as u16,
            c.sample_rate,
            c.bit_depth,
            mask,
            self.written,
        )
        .map_err(|error| error.to_string())
    }

    /// Counts `samples` more, or fails if the file cannot have that many.
    fn add(&mut self, samples: u64) -> Result<(), String> {
        let size = if self.raw {
            4
        } else {
            self.config.bit_depth.div_ceil(8) as u64
        };
        let grown = samples
            .checked_mul(size)
            .and_then(|bytes| self.written.checked_add(bytes));
        self.written = grown.ok_or("the audio is too long")?;
        self.header().map(|_| ())
    }

    /// Turns `samples` into the next `bytes` of the file.
    fn pack(&mut self, samples: &[i32]) -> Result<(), String> {
        self.add(samples.len() as u64)?;
        self.bytes.clear();
        if self.raw {
            let scale = 1.0 / (1u64 << (self.config.bit_depth - 1)) as f32;
            let floats = samples.iter().map(|&s| s as f32 * scale);
            self.bytes.extend(floats.flat_map(f32::to_le_bytes));
        } else {
            oc_wav::pack_pcm(samples, self.config.bit_depth, &mut self.bytes);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_cut_only_what_they_can_tell_apart() {
        let edit = |media_time, segment_duration| oc_mp4::Edit {
            segment_duration,
            media_time,
            ..Default::default()
        };
        let pause = edit(-1, 100);
        let track = |scale: u32, start, duration| oc_mp4::Track {
            timescale: scale,
            stts: vec![(188, 4096 * scale / 48000)],
            edit_list: vec![pause, edit(start, duration)],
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
        assert_eq!(check(i64::MAX, 5000, 48000), (770048, Some(0)));
        assert_eq!(check(0, u64::MAX, 1), (0, Some(770048)));
        // A track that does not count in samples does not know its last one.
        assert_eq!(presented(&track(48000, 0, 0), 600, 96000).1, None);
        assert_eq!(
            presented(&track(24000, 50, 9600), 600, 48000),
            (100, Some(768000))
        );
    }

    const COOKIE: [u8; 24] = [
        0, 0, 16, 0, 0, 16, 40, 10, 14, 1, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xac, 0x44,
    ];

    /// A packet of two samples as they are: 258 and -2.
    fn packet() -> Vec<u8> {
        let mut bits = oc_bitstream::BitWriter::new();
        for (value, n) in [
            (0, 19),
            (0b1001, 4),
            (2, 32),
            (258, 16),
            (0xfffe, 16),
            (7, 3),
        ] {
            bits.u(value, n);
        }
        bits.into_bytes()
    }

    fn track(packets: Vec<&[u8]>) -> Track<'_> {
        Track {
            config: Config::parse(&COOKIE).unwrap(),
            container: "test",
            packets,
            skip: 0,
            length: None,
        }
    }

    fn path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("oc_alac_{}_{name}", std::process::id()))
    }

    #[test]
    fn writes_whole_files() {
        let packet = packet();
        let path = path("whole");
        let mut track = track(vec![&packet; 3]);
        track.skip = 1;
        assert_eq!(track.write(&path, false), Ok(5));
        let file = std::fs::read(&path).unwrap();
        let samples = [-2i16, 258, -2, 258, -2].map(i16::to_le_bytes).concat();
        assert_eq!(file[44..], samples);
        let wav = oc_wav::Wav::parse(&file).unwrap();
        assert_eq!((wav.sample_rate, wav.frames()), (44100, 5));

        track.length = Some(2);
        assert_eq!(track.write(&path, true), Ok(2));
        let floats = [-2.0f32 / 32768.0, 258.0 / 32768.0].map(f32::to_le_bytes);
        assert_eq!(std::fs::read(&path).unwrap(), floats.concat());

        track.packets.clear();
        assert_eq!(track.write(&path, false), Ok(0));
        assert_eq!(
            oc_wav::Wav::parse(&std::fs::read(&path).unwrap())
                .unwrap()
                .frames(),
            0
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_failure_leaves_no_file() {
        let packet = packet();
        let damaged = &packet[..packet.len() - 1];
        for raw in [false, true] {
            for packets in [vec![damaged], vec![&packet[..], &packet, damaged]] {
                let path = path(&format!("failed_{raw}_{}", packets.len()));
                let error = track(packets).write(&path, raw).unwrap_err();
                assert!(error.contains("packet "), "{error}");
                assert!(!path.exists());
            }
        }
    }

    #[test]
    fn audio_that_is_too_long_fails_before_it_is_written() {
        let config = Config::parse(&COOKIE).unwrap();
        let mut output = Output::new(&config, false);
        output.written = u32::MAX as u64 - 45;
        assert!(output.pack(&[0; 4]).is_ok());
        assert!(output.pack(&[0; 4]).unwrap_err().contains("too long"));
        let mut output = Output::new(&config, true);
        output.written = u64::MAX - 20;
        assert!(output.pack(&[0; 5]).is_ok());
        assert!(output.pack(&[0]).unwrap_err().contains("too long"));

        // A declared length that has room in the packets, but not in a file.
        let packet = packet();
        let mut track = track(vec![&packet; 600_000]);
        track.length = Some(1 << 31);
        let path = path("too_long");
        assert!(track.write(&path, false).unwrap_err().contains("too long"));
        assert!(!path.exists());
    }

    #[test]
    fn there_are_no_more_samples_than_packets_have_room_for() {
        let packet = packet();
        let mut track = track(vec![&packet; 3]);
        assert_eq!(track.most_frames(), 3 * 4096);
        track.length = Some(u64::MAX);
        assert_eq!(track.most_frames(), 3 * 4096);
        track.length = Some(5);
        assert_eq!(track.most_frames(), 5);
    }

    fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
        [&(body.len() as u32 + 8).to_be_bytes()[..], name, body].concat()
    }

    /// An MP4 file with one packet and these offsets for the chunks of `spc`
    /// samples each.
    fn mp4(chunks: &[u32], spc: u32) -> Vec<u8> {
        let words = |words: &[u32]| {
            words
                .iter()
                .flat_map(|w| w.to_be_bytes())
                .collect::<Vec<_>>()
        };
        let packet = packet();
        let count = chunks.len() as u32 * spc;
        let sizes = words(&vec![packet.len() as u32; count as usize]);
        let mut entry = [
            &[0; 6][..],
            &[0, 1],
            &[0; 8],
            &[0, 1, 0, 16],
            &[0; 4],
            &[0; 4],
        ]
        .concat();
        entry.extend(atom(b"alac", &[&[0; 4], &COOKIE[..]].concat()));
        let stbl = [
            atom(b"stsd", &[words(&[0, 1]), atom(b"alac", &entry)].concat()),
            atom(b"stts", &words(&[0, 1, count, 2])),
            atom(b"stsz", &[words(&[0, 0, count]), sizes].concat()),
            atom(
                b"stco",
                &[words(&[0, chunks.len() as u32]), words(chunks)].concat(),
            ),
            atom(b"stsc", &words(&[0, 1, 1, spc, 1])),
        ];
        let mdia = [
            atom(b"mdhd", &words(&[0, 0, 0, 44100, count * 2, 0])),
            atom(b"hdlr", &[&[0; 8][..], b"soun", &[0; 12]].concat()),
            atom(b"minf", &atom(b"stbl", &stbl.concat())),
        ];
        let trak = atom(b"trak", &atom(b"mdia", &mdia.concat()));
        // The packet is at 24, behind `ftyp` and the header of `mdat`.
        [
            atom(b"ftyp", b"M4A \0\0\0\0"),
            atom(b"mdat", &packet),
            atom(b"moov", &trak),
        ]
        .concat()
    }

    #[test]
    fn samples_of_an_mp4_track_are_no_larger_than_the_file() {
        let file = mp4(&[24], 1);
        let track = find(&file).unwrap().unwrap();
        assert_eq!((track.packets.len(), track.length), (1, Some(2)));
        assert_eq!(track.decode(|_| Ok(())), Ok(2));
        // Chunks may share data as long as that stays within the size.
        let file = mp4(&[24; 4], 1);
        assert_eq!(find(&file).unwrap().unwrap().decode(|_| Ok(())), Ok(8));
        let file = mp4(&[24; 300], 1);
        let error = find(&file).err().unwrap();
        assert!(error.contains("larger than the file"), "{error}");
    }

    /// The packets of the other containers are pieces of the file in a row.
    #[test]
    fn caf_and_matroska_packets_do_not_overlap() {
        let packet = packet();
        let len = packet.len() as u8;
        let caf = |sizes: &[u8]| {
            let chunk = |name: &[u8; 4], body: &[u8]| {
                [name, &(body.len() as u64).to_be_bytes()[..], body].concat()
            };
            let mut desc = 44100f64.to_be_bytes().to_vec();
            desc.extend(b"alac");
            desc.extend([1u32, 0, 4096, 1, 0].iter().flat_map(|w| w.to_be_bytes()));
            let mut table = (sizes.len() as u64).to_be_bytes().to_vec();
            table.extend(4u64.to_be_bytes());
            table.extend([0; 8]);
            table.extend(sizes);
            let data = [&[0; 4][..], &packet, &packet].concat();
            let chunks = [
                chunk(b"desc", &desc),
                chunk(b"kuki", &COOKIE),
                chunk(b"pakt", &table),
                chunk(b"data", &data),
            ];
            [b"caff\0\x01\0\0", &chunks.concat()[..]].concat()
        };
        let file = caf(&[len, len]);
        assert_eq!(find(&file).unwrap().unwrap().decode(|_| Ok(())), Ok(4));
        assert!(find(&caf(&[len, len, len])).is_err());

        let tracks = [oc_mkv::mux::MuxTrack {
            number: 1,
            kind: oc_mkv::TrackKind::Audio,
            codec_id: "A_ALAC",
            codec_private: &COOKIE,
            width: 0,
            height: 0,
            sample_rate: 44100.0,
            channels: 1,
            bit_depth: 16,
            default_duration_ns: 0,
        }];
        let sample = |pts_ns| oc_mkv::mux::MuxSample {
            track_number: 1,
            pts_ns,
            data: &packet,
            keyframe: true,
        };
        let file = oc_mkv::mux::mux(&tracks, &[sample(0), sample(1_000_000)]);
        let track = find(&file).unwrap().unwrap();
        assert_eq!(track.decode(|_| Ok(())), Ok(4));
        let sum: usize = track.packets.iter().map(|packet| packet.len()).sum();
        assert!(sum < file.len());
        let ends = track.packets.windows(2);
        ends.for_each(|p| assert!(p[0].as_ptr_range().end <= p[1].as_ptr()));
    }
}
