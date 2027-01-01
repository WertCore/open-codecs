//! What `ocprobe` says about FLAC, as labels and values.

use std::collections::BTreeMap;
use std::io;

use oc_flac::metadata::{seek_points, BlockKind, Comments, CueSheet, Picture};
use oc_flac::{Config, Item, Md5, Reader, StreamInfo};

use crate::sound::{flac, Source};

pub type Fields = Vec<(&'static str, String)>;

/// Comments that are listed.
const MOST_COMMENTS: usize = 8;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Text of a file without what a terminal would take as orders, and not endless.
fn text(bytes: &[u8]) -> String {
    let bytes = &bytes[..bytes.len().min(400)];
    let text = String::from_utf8_lossy(bytes);
    text.chars().filter(|c| !c.is_control()).take(100).collect()
}

fn of_info(info: &StreamInfo, fields: &mut Fields) {
    let (bits, rate, channels) = (info.bit_depth, info.sample_rate, info.channels);
    fields.push((
        "audio",
        format!("FLAC, {bits} bit, {rate} Hz, {channels} ch"),
    ));
    let blocks = format!("{} to {} samples", info.min_block, info.max_block);
    fields.push(("block size", blocks));
    if let Some(total) = info.total {
        let seconds = total as f64 / f64::from(rate.max(1));
        fields.push(("samples per channel", format!("{total} ({seconds:.3} s)")));
    }
    if let Some(md5) = info.md5 {
        fields.push(("MD5 of the samples", hex(&md5)));
    }
}

/// The metadata that a container has of a FLAC track.
pub fn of_container(private: &[u8]) -> Fields {
    let mut fields = Fields::new();
    match Config::parse(private) {
        Ok(config) => of_info(&config.info, &mut fields),
        Err(error) => fields.push(("audio", format!("FLAC, {error}"))),
    }
    fields
}

/// What a packet of an Ogg file says that starts a FLAC stream, with those after it
/// up to the first frame. `None` if it does not start one.
pub fn of_ogg(packets: &[impl AsRef<[u8]>]) -> Option<Fields> {
    flac::ogg_blocks(packets).map(|blocks| of_container(&blocks))
}

/// The metadata and the frames of a FLAC file, or of a WAVE file with FLAC. `None` if
/// it is neither.
pub fn of_file(mut source: Box<dyn Source>) -> io::Result<Option<Fields>> {
    let wave = flac::wave(&mut source).map_err(io::Error::other)?;
    let mut reader = match wave {
        Some(wave) => wave.reader(source),
        None => match Reader::open(source)? {
            Some(reader) => reader,
            None => return Ok(None),
        },
    };
    let mut fields = Fields::new();
    match reader.info() {
        Some(info) => of_info(info, &mut fields),
        None => fields.push(("STREAMINFO", "missing".into())),
    }
    if let Some(error) = reader.metadata_error() {
        fields.push(("metadata", error.to_string()));
    }
    if let Some(mask) = reader.channel_mask() {
        fields.push(("channel mask", format!("{mask:#x}")));
    }
    let mut blocks = BTreeMap::new();
    for block in reader.blocks().to_vec() {
        let (count, bytes) = blocks.entry(block.kind.name()).or_insert((0u64, 0u64));
        *count += 1;
        *bytes += u64::from(block.length);
        // Some files have the same kind a thousand times over.
        let details =
            *count <= 4 && !matches!(block.kind, BlockKind::Padding | BlockKind::StreamInfo);
        if details {
            let contents = reader.read_block(&block)?;
            of_block(block.kind, &contents, &mut fields);
        }
    }
    for (name, (count, bytes)) in blocks {
        fields.push(("metadata blocks", format!("{count} {name}, {bytes} bytes")));
    }
    of_frames(&mut reader, &mut fields)?;
    Ok(Some(fields))
}

fn of_block(kind: BlockKind, contents: &[u8], fields: &mut Fields) {
    let damaged = |error: oc_flac::Error| error.to_string();
    match kind {
        BlockKind::SeekTable => {
            fields.push(("seek points", seek_points(contents).count().to_string()));
        }
        BlockKind::VorbisComment => match Comments::parse(contents) {
            Ok(comments) => {
                fields.push(("vendor", text(comments.vendor)));
                let count = comments.fields().count();
                let count = match count == comments.count as usize {
                    true => count.to_string(),
                    false => format!("{count}, but should be {}", comments.count),
                };
                fields.push(("comments", count));
                let some = comments.fields().take(MOST_COMMENTS);
                fields.extend(some.map(|comment| ("", text(comment))));
            }
            Err(error) => fields.push(("comments", damaged(error))),
        },
        BlockKind::Picture => {
            let value = Picture::parse(contents).map_or_else(damaged, |picture| {
                let (kind, media) = (picture.kind_name(), text(picture.media_type));
                let (width, height) = (picture.width, picture.height);
                let bytes = picture.data.len();
                format!("{kind}, {media}, {width}x{height}, {bytes} bytes")
            });
            fields.push(("picture", value));
        }
        BlockKind::CueSheet => {
            let value = CueSheet::parse(contents).map_or_else(damaged, |sheet| {
                let indexes: usize = sheet.tracks.iter().map(|track| track.indexes.len()).sum();
                let of_cd = if sheet.is_cd { " of a CD" } else { "" };
                // The last one is where the disc ends.
                let tracks = sheet.tracks.len().saturating_sub(1);
                format!("{tracks} tracks{of_cd}, {indexes} index points")
            });
            fields.push(("cue sheet", value));
        }
        BlockKind::Application => {
            let id = contents.get(..4).unwrap_or(contents);
            fields.push(("application", format!("{} ({})", text(id), hex(id))));
        }
        _ => {}
    }
}

/// Decodes the whole file.
fn of_frames(reader: &mut Reader<Box<dyn Source>>, fields: &mut Fields) -> io::Result<()> {
    let mut md5 = Md5::new();
    let mut formats = Vec::new();
    let (mut frames, mut total, mut lost, mut damages) = (0u64, 0u64, 0u64, 0u64);
    let mut samples = Vec::new();
    let info = reader.info().copied();
    while let Some(item) = reader.next(&mut samples)? {
        match item {
            Item::Frame(frame) => {
                let header = frame.header;
                frames += 1;
                total += u64::from(header.block_size);
                md5.samples(&samples, header.bit_depth);
                let format = (header.bit_depth, header.sample_rate, header.channels);
                if formats.last() != Some(&format) && formats.len() < 8 {
                    formats.push(format);
                }
            }
            Item::Damage { lost: here, .. } => {
                damages += 1;
                lost += here;
            }
            Item::Stream => {
                fields.push(("behind it", "another FLAC file".into()));
                break;
            }
        }
        samples.clear();
    }
    fields.push(("frames", format!("{frames}, {total} samples per channel")));
    let of_info = info.map(|info| (info.bit_depth, info.sample_rate, info.channels));
    if formats.len() > 1 || formats.first().copied() != of_info {
        for (bits, rate, channels) in formats {
            fields.push((
                "format in frames",
                format!("{bits} bit, {rate} Hz, {channels} ch"),
            ));
        }
    }
    if damages > 0 {
        let value = format!("in {damages} places, {lost} samples are missing");
        fields.push(("damaged", value));
    }
    if let Some(sum) = info.and_then(|info| info.md5) {
        let is = if md5.finish() == sum {
            "right"
        } else {
            "WRONG"
        };
        fields.push(("MD5 is", is.to_string()));
    }
    Ok(())
}
