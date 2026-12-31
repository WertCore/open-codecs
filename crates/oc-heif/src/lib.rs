//! HEIF / HEIC still images, decoded with `oc-hevc`.
//!
//! The container parser handles the metadata boxes a still image needs:
//! `pitm`, `iinf`, `iloc`, `iref`, `iprp`/`ipco`/`ipma`, `idat`, and the
//! `hvc1`/`grid` item types.  Pixel data is decoded by the pure-Rust HEVC
//! decoder and converted to 8-bit RGB using the image's `colr` matrix, range,
//! rotation and mirror properties.  No platform or external codec library is
//! involved.
//!
//! AV1 (`av01`) items are decoded with `oc-av1` behind the `av1` feature, on
//! by default; without it they are rejected by name and only HEVC is linked.

use std::fmt;
use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use oc_hevc::decoder::Decoder;
use oc_hevc::picture::Picture;
use oc_media::hdr::{self, GainInfo, GainMap, Hdr, HDR_MAX};
use oc_media::picture_area;

#[cfg(feature = "av1")]
mod av1;
#[cfg(not(feature = "av1"))]
#[path = "av1_disabled.rs"]
mod av1;
mod brotli;
pub mod icc;
mod mini;
mod sequence;

pub use sequence::is_sequence;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<&str> for Error {
    fn from(value: &str) -> Self {
        Error(value.to_string())
    }
}

impl From<String> for Error {
    fn from(value: String) -> Self {
        Error(value)
    }
}


/// Pixels in all frames of a sequence together, which need three bytes each.
const MAX_SEQUENCE_PIXELS: usize = 1 << 30;

/// Threads for a number of independent parts of a picture.
fn threads_for(parts: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(parts)
}

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(Error(message.into()))
}

/// A decoded still image as tightly packed 8-bit RGB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    /// `width * height * 3` bytes in row-major RGB order.
    pub rgb: Vec<u8>,
    /// Optional alpha channel: `width * height` bytes when an auxiliary
    /// alpha image was present and decoded.
    pub alpha: Option<Vec<u8>>,
    /// For an image with the PQ or HLG curve, `rgb` is what an SDR screen shows
    /// of it, and these `width * height` bytes are the gain map that brings the
    /// rest back; see [`decode_with_gain_map`].
    pub gain: Option<Vec<u8>>,
}

impl Image {
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let at = (y * self.width + x) * 3;
        [self.rgb[at], self.rgb[at + 1], self.rgb[at + 2]]
    }

    /// Pack the image as tightly packed 8-bit RGBA.  When no alpha
    /// channel was decoded the alpha byte is 255 for every pixel and
    /// [`RgbaImage::has_alpha`] reports `false`, so callers that only
    /// need RGB can tell an opaque image from a transparent one.
    pub fn to_rgba(&self) -> RgbaImage {
        let mut rgba = vec![255u8; self.width * self.height * 4];
        // The decoder guarantees `alpha.len() == width * height`, but
        // `Image` is public: validate instead of trusting `zip` to
        // silently truncate (review m4). A mismatched plane cannot be
        // trusted, so fall through to opaque fill.
        let alpha = match &self.alpha {
            Some(alpha) if alpha.len() == self.width * self.height => Some(alpha),
            Some(_) => {
                debug_assert_eq!(
                    self.alpha.as_ref().map(Vec::len),
                    Some(self.width * self.height),
                    "alpha plane length must equal width*height"
                );
                None
            }
            None => None,
        };
        match alpha {
            Some(alpha) => {
                for ((out, px), a) in
                    rgba.chunks_exact_mut(4).zip(self.rgb.chunks_exact(3)).zip(alpha.iter())
                {
                    out[..3].copy_from_slice(px);
                    out[3] = *a;
                }
                RgbaImage {
                    width: self.width,
                    height: self.height,
                    rgba,
                    has_alpha: true,
                }
            }
            None => {
                for (out, px) in rgba.chunks_exact_mut(4).zip(self.rgb.chunks_exact(3)) {
                    out[..3].copy_from_slice(px);
                }
                RgbaImage {
                    width: self.width,
                    height: self.height,
                    rgba,
                    has_alpha: false,
                }
            }
        }
    }

    /// Encode as an 8-bit PNG (RGBA when an alpha channel is present,
    /// otherwise RGB).  The deflate stream uses stored blocks, so this is
    /// a complete, standards-compliant PNG without a compression
    /// dependency.
    pub fn to_png(&self) -> Vec<u8> {
        match &self.alpha {
            Some(_) => {
                let rgba = self.to_rgba();
                png::encode_rgba(rgba.width, rgba.height, &rgba.rgba)
            }
            None => png::encode_rgb(self.width, self.height, &self.rgb),
        }
    }
}

/// A decoded still image as tightly packed 8-bit RGBA (row-major).  This
/// is the platform-neutral pixel plane the Android JNI bridge hands to
/// Kotlin without a PNG round-trip; `has_alpha` distinguishes a decoded
/// auxiliary alpha channel from opaque-filled alpha bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: usize,
    pub height: usize,
    /// `width * height * 4` bytes in RGBA order.
    pub rgba: Vec<u8>,
    /// `true` when the source carried a decoded alpha channel; `false`
    /// when every alpha byte was filled with 255.
    pub has_alpha: bool,
}

/// Decode the primary image of a HEIF/HEIC byte buffer.  For an image
/// sequence (`msf1`) without a still primary item, the first frame of the
/// first visual track is returned.
pub fn decode(data: &[u8]) -> Result<Image> {
    match File::parse(data).and_then(|file| file.decode_primary()) {
        Ok(image) => Ok(image),
        Err(error) => {
            if is_sequence(Cursor::new(data)) {
                let mut frames = decode_frames(data, 1)?;
                if frames.is_empty() {
                    err("HEIF sequence has no frames")
                } else {
                    Ok(frames.remove(0))
                }
            } else {
                Err(error)
            }
        }
    }
}

/// Decode the primary image of a HEIF/HEIC byte buffer directly to
/// packed 8-bit RGBA (see [`RgbaImage`]).  Rotation, mirroring and the
/// clean aperture are applied exactly as in [`decode`], so callers must
/// not apply EXIF orientation a second time.
pub fn decode_rgba(data: &[u8]) -> Result<RgbaImage> {
    Ok(decode(data)?.to_rgba())
}

/// [`decode`], and the gain map that shows the image in HDR if it has one: made
/// from the image if that has the PQ or HLG curve, or else as in the file, which
/// can be the one of ISO 21496-1 (`tmap`) or the one of iPhones.
pub fn decode_with_gain_map(data: &[u8]) -> Result<(Image, Option<GainMap>)> {
    let mut image = decode(data)?;
    if let Some(gain) = image.gain.take() {
        let rgb = gain.iter().flat_map(|&v| [v; 3]).collect();
        let (width, height) = (image.width, image.height);
        return Ok((image, Some(GainMap { width, height, rgb, info: GainInfo::of_hdr() })));
    }
    // Without its map, the image is still a good one.
    let map = File::parse(data).and_then(|file| file.gain_map()).ok().flatten();
    // Both have the same shape, but for the rounding to whole pixels.
    let map = map.filter(|map| {
        let skew = (map.width * image.height).abs_diff(map.height * image.width);
        skew <= 2 * (image.width.max(image.height) + map.width.max(map.height))
    });
    Ok((image, map))
}

/// The preview that a file carries of its primary image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Thumbnail {
    pub image: Image,
    /// Size of the primary image as it is displayed.
    pub full_width: usize,
    pub full_height: usize,
}

/// Decode the smallest thumbnail (`thmb` reference) of the primary image whose
/// longest edge has at least `min_edge` pixels. That is far less work than the
/// primary image, which must be decoded as a whole.
///
/// Returns `None` when there is no such thumbnail, and when the file has one that
/// does not look like the primary image: with another shape or orientation, or
/// without its alpha channel.
pub fn decode_thumbnail(data: &[u8], min_edge: usize) -> Result<Option<Thumbnail>> {
    File::parse(data)?.decode_thumbnail(min_edge)
}

/// Decode a HEIF/HEIC file from disk.
pub fn decode_file(path: &std::path::Path) -> Result<Image> {
    let data = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    decode(&data)
}

/// Return the primary image dimensions without decoding pixel data.
pub fn image_size(data: &[u8]) -> Result<(usize, usize)> {
    match File::parse(data).and_then(|file| file.primary_size()) {
        Ok(size) => Ok(size),
        Err(error) => {
            if is_sequence(Cursor::new(data)) {
                let seq = sequence::parse(data)?;
                let track = visual_track(&seq)
                    .ok_or_else(|| Error("HEIF sequence has no image track".into()))?;
                let (w, h) = sequence_track_size(track);
                Ok((w, h))
            } else {
                Err(error)
            }
        }
    }
}

/// Metadata for one track of a HEIF image sequence (`msf1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceTrackInfo {
    pub id: u32,
    pub handler: [u8; 4],
    /// Sample entry fourcc (`hvc1`, `hev1`, `av01`, `uncv`, ...).
    pub codec: [u8; 4],
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub timescale: u32,
    pub duration: u64,
}

/// List the tracks of a HEIF image sequence without decoding pixel data.
pub fn sequence_tracks(data: &[u8]) -> Result<Vec<SequenceTrackInfo>> {
    let seq = sequence::parse(data)?;
    Ok(seq
        .tracks
        .iter()
        .map(|track| {
            let (w, h) = sequence_track_size(track);
            SequenceTrackInfo {
                id: track.id,
                handler: track.handler,
                codec: track.entries.first().map(|e| e.fourcc).unwrap_or([0; 4]),
                width: w,
                height: h,
                frames: track.samples.len(),
                timescale: track.timescale,
                duration: track.duration,
            }
        })
        .collect())
}

/// Decode every frame of the first visual track of a HEIF image sequence.
pub fn decode_sequence(data: &[u8]) -> Result<Vec<Image>> {
    decode_frames(data, usize::MAX)
}

/// The first `count` frames of [`decode_sequence`].
fn decode_frames(data: &[u8], count: usize) -> Result<Vec<Image>> {
    let seq = sequence::parse(data)?;
    let track = visual_track(&seq)
        .ok_or_else(|| Error("HEIF sequence has no image track".into()))?;
    if track.samples.is_empty() {
        return err("HEIF sequence track has no samples");
    }
    let mut frames: Vec<Image> = Vec::new();
    let mut pixels = 0;
    for &(offset, size, desc_index) in track.samples.iter().take(count) {
        let start = usize::try_from(offset).map_err(|_| Error("sequence offset is too large".into()))?;
        let len = size as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error("sequence sample extent overflows".into()))?;
        if end > data.len() {
            return err("HEIF sequence sample extends past the file");
        }
        let entry = if desc_index == 0 {
            track.entries.first()
        } else {
            track.entries.get(desc_index as usize - 1)
        }
        .ok_or_else(|| Error("sequence sample references a missing sample entry".into()))?;
        let frame = decode_sequence_sample(&data[start..end], track, entry)?;
        pixels += frame.width * frame.height;
        if pixels > MAX_SEQUENCE_PIXELS {
            return err("HEIF sequence is too long to be decoded as a whole");
        }
        frames.push(frame);
    }
    Ok(frames)
}

/// Decode a HEIF image sequence from disk.
pub fn decode_sequence_file(path: &std::path::Path) -> Result<Vec<Image>> {
    let data = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    decode_sequence(&data)
}

/// Description of the gain-map auxiliary image in a `mini` HDR file.
#[derive(Clone, Debug)]
pub struct MiniGainMapInfo {
    pub width: usize,
    pub height: usize,
    pub matrix: u16,
    pub full_range: bool,
    pub data_size: usize,
    /// CICP description of the tone-mapped (SDR) target image.
    pub tmap_primaries: u16,
    pub tmap_transfer: u16,
    pub tmap_matrix: u16,
    pub tmap_full_range: bool,
    /// Embedded tone-mapped ICC profile, if present.
    pub tmap_icc: Option<Vec<u8>>,
    /// Raw gain-map metadata bytes, if present.
    pub metadata: Vec<u8>,
    /// Static HDR metadata property boxes associated with the tone-mapped
    /// (SDR) target image.
    pub tmap_hdr_properties: Vec<(String, Vec<u8>)>,
}

/// HDR metadata and auxiliary image information from a `mini` box.
#[derive(Clone, Debug)]
pub struct MiniMetadata {
    /// Static HDR metadata property boxes (`clli`, `mdcv`, `cclv`, `amve`,
    /// `reve`, `ndwt`) associated with the main image.
    pub hdr_properties: Vec<(String, Vec<u8>)>,
    pub gain_map: Option<MiniGainMapInfo>,
    pub has_alpha: bool,
}

/// Read HDR / gain-map metadata from a compact `mini` HEIF file.
pub fn mini_metadata(data: &[u8]) -> Result<MiniMetadata> {
    let boxes = boxes(data, 0)?;
    let mut minor_version = 0u32;
    let mut mini_box = None;
    for b in &boxes {
        match &b.kind {
            b"ftyp" if b.payload.len() >= 8 => minor_version = read_u32(&b.payload, 4)?,
            b"mini" => mini_box = Some((b.payload, b.payload_start)),
            _ => {}
        }
    }
    let (payload, start) = mini_box.ok_or_else(|| Error("not a mini HEIF file".into()))?;
    let img = mini::parse(payload, start as u64, minor_version)
        .map_err(|e| Error(format!("invalid mini box: {e}")))?;
    Ok(MiniMetadata {
        hdr_properties: img
            .hdr_props
            .into_iter()
            .map(|(kind, payload)| (String::from_utf8_lossy(&kind).into_owned(), payload))
            .collect(),
        gain_map: img.gain_map.map(|gm| MiniGainMapInfo {
            width: gm.aux.width,
            height: gm.aux.height,
            matrix: gm.aux.matrix,
            full_range: gm.aux.full_range,
            data_size: gm.aux.data_size,
            tmap_primaries: gm.tmap_primaries,
            tmap_transfer: gm.tmap_transfer,
            tmap_matrix: gm.tmap_matrix,
            tmap_full_range: gm.tmap_full_range,
            tmap_icc: gm.tmap_icc,
            metadata: gm.metadata,
            tmap_hdr_properties: gm
                .tmap_hdr_props
                .into_iter()
                .map(|(kind, payload)| (String::from_utf8_lossy(&kind).into_owned(), payload))
                .collect(),
        }),
        has_alpha: img.alpha.is_some(),
    })
}

fn visual_track(seq: &sequence::SequenceFile) -> Option<&sequence::Track> {
    seq.tracks
        .iter()
        .find(|t| &t.handler == b"pict" || &t.handler == b"vide")
        .or_else(|| seq.tracks.first())
}

fn sequence_track_size(track: &sequence::Track) -> (usize, usize) {
    if track.width > 0 && track.height > 0 {
        return (track.width, track.height);
    }
    if let Some(entry) = track.entries.first() {
        if entry.width > 0 && entry.height > 0 {
            return (entry.width, entry.height);
        }
    }
    (track.width, track.height)
}

fn decode_sequence_sample(
    sample: &[u8],
    track: &sequence::Track,
    entry: &sequence::SampleEntry,
) -> Result<Image> {
    let (w, h) = sequence_track_size(track);
    let (ew, eh) = if entry.width > 0 && entry.height > 0 {
        (entry.width, entry.height)
    } else {
        (w, h)
    };
    match &entry.kind {
        sequence::EntryKind::Hevc { hvcc } => {
            let props = ItemProps {
                width: Some(ew),
                height: Some(eh),
                color: entry.color.clone(),
                icc: entry.icc.clone(),
                ..Default::default()
            };
            let (picture, vui) = decode_hevc_payload(sample, hvcc, &props, usize::MAX)?;
            let mut image = picture_to_image(picture, &hevc_color(&props.color, vui.as_ref()))?;
            if let Some(profile) = &entry.icc {
                icc::convert_rgb(&mut image.rgb, profile)?;
            }
            Ok(image)
        }
        sequence::EntryKind::Av1 { av1c } => {
            let mut image = av1::decode_image(sample, Some(av1c), &entry.color, usize::MAX)?;
            if let Some(profile) = &entry.icc {
                icc::convert_rgb(&mut image.rgb, profile)?;
            }
            Ok(image)
        }
        sequence::EntryKind::Unc { unc, cmpd } => {
            let props = ItemProps {
                width: Some(ew),
                height: Some(eh),
                color: entry.color.clone(),
                icc: entry.icc.clone(),
                cmpd: cmpd.clone(),
                ..Default::default()
            };
            let types = unci_component_types(unc, &props, unc.comps.len());
            let planes = decode_unci_layout(unc, &types, sample, ew, eh)?;
            let mut image = unci_planes_to_image(&planes, unc, &props, ew, eh)?;
            if let Some(profile) = &entry.icc {
                icc::convert_rgb(&mut image.rgb, profile)?;
            }
            Ok(image)
        }
        sequence::EntryKind::Unsupported(kind) => err(format!(
            "unsupported HEIF sequence sample entry '{}'",
            fourcc(kind)
        )),
    }
}

#[derive(Clone, Debug, Default)]
struct Extent {
    offset: u64,
    length: u64,
}

#[derive(Clone, Debug, Default)]
struct Item {
    id: u32,
    item_type: [u8; 4],
    name: String,
    construction_method: u8,
    base_offset: u64,
    extents: Vec<Extent>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct HvcC {
    pub(crate) length_size: usize,
    pub(crate) parameter_sets: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Default)]
struct Property {
    kind: [u8; 4],
    payload: Vec<u8>,
    essential: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Color {
    pub(crate) primaries: u16,
    pub(crate) transfer: u16,
    pub(crate) matrix: u16,
    pub(crate) full_range: bool,
    /// Whether an explicit `colr` property was present.
    pub(crate) has_colr: bool,
}

impl Default for Color {
    fn default() -> Self {
        Color {
            primaries: 0,
            transfer: 0,
            matrix: 0,
            full_range: false,
            has_colr: false,
        }
    }
}

/// One component entry of an `uncC` record.
#[derive(Clone, Debug)]
struct UncComp {
    bit_depth: u32,
    format: u8,
    align_size: u8,
}

/// Uncompressed image configuration (`uncC` property, ISO/IEC 23001-17).
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct UncConfig {
    profile: u32,
    comps: Vec<UncComp>,
    sampling: u8,
    interleave: u8,
    block_size: u32,
    flags: u8,
    pixel_size: u32,
    row_align: u32,
    tile_align: u32,
    tile_cols: u32,
    tile_rows: u32,
}

impl UncConfig {
    fn components_little_endian(&self) -> bool {
        self.flags & 0x80 != 0
    }

    fn block_pad_lsb(&self) -> bool {
        self.flags & 0x40 != 0
    }

    fn block_little_endian(&self) -> bool {
        self.flags & 0x20 != 0
    }

    fn block_reversed(&self) -> bool {
        self.flags & 0x10 != 0
    }
}

/// Generic compression configuration (`cmpC` property).
#[derive(Clone, Debug)]
#[allow(dead_code)]
struct CmpConfig {
    comp_type: [u8; 4],
    entity: u8,
}

#[derive(Clone, Debug, Default)]
struct ItemProps {
    hvc_c: Option<HvcC>,
    av1_c: Option<Vec<u8>>,
    unc: Option<UncConfig>,
    cmpd: Vec<u16>,
    cmp_c: Option<CmpConfig>,
    width: Option<usize>,
    height: Option<usize>,
    color: Color,
    icc: Option<Vec<u8>>,
    rotation: u8,
    mirror: Option<u8>,
    clap: Option<[u32; 8]>,
    /// `auxC` auxiliary type URN (alpha, depth, gain map, ...).
    aux_type: Option<String>,
}

struct File<'a> {
    data: &'a [u8],
    idat: Option<usize>,
    primary: u32,
    items: Vec<Item>,
    /// Item references with their box type (`dimg`, `auxl`, ...).
    refs: Vec<([u8; 4], u32, Vec<u32>)>,
    props: Vec<Property>,
    assoc: Vec<(u32, Vec<(bool, usize)>)>,
}

impl<'a> File<'a> {
    fn parse(data: &'a [u8]) -> Result<File<'a>> {
        if data.len() < 8 {
            return err("file is too short to be HEIF");
        }
        let mut file = File {
            data,
            idat: None,
            primary: 0,
            items: Vec::new(),
            refs: Vec::new(),
            props: Vec::new(),
            assoc: Vec::new(),
        };
        let boxes = boxes(data, 0)?;
        let mut saw_ftyp = false;
        let mut minor_version = 0u32;
        let mut mini_box: Option<(&'a [u8], usize)> = None;
        for b in &boxes {
            match &b.kind {
                b"ftyp" => {
                    saw_ftyp = true;
                    if b.payload.len() >= 8 {
                        minor_version = read_u32(&b.payload, 4)?;
                    }
                }
                b"meta" => {
                    if b.payload.len() < 4 {
                        return err("meta box is too short");
                    }
                    file.parse_meta(&b.payload[4..], b.payload_start + 4)?;
                }
                b"mini" => mini_box = Some((b.payload, b.payload_start)),
                b"idat" => file.idat = Some(b.payload_start),
                _ => {}
            }
        }
        if !saw_ftyp {
            return err("not a HEIF file (no ftyp box)");
        }
        if file.items.is_empty() {
            if let Some((payload, start)) = mini_box {
                file.parse_mini(payload, start, minor_version)?;
            }
        }
        if file.items.is_empty() {
            return err("HEIF file has no items");
        }
        Ok(file)
    }

    /// Expand a `mini` box into the normal item/property structures.
    fn parse_mini(&mut self, payload: &'a [u8], start: usize, minor_version: u32) -> Result<()> {
        let img = mini::parse(payload, start as u64, minor_version)
            .map_err(|e| Error(format!("invalid mini box: {e}")))?;
        self.primary = 1;
        self.items.push(Item {
            id: 1,
            item_type: img.item_type,
            name: String::new(),
            construction_method: 0,
            base_offset: img.data_offset,
            extents: vec![Extent {
                offset: 0,
                length: img.data_size as u64,
            }],
        });
        // Property 1: the codec configuration record (hvcC or av1C payload).
        self.props.push(Property {
            kind: if img.item_type == *b"av01" { *b"av1C" } else { *b"hvcC" },
            payload: img.codec_config,
            essential: true,
        });
        // Property 2: ispe (a full box: version/flags, width, height).
        let mut ispe = Vec::with_capacity(12);
        ispe.extend_from_slice(&0u32.to_be_bytes());
        ispe.extend_from_slice(&(img.width as u32).to_be_bytes());
        ispe.extend_from_slice(&(img.height as u32).to_be_bytes());
        self.props.push(Property {
            kind: *b"ispe",
            payload: ispe,
            essential: false,
        });
        // Property 3: nclx colour description.
        let mut colr = Vec::with_capacity(11);
        colr.extend_from_slice(b"nclx");
        colr.extend_from_slice(&img.colour_primaries.to_be_bytes());
        colr.extend_from_slice(&img.transfer.to_be_bytes());
        colr.extend_from_slice(&img.matrix.to_be_bytes());
        colr.push(if img.full_range { 0x80 } else { 0 });
        self.props.push(Property {
            kind: *b"colr",
            payload: colr,
            essential: false,
        });
        let mut assoc = vec![(true, 1), (false, 2), (false, 3)];
        if let Some(icc) = img.icc {
            self.props.push(Property {
                kind: *b"colr",
                payload: {
                    let mut p = Vec::with_capacity(icc.len() + 4);
                    p.extend_from_slice(b"prof");
                    p.extend_from_slice(&icc);
                    p
                },
                essential: false,
            });
            assoc.push((false, self.props.len()));
        }
        // EXIF orientation (1..8) as irot/imir properties.
        let (rot_ccw, mirror): (u8, Option<u8>) = match img.orientation {
            2 => (0, Some(0)),
            3 => (2, None),
            4 => (0, Some(1)),
            5 => (3, Some(0)),
            6 => (3, None),
            7 => (3, Some(1)),
            8 => (1, None),
            _ => (0, None),
        };
        if rot_ccw != 0 {
            self.props.push(Property {
                kind: *b"irot",
                payload: vec![rot_ccw],
                essential: false,
            });
            assoc.push((false, self.props.len()));
        }
        if let Some(axis) = mirror {
            self.props.push(Property {
                kind: *b"imir",
                payload: vec![axis],
                essential: false,
            });
            assoc.push((false, self.props.len()));
        }
        for (kind, payload) in img.hdr_props {
            self.props.push(Property {
                kind,
                payload,
                essential: false,
            });
            assoc.push((false, self.props.len()));
        }
        self.assoc.push((1, assoc));
        Ok(())
    }

    fn parse_meta(&mut self, meta: &'a [u8], base: usize) -> Result<()> {
        for b in boxes(meta, base)? {
            match &b.kind {
                b"pitm" => self.primary = parse_pitm(b.payload)?,
                b"iinf" => self.parse_iinf(b.payload)?,
                b"iloc" => self.parse_iloc(b.payload)?,
                b"iref" => self.parse_iref(b.payload)?,
                b"iprp" => self.parse_iprp(b.payload)?,
                b"idat" => self.idat = Some(b.payload_start),
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_iinf(&mut self, data: &'a [u8]) -> Result<()> {
        let (version, _) = full_box(data)?;
        let mut pos = 4usize;
        let count = if version == 0 {
            let v = read_u16(data, pos)? as usize;
            pos += 2;
            v
        } else {
            let v = read_u32(data, pos)? as usize;
            pos += 4;
            v
        };
        let _ = count;
        for b in boxes(&data[pos..], 0)? {
            if &b.kind == b"infe" {
                if let Ok(item) = parse_infe(b.payload) {
                    if let Some(existing) = self.items.iter_mut().find(|i| i.id == item.id) {
                        existing.item_type = item.item_type;
                        existing.name = item.name;
                    } else {
                        self.items.push(item);
                    }
                }
            }
        }
        Ok(())
    }

    fn parse_iloc(&mut self, data: &'a [u8]) -> Result<()> {
        let (version, _) = full_box(data)?;
        let mut pos = 4usize;
        if pos + 2 > data.len() {
            return err("iloc is too short");
        }
        let sizes = data[pos];
        let sizes2 = data[pos + 1];
        pos += 2;
        let offset_size = (sizes >> 4) as usize;
        let length_size = (sizes & 0xf) as usize;
        let base_offset_size = (sizes2 >> 4) as usize;
        let index_size = if version >= 1 {
            (sizes2 & 0xf) as usize
        } else {
            0
        };
        if [offset_size, length_size, base_offset_size, index_size]
            .iter()
            .any(|&v| v > 8)
        {
            return err("iloc field size is larger than 8 bytes");
        }
        let count = if version < 2 {
            let v = read_u16(data, pos)? as usize;
            pos += 2;
            v
        } else {
            let v = read_u32(data, pos)? as usize;
            pos += 4;
            v
        };
        for _ in 0..count {
            let id = if version < 2 {
                let v = read_u16(data, pos)? as u32;
                pos += 2;
                v
            } else {
                let v = read_u32(data, pos)?;
                pos += 4;
                v
            };
            let construction_method = if version >= 1 {
                let v = read_u16(data, pos)? & 0xf;
                pos += 2;
                v as u8
            } else {
                0
            };
            let _data_reference_index = read_u16(data, pos)?;
            pos += 2;
            let base_offset = read_uint(data, &mut pos, base_offset_size)?;
            let extent_count = read_u16(data, pos)? as usize;
            pos += 2;
            let mut extents = Vec::with_capacity(extent_count);
            for _ in 0..extent_count {
                if index_size != 0 {
                    let _ = read_uint(data, &mut pos, index_size)?;
                }
                let offset = read_uint(data, &mut pos, offset_size)?;
                let length = read_uint(data, &mut pos, length_size)?;
                extents.push(Extent { offset, length });
            }
            if let Some(item) = self.items.iter_mut().find(|i| i.id == id) {
                item.construction_method = construction_method;
                item.base_offset = base_offset;
                item.extents = extents;
            } else {
                self.items.push(Item {
                    id,
                    construction_method,
                    base_offset,
                    extents,
                    ..Default::default()
                });
            }
        }
        Ok(())
    }

    fn parse_iref(&mut self, data: &'a [u8]) -> Result<()> {
        let (version, _) = full_box(data)?;
        for b in boxes(&data[4..], 0)? {
            let mut pos = 0usize;
            let from = if version == 0 {
                let v = read_u16(b.payload, pos)? as u32;
                pos += 2;
                v
            } else {
                let v = read_u32(b.payload, pos)?;
                pos += 4;
                v
            };
            let count = read_u16(b.payload, pos)? as usize;
            pos += 2;
            let mut to = Vec::with_capacity(count);
            for _ in 0..count {
                let v = if version == 0 {
                    let v = read_u16(b.payload, pos)? as u32;
                    pos += 2;
                    v
                } else {
                    let v = read_u32(b.payload, pos)?;
                    pos += 4;
                    v
                };
                to.push(v);
            }
            self.refs.push((b.kind, from, to));
        }
        Ok(())
    }

    fn parse_iprp(&mut self, data: &'a [u8]) -> Result<()> {
        for b in boxes(data, 0)? {
            match &b.kind {
                b"ipco" => {
                    for p in boxes(b.payload, 0)? {
                        self.props.push(Property {
                            kind: p.kind,
                            payload: p.payload.to_vec(),
                            essential: false,
                        });
                    }
                }
                b"ipma" => self.parse_ipma(b.payload)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_ipma(&mut self, data: &'a [u8]) -> Result<()> {
        let (version, flags) = full_box(data)?;
        let mut pos = 4usize;
        let count = read_u32(data, pos)? as usize;
        pos += 4;
        for _ in 0..count {
            let id = if version < 1 {
                let v = read_u16(data, pos)? as u32;
                pos += 2;
                v
            } else {
                let v = read_u32(data, pos)?;
                pos += 4;
                v
            };
            let assoc_count = read_u8(data, pos)? as usize;
            pos += 1;
            let mut list = Vec::with_capacity(assoc_count);
            for _ in 0..assoc_count {
                // With the 1-byte form the essential bit is 0x80 and the
                // property index is 7 bits; with the 2-byte form (flags & 1)
                // the essential bit is 0x8000 and the index is 15 bits.
                let (essential, index) = if flags & 1 != 0 {
                    let v = read_u16(data, pos)?;
                    pos += 2;
                    (v & 0x8000 != 0, (v & 0x7fff) as usize)
                } else {
                    let v = read_u8(data, pos)?;
                    pos += 1;
                    (v & 0x80 != 0, (v & 0x7f) as usize)
                };
                list.push((essential, index));
            }
            self.assoc.push((id, list));
        }
        Ok(())
    }

    /// Targets of the `kind` references from item `from`, if any.
    fn ref_targets(&self, kind: &[u8; 4], from: u32) -> Vec<u32> {
        self.refs
            .iter()
            .find(|(k, f, _)| k == kind && *f == from)
            .map(|(_, _, to)| to.clone())
            .unwrap_or_default()
    }

    /// Tile item ids of a `grid` item, in row-major order.
    fn grid_tiles(&self, item: &Item) -> Vec<u32> {
        self.refs
            .iter()
            .find(|(kind, from, _)| kind == b"dimg" && *from == item.id)
            .or_else(|| self.refs.iter().find(|(_, from, _)| *from == item.id))
            .map(|(_, _, to)| to.clone())
            .unwrap_or_default()
    }

    fn item(&self, id: u32) -> Result<&Item> {
        self.items
            .iter()
            .find(|item| item.id == id)
            .ok_or_else(|| Error(format!("HEIF item {id} is missing")))
    }

    fn item_props(&self, id: u32) -> ItemProps {
        let mut out = ItemProps::default();
        let Some((_, list)) = self.assoc.iter().find(|(item, _)| *item == id) else {
            return out;
        };
        for &(essential, index) in list {
            if index == 0 || index > self.props.len() {
                continue;
            }
            let p = &self.props[index - 1];
            let mut p = p.clone();
            p.essential = essential;
            match &p.kind {
                b"av1C" => {
                    out.av1_c = Some(p.payload.clone());
                }
                b"uncC" => {
                    out.unc = parse_unc_config(&p.payload);
                }
                b"cmpd" => {
                    out.cmpd = parse_cmpd(&p.payload);
                }
                b"cmpC" => {
                    out.cmp_c = parse_cmp_config(&p.payload);
                }
                b"hvcC" => {
                    out.hvc_c = parse_hvcc_property(&p.payload);
                }
                b"ispe" => {
                    if p.payload.len() >= 12 {
                        out.width = Some(read_u32(&p.payload, 4).unwrap_or(0) as usize);
                        out.height = Some(read_u32(&p.payload, 8).unwrap_or(0) as usize);
                    }
                }
                b"colr" => {
                    parse_colr_property(&p.payload, &mut out.color, &mut out.icc);
                }
                b"irot" => {
                    if !p.payload.is_empty() {
                        out.rotation = p.payload[0] & 3;
                    }
                }
                b"imir" => {
                    if !p.payload.is_empty() {
                        out.mirror = Some(p.payload[0] & 1);
                    }
                }
                b"clap" => {
                    if p.payload.len() >= 32 {
                        let mut v = [0u32; 8];
                        let mut ok = true;
                        for (i, slot) in v.iter_mut().enumerate() {
                            match read_u32(&p.payload, i * 4) {
                                Ok(value) => *slot = value,
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            out.clap = Some(v);
                        }
                    }
                }
                b"auxC" => {
                    // Full box: version/flags then a null-terminated
                    // auxiliary type URN (ISO/IEC 23008-12 6.5.8).
                    if p.payload.len() > 4 {
                        let body = &p.payload[4..];
                        let end = body.iter().position(|&b| b == 0).unwrap_or(body.len());
                        out.aux_type = Some(String::from_utf8_lossy(&body[..end]).into_owned());
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn primary_size(&self) -> Result<(usize, usize)> {
        let item = self.item(self.primary)?;
        let props = self.item_props(item.id);
        let (mut w, mut h) = if let Some((w, h)) = props.width.zip(props.height) {
            (w, h)
        } else if &item.item_type == b"iden" {
            let targets = self.ref_targets(b"dimg", item.id);
            let source_id = *targets.first().ok_or_else(|| {
                Error(format!("iden item {} has no dimg reference", item.id))
            })?;
            let source_props = self.item_props(source_id);
            match source_props.width.zip(source_props.height) {
                Some((w, h)) => (w, h),
                None => return err("primary item has no ispe dimensions"),
            }
        } else if &item.item_type == b"grid" {
            let payload = self.item_payload(item)?;
            grid_dimensions(&payload)?
        } else {
            return err("primary item has no ispe dimensions");
        };
        // A clean aperture reduces the displayed size.
        if let Some(clap) = props.clap {
            if clap[1] != 0 && clap[3] != 0 {
                let cw = (clap[0] as u64 + clap[1] as u64 / 2) / clap[1] as u64;
                let ch = (clap[2] as u64 + clap[3] as u64 / 2) / clap[3] as u64;
                if cw != 0 && ch != 0 && cw <= w as u64 && ch <= h as u64 {
                    w = cw as usize;
                    h = ch as usize;
                }
            }
        }
        Ok((w, h))
    }

    /// The primary item, or what it is made of if it is an HDR version of that.
    fn base_item(&self) -> Result<&Item> {
        let item = self.item(self.primary)?;
        match self.ref_targets(b"dimg", item.id).first() {
            Some(&base) if &item.item_type == b"tmap" => self.item(base),
            _ => Ok(item),
        }
    }

    fn gain_map(&self) -> Result<Option<GainMap>> {
        let base = self.base_item()?;
        let props = self.item_props(base.id);
        if props.clap.is_some() {
            return Ok(None);
        }
        let upright = |image: Image, own: &ItemProps| {
            let turned = own.rotation != 0 || own.mirror.is_some();
            let props = if turned { own } else { &props };
            apply_mirror_rotation(image, props.rotation, props.mirror)
        };
        for item in self.items.iter().filter(|item| &item.item_type == b"tmap") {
            let [of, map] = self.ref_targets(b"dimg", item.id)[..] else { continue };
            let payload = self.item_payload(item)?;
            // One byte for the version of the item comes first.
            let Some(info) = payload.get(1..).and_then(GainInfo::parse_iso).filter(|_| of == base.id) else { continue };
            let map = self.item(map)?;
            let own = self.item_props(map.id);
            let image = if payload.get(5).is_some_and(|flags| flags & 0x80 != 0) {
                self.decode_coded_item_inner(map, 0, true, None)?
            } else {
                self.decode_grey(map, &own)?
            };
            let image = upright(image, &own);
            return Ok(Some(GainMap { width: image.width, height: image.height, rgb: image.rgb, info }));
        }
        for (_, from, _) in self.refs.iter().filter(|(kind, _, to)| kind == b"auxl" && to.contains(&base.id)) {
            let own = self.item_props(*from);
            if own.aux_type.as_deref() != Some("urn:com:apple:photo:2020:aux:hdrgainmap") {
                continue;
            }
            let exif = self.items.iter().find(|item| &item.item_type == b"Exif");
            let Some(exif) = exif else { return Ok(None) };
            let Some(headroom) = hdr::apple_headroom(&self.item_payload(exif)?) else { return Ok(None) };
            let image = upright(self.decode_grey(self.item(*from)?, &own)?, &own);
            let grey: Vec<u8> = image.rgb.chunks_exact(3).map(|px| px[0]).collect();
            return Ok(hdr::from_apple(image.width, image.height, &grey, headroom));
        }
        Ok(None)
    }

    /// An item of which only the luma counts, as it is.
    fn decode_grey(&self, item: &Item, props: &ItemProps) -> Result<Image> {
        let (width, height, luma) = self.decode_alpha_item(item, props, None)?;
        let rgb = luma.iter().flat_map(|&v| [v; 3]).collect();
        Ok(Image { width, height, rgb, alpha: None, gain: None })
    }

    fn decode_primary(&self) -> Result<Image> {
        let item = self.base_item()?;
        let props = self.item_props(item.id);
        let mut image = self.decode_coded_item(item, 0)?;
        // An auxiliary alpha image (auxl reference) is attached before
        // the clean aperture and rotation so the transforms apply to it
        // together with the colour planes.
        if let Some(alpha) = self.decode_alpha_for(item.id, image.width, image.height)? {
            image.alpha = Some(alpha);
        }
        // The clean aperture crops the coded image first; irot/imir then
        // rotate or mirror the cropped result (ISO/IEC 23008-12).
        if let Some(clap) = props.clap {
            image = apply_clap(image, clap);
        }
        let image = apply_mirror_rotation(image, props.rotation, props.mirror);
        Ok(image)
    }

    fn decode_thumbnail(&self, min_edge: usize) -> Result<Option<Thumbnail>> {
        let displayed = |size: (usize, usize), props: &ItemProps| {
            if props.rotation & 1 == 1 {
                (size.1, size.0)
            } else {
                size
            }
        };
        let primary = self.item_props(self.primary);
        let (full_width, full_height) = displayed(self.primary_size()?, &primary);
        let has_alpha = self.refs.iter().any(|(kind, from, to)| {
            kind == b"auxl"
                && to.contains(&self.primary)
                && self.item_props(*from).aux_type.as_deref().is_some_and(is_alpha_aux_type)
        });
        if has_alpha {
            return Ok(None);
        }
        let mut best: Option<(usize, &Item, ItemProps)> = None;
        for (_, from, _) in
            self.refs.iter().filter(|(kind, _, to)| kind == b"thmb" && to.contains(&self.primary))
        {
            let Ok(item) = self.item(*from) else { continue };
            let props = self.item_props(item.id);
            let (Some(w), Some(h)) = (props.width, props.height) else { continue };
            let edge = w.max(h);
            if edge < min_edge || best.as_ref().is_some_and(|(known, ..)| *known <= edge) {
                continue;
            }
            if (props.rotation, props.mirror) != (primary.rotation, primary.mirror) {
                continue;
            }
            // The same shape, but for the rounding to whole pixels.
            let (w, h) = displayed((w, h), &props);
            let skew = (w as i128 * full_height as i128 - h as i128 * full_width as i128).abs();
            if skew > 2 * full_width.max(full_height) as i128 {
                continue;
            }
            best = Some((edge, item, props));
        }
        let Some((_, item, props)) = best else { return Ok(None) };
        let mut image = self.decode_coded_item(item, 0)?;
        if let Some(clap) = props.clap {
            image = apply_clap(image, clap);
        }
        let image = apply_mirror_rotation(image, props.rotation, props.mirror);
        Ok(Some(Thumbnail { image, full_width, full_height }))
    }

    /// Decodes one coded or derived image item (not the display
    /// transforms, which belong to the primary item).
    fn decode_coded_item(&self, item: &Item, depth: usize) -> Result<Image> {
        self.decode_coded_item_inner(item, depth, false, None)
    }

    /// A tile of a grid must not have more pixels than `tile` says.
    fn decode_coded_item_inner(
        &self,
        item: &Item,
        depth: usize,
        skip_icc: bool,
        tile: Option<usize>,
    ) -> Result<Image> {
        let props = self.item_props(item.id);
        let image = match &item.item_type {
            b"hvc1" | b"hev1" => self.decode_hevc_item(item, &props, tile)?,
            // Without a limit, a grid could even be a tile of itself.
            b"grid" if tile.is_some() => return err("HEIF grid inside a grid is not supported"),
            b"grid" => self.decode_grid(item, &props)?,
            b"av01" => {
                let most = tile.unwrap_or(usize::MAX);
                av1::decode_image(&self.item_payload(item)?, props.av1_c.as_deref(), &props.color, most)?
            }
            b"unci" => self.decode_unci_item(item, &props, tile)?,
            b"iden" => {
                if depth >= 8 {
                    return err("iden reference chain is too deep");
                }
                let targets = self.ref_targets(b"dimg", item.id);
                let source_id = *targets.first().ok_or_else(|| {
                    Error(format!("iden item {} has no dimg reference", item.id))
                })?;
                let source = self.item(source_id)?;
                // The iden item's own colour profile wins over the source's.
                self.decode_coded_item_inner(source, depth + 1, props.icc.is_some(), tile)?
            }
            other => {
                return err(format!(
                    "unsupported HEIF primary item type '{}'",
                    fourcc(other)
                ));
            }
        };
        if skip_icc {
            return Ok(image);
        }
        // HDR has been converted from the colours that its curve comes with.
        if let Some(profile) = props.icc.as_ref().filter(|_| image.gain.is_none()) {
            let mut image = image;
            icc::convert_rgb(&mut image.rgb, profile)?;
            Ok(image)
        } else {
            Ok(image)
        }
    }

    /// Decodes the auxiliary alpha image referenced from item `master`
    /// (auxl reference), resampled to the main image size when needed.
    /// Alpha items are coded grayscale images; for HEVC the luma plane
    /// is the alpha, scaled to 8 bit.
    ///
    /// A master item may carry several auxiliary images (depth, HDR gain
    /// maps, Apple styledelta/skymatte/linear-thumbnail items). Only an
    /// auxiliary item whose `auxC` type identifies alpha contributes an
    /// alpha plane; the remaining ones are ignored.
    fn decode_alpha_for(
        &self,
        master: u32,
        width: usize,
        height: usize,
    ) -> Result<Option<Vec<u8>>> {
        // The auxl reference runs from the auxiliary item to the master
        // item, so each candidate alpha item is the reference's source.
        for alpha_id in self
            .refs
            .iter()
            .filter(|(kind, _, to)| kind == b"auxl" && to.contains(&master))
            .map(|(_, from, _)| *from)
        {
            let item = self.item(alpha_id)?;
            let props = self.item_props(item.id);
            let is_alpha = props.aux_type.as_deref().is_some_and(is_alpha_aux_type);
            if !is_alpha {
                continue;
            }
            let (aw, ah, data) = self.decode_alpha_item(item, &props, None)?;
            if aw == width && ah == height {
                return Ok(Some(data));
            } else {
                return Ok(Some(resample_nearest(&data, aw, ah, width, height)));
            }
        }
        Ok(None)
    }

    /// Decodes one alpha auxiliary item to an 8-bit grayscale plane,
    /// following `grid` references for tiled alpha planes.  A tile must not
    /// have more pixels than `tile` says.
    fn decode_alpha_item(
        &self,
        item: &Item,
        props: &ItemProps,
        tile: Option<usize>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        match &item.item_type {
            b"hvc1" | b"hev1" => {
                let hvcc = props
                    .hvc_c
                    .as_ref()
                    .ok_or_else(|| Error("alpha item has no hvcC property".into()))?;
                let payload = self.item_payload(item)?;
                let (picture, _vui) = decode_hevc_payload(&payload, hvcc, props, tile.unwrap_or(usize::MAX))?;
                let max = ((1u32 << picture.bit_depth.min(16)) - 1) as f32;
                let mut v = Vec::with_capacity(picture.visible_width * picture.visible_height);
                for y in 0..picture.visible_height {
                    for x in 0..picture.visible_width {
                        let s = picture.y.data[y * picture.y.width + x] as f32;
                        v.push((s / max * 255.0).round() as u8);
                    }
                }
                Ok((picture.visible_width, picture.visible_height, v))
            }
            b"unci" => {
                let img = self.decode_unci_item(item, props, tile)?;
                match img.alpha {
                    Some(a) => Ok((img.width, img.height, a)),
                    None => {
                        let v = img.rgb.chunks_exact(3).map(|px| px[0]).collect();
                        Ok((img.width, img.height, v))
                    }
                }
            }
            b"av01" => {
                let most = tile.unwrap_or(usize::MAX);
                av1::decode_luma(&self.item_payload(item)?, props.av1_c.as_deref(), most)
            }
            b"grid" => {
                if tile.is_some() {
                    return err("HEIF grid inside a grid is not supported");
                }
                let payload = self.item_payload(item)?;
                let (out_w, out_h, rows, cols) = grid_layout(&payload)?;
                let tiles = self.grid_tiles(item);
                if tiles.len() < rows * cols {
                    return err(format!(
                        "alpha grid needs {} tiles but dimg lists {}",
                        rows * cols,
                        tiles.len()
                    ));
                }
                let mut grid = TileGrid::new((out_w, out_h), rows, cols);
                let mut plane = Vec::new();
                for (index, &id) in tiles.iter().take(rows * cols).enumerate() {
                    let item = self.item(id)?;
                    let tile_props = self.item_props(item.id);
                    let (w, h, tile) = self.decode_alpha_item(item, &tile_props, Some(grid.max_pixels()))?;
                    grid.check((w, h))?;
                    if tile.len() < w * h {
                        return err("alpha grid tile is truncated");
                    }
                    // Not before the first tile is known to be a good one.
                    plane.resize(out_w * out_h, 0);
                    grid.place(index, &tile, &mut plane, 1);
                }
                Ok((out_w, out_h, plane))
            }
            other => err(format!(
                "unsupported HEIF alpha item type '{}'",
                fourcc(other)
            )),
        }
    }

    fn item_payload(&self, item: &Item) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for extent in &item.extents {
            let base = match item.construction_method {
                0 => extent.offset + item.base_offset,
                1 => {
                    let idat = self
                        .idat
                        .ok_or_else(|| Error("iloc references idat but none exists".into()))?;
                    idat as u64 + item.base_offset + extent.offset
                }
                2 => {
                    return err("HEIF item-offset construction method is not supported");
                }
                other => return err(format!("unknown iloc construction method {other}")),
            };
            let start = usize::try_from(base).map_err(|_| Error("item offset is too large".into()))?;
            let length =
                usize::try_from(extent.length).map_err(|_| Error("item length is too large".into()))?;
            let end = start
                .checked_add(length)
                .ok_or_else(|| Error("item extent overflows".into()))?;
            if end > self.data.len() {
                return err("HEIF item extent extends past the file");
            }
            if out.len() + length > self.data.len() {
                return err("HEIF item is larger than the file");
            }
            out.extend_from_slice(&self.data[start..end]);
        }
        Ok(out)
    }

    fn decode_unci_item(&self, item: &Item, props: &ItemProps, tile: Option<usize>) -> Result<Image> {
        let cfg = props
            .unc
            .as_ref()
            .ok_or_else(|| Error("unci item has no uncC property".into()))?;
        let (w, h) = match (props.width, props.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
            _ => return err("unci item has no ispe dimensions"),
        };
        let types = unci_component_types(cfg, props, cfg.comps.len());
        let samples = check_unci(cfg, &types, w, h)?;
        if tile.is_some_and(|most| w * h > most) {
            return err("unci picture is larger than its place");
        }
        let payload = self.item_payload(item)?;
        let raw = match &props.cmp_c {
            // Samples have up to 32 bits, and rows and tiles can be padded.
            Some(cmp) => decompress_entities(&payload, cmp, (samples * 4 + (1 << 24)).min(MAX_UNCI_BYTES))?,
            None => payload,
        };
        let planes = decode_unci_layout(cfg, &types, &raw, w, h)?;
        unci_planes_to_image(&planes, cfg, props, w, h)
    }

    fn decode_hevc_item(&self, item: &Item, props: &ItemProps, tile: Option<usize>) -> Result<Image> {
        let hvcc = props
            .hvc_c
            .as_ref()
            .ok_or_else(|| Error("HEVC item has no hvcC property".into()))?;
        let payload = self.item_payload(item)?;
        let (picture, vui) = decode_hevc_payload(&payload, hvcc, props, tile.unwrap_or(usize::MAX))?;
        picture_to_image(picture, &hevc_color(&props.color, vui.as_ref()))
    }

    fn decode_grid(&self, item: &Item, props: &ItemProps) -> Result<Image> {
        let payload = self.item_payload(item)?;
        let (out_w, out_h, rows, cols) = grid_layout(&payload)?;
        let tiles = self.grid_tiles(item);
        if tiles.len() < rows * cols {
            return err(format!(
                "grid needs {} tiles but dimg lists {}",
                rows * cols,
                tiles.len()
            ));
        }
        // A grid item's own ICC profile describes the composed image; tile
        // profiles must not be applied on top of it (that would transform
        // twice).  If the grid has no profile, each tile's profile applies.
        let skip_tile_icc = props.icc.is_some();
        let mut grid = TileGrid::new((out_w, out_h), rows, cols);
        let decode_tile =
            |id: u32, most: usize| self.decode_coded_item_inner(self.item(id)?, 0, skip_tile_icc, Some(most));
        let first = *tiles.first().ok_or_else(|| Error::from("HEIF grid has no tiles"))?;
        let first = decode_tile(first, grid.max_pixels())?;
        grid.check((first.width, first.height))?;
        let most = grid.max_pixels();
        let mut rgb = vec![0u8; out_w * out_h * 3];
        let mut gain = first.gain.is_some().then(|| vec![0u8; out_w * out_h]);
        let mut place = |index: usize, tile: &Image| {
            grid.check((tile.width, tile.height))?;
            grid.place(index, &tile.rgb, &mut rgb, 3);
            if let (Some(gain), Some(from)) = (&mut gain, &tile.gain) {
                grid.place(index, from, gain, 1);
            }
            Ok::<(), Error>(())
        };
        place(0, &first)?;
        let rest = &tiles[1..rows * cols];
        let threads = threads_for(rest.len());
        if threads <= 1 {
            for (index, &id) in rest.iter().enumerate() {
                place(index + 1, &decode_tile(id, most)?)?;
            }
        } else {
            // Tiles are independent pictures.
            let next = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                let (results, received) = mpsc::sync_channel(threads);
                for _ in 0..threads {
                    let (next, results, decode_tile) = (&next, results.clone(), &decode_tile);
                    scope.spawn(move || loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&id) = rest.get(index) else { break };
                        // Nobody listens any more after an error.
                        if results.send((index + 1, decode_tile(id, most))).is_err() {
                            break;
                        }
                    });
                }
                drop(results);
                for (index, tile) in received {
                    place(index, &tile?)?;
                }
                Ok::<(), Error>(())
            })?;
        }
        // Use the grid's declared output size; the tile properties still
        // provide the color matrix.
        let _ = props;
        Ok(Image {
            width: out_w,
            height: out_h,
            rgb,
            alpha: None,
            gain,
        })
    }
}

/// Whether an `auxC` type URN identifies an alpha auxiliary image:
/// the CICP auxiliary type (ISO/IEC 23091-3) or the legacy HEVC
/// `auxid:1` form.
fn is_alpha_aux_type(aux_type: &str) -> bool {
    matches!(
        aux_type,
        "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha" | "urn:mpeg:hevc:2015:auxid:1"
    )
}

/// Parse a `colr` property payload into a `Color` and/or an embedded ICC
/// profile.  Shared by still-image items and sequence sample entries.
pub(crate) fn parse_colr_property(payload: &[u8], color: &mut Color, icc: &mut Option<Vec<u8>>) {
    if payload.len() >= 4 && &payload[..4] == b"nclx" && payload.len() >= 11 {
        *color = Color {
            primaries: u16::from_be_bytes([payload[4], payload[5]]),
            transfer: u16::from_be_bytes([payload[6], payload[7]]),
            matrix: u16::from_be_bytes([payload[8], payload[9]]),
            full_range: payload[10] & 0x80 != 0,
            has_colr: true,
        };
    } else if payload.len() > 4
        && (&payload[..4] == b"prof" || &payload[..4] == b"rICC")
    {
        *icc = Some(payload[4..].to_vec());
    }
}

/// Parse an `hvcC` property/sample-entry payload into the parameter sets
/// used by the still-image and sequence decoders.
pub(crate) fn parse_hvcc_property(payload: &[u8]) -> Option<HvcC> {
    let hvcc = oc_mp4::hvcc::HvcC::parse(payload).ok()?;
    let mut sets = Vec::new();
    for nal_type in [32u8, 33, 34] {
        for nal in hvcc.nal_units(nal_type) {
            sets.push(nal.to_vec());
        }
    }
    Some(HvcC {
        length_size: hvcc.length_size(),
        parameter_sets: sets,
    })
}

fn parse_pitm(data: &[u8]) -> Result<u32> {
    let (version, _) = full_box(data)?;
    if version == 0 {
        read_u16(data, 4).map(|v| v as u32)
    } else {
        read_u32(data, 4)
    }
}

fn parse_infe(data: &[u8]) -> Result<Item> {
    let (version, _) = full_box(data)?;
    let mut pos = 4usize;
    let id = if version < 3 {
        let v = read_u16(data, pos)? as u32;
        pos += 2;
        v
    } else {
        let v = read_u32(data, pos)?;
        pos += 4;
        v
    };
    let _protection = read_u16(data, pos)?;
    pos += 2;
    let item_type = if version >= 2 {
        let v = read_fourcc(data, pos)?;
        pos += 4;
        v
    } else {
        [0; 4]
    };
    let name = if version >= 2 {
        cstring(data, pos)
    } else {
        String::new()
    };
    Ok(Item {
        id,
        item_type,
        name,
        ..Default::default()
    })
}

fn grid_layout(data: &[u8]) -> Result<(usize, usize, usize, usize)> {
    if data.len() < 4 {
        return err("grid item is too short");
    }
    let version = data[0];
    let rows = data[2] as usize + 1;
    let cols = data[3] as usize + 1;
    let (w, h) = if version == 0 {
        if data.len() < 8 {
            return err("grid item version 0 is too short");
        }
        (
            u16::from_be_bytes([data[4], data[5]]) as usize,
            u16::from_be_bytes([data[6], data[7]]) as usize,
        )
    } else {
        if data.len() < 12 {
            return err("grid item version 1 is too short");
        }
        (read_u32(data, 4)? as usize, read_u32(data, 8)? as usize)
    };
    if w == 0 || h == 0 {
        return err("HEIF grid has no pixels");
    }
    if picture_area(w, h).is_none() {
        return err("HEIF grid is too large");
    }
    Ok((w, h, rows, cols))
}

/// Where the tiles of a grid go, all of which have the size of the first.
struct TileGrid {
    out: (usize, usize),
    rows: usize,
    cols: usize,
    tile: Option<(usize, usize)>,
}

impl TileGrid {
    fn new(out: (usize, usize), rows: usize, cols: usize) -> TileGrid {
        TileGrid { out, rows, cols, tile: None }
    }

    /// The most pixels that the next tile may be coded with. Pictures are coded in
    /// blocks of up to 64, and small ones may come in a tile of a usual size.
    fn max_pixels(&self) -> usize {
        let aligned = |v: usize| v.div_ceil(64) * 64;
        match self.tile {
            Some((w, h)) => aligned(w) * aligned(h),
            None => aligned(self.out.0).max(1024) * aligned(self.out.1).max(1024),
        }
    }

    /// Checks the size of a decoded tile. The last column and row must be at least
    /// partly inside of the picture (ISO/IEC 23008-12, 6.6.2.3).
    fn check(&mut self, tile: (usize, usize)) -> Result<()> {
        if let Some(first) = self.tile {
            return if first == tile { Ok(()) } else { err("HEIF grid tiles have different sizes") };
        }
        if tile.0 == 0 || tile.1 == 0 {
            return err("grid tile decoded to an empty image");
        }
        let whole = tile.0.checked_mul(self.cols).zip(tile.1.checked_mul(self.rows));
        let Some((w, h)) = whole.filter(|&(w, h)| picture_area(w, h).is_some()) else {
            return err("HEIF grid is too large");
        };
        if w - tile.0 >= self.out.0 || h - tile.1 >= self.out.1 {
            return err("HEIF grid has tiles outside of its picture");
        }
        self.tile = Some(tile);
        Ok(())
    }

    /// Copies a tile that [`TileGrid::check`] knows into the picture.
    fn place(&self, index: usize, tile: &[u8], picture: &mut [u8], channels: usize) {
        let (tile_w, tile_h) = self.tile.expect("a tile was checked");
        let (left, top) = (index % self.cols * tile_w, index / self.cols * tile_h);
        let width = tile_w.min(self.out.0 - left) * channels;
        let rows = picture.chunks_exact_mut(self.out.0 * channels).skip(top);
        for (out, tile) in rows.zip(tile.chunks_exact(tile_w * channels)) {
            out[left * channels..][..width].copy_from_slice(&tile[..width]);
        }
    }
}

fn grid_dimensions(data: &[u8]) -> Result<(usize, usize)> {
    let (w, h, _, _) = grid_layout(data)?;
    Ok((w, h))
}

pub(crate) fn parse_unc_config(payload: &[u8]) -> Option<UncConfig> {
    // Full box: version/flags (4), profile u32, component_count u32,
    // per-component records (index u16, bit_depth_minus1 u8, format u8,
    // align_size u8), then the 24-byte tail.
    if payload.len() < 36 {
        return None;
    }
    let profile = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let count = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]) as usize;
    if count == 0 || payload.len() < 12 + 5 * count + 24 {
        return None;
    }
    let mut comps = Vec::with_capacity(count);
    for i in 0..count {
        let o = 12 + 5 * i;
        comps.push(UncComp {
            bit_depth: payload[o + 2] as u32 + 1,
            format: payload[o + 3],
            align_size: payload[o + 4],
        });
    }
    let t = 12 + 5 * count;
    let u32at = |o: usize| u32::from_be_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    // Layout of the 24-byte tail (ISO/IEC 23001-17): sampling_type (u8),
    // interleave_type (u8), block_size (u8), flags (u8), pixel_size (u32),
    // row_align_size (u32), tile_align_size (u32), tile cols/rows minus one.
    let tile_cols = u32at(t + 16).checked_add(1)?;
    let tile_rows = u32at(t + 20).checked_add(1)?;
    Some(UncConfig {
        profile,
        comps,
        sampling: payload[t],
        interleave: payload[t + 1],
        block_size: payload[t + 2] as u32,
        flags: payload[t + 3],
        pixel_size: u32at(t + 4),
        row_align: u32at(t + 8),
        tile_align: u32at(t + 12),
        tile_cols,
        tile_rows,
    })
}

/// Validates the `uncC` tile grid against the image dimensions and the
/// available data, returning (cols, rows, tile_width, tile_height).
///
/// A tile grid denser than the image cannot address a distinct pixel
/// rectangle per tile, and the sub-byte sample case bounds the number
/// of tiles by eight times the number of available data bytes.
fn unci_tile_grid(
    cfg: &UncConfig,
    w: usize,
    h: usize,
    raw_len: usize,
) -> Result<(usize, usize, usize, usize)> {
    if w == 0 || h == 0 {
        return err("unci has zero image dimensions");
    }
    let cols = cfg.tile_cols.max(1) as usize;
    let rows = cfg.tile_rows.max(1) as usize;
    if cols > w || rows > h {
        return err("unci tile counts exceed image dimensions");
    }
    let tiles = rows
        .checked_mul(cols)
        .ok_or_else(|| Error("unci tile grid overflows".into()))?;
    if tiles > raw_len.saturating_mul(8).min(1 << 20) {
        return err("unci tile count exceeds available data");
    }
    Ok((cols, rows, w.div_ceil(cols), h.div_ceil(rows)))
}

pub(crate) fn parse_cmpd(payload: &[u8]) -> Vec<u16> {
    if payload.len() < 4 {
        return Vec::new();
    }
    let count = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    let mut out = Vec::new();
    for i in 0..count {
        let o = 4 + 2 * i;
        if o + 2 > payload.len() {
            break;
        }
        out.push(u16::from_be_bytes([payload[o], payload[o + 1]]));
    }
    out
}

fn parse_cmp_config(payload: &[u8]) -> Option<CmpConfig> {
    if payload.len() < 9 {
        return None;
    }
    Some(CmpConfig {
        comp_type: [payload[4], payload[5], payload[6], payload[7]],
        entity: payload[8],
    })
}

/// MSB-first bit reader over the uncompressed item data.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            if self.pos >= self.data.len() * 8 {
                return err("unci data ends unexpectedly");
            }
            let byte = self.data[self.pos >> 3];
            let bit = (byte >> (7 - (self.pos & 7))) & 1;
            v = (v << 1) | bit as u32;
            self.pos += 1;
        }
        Ok(v)
    }

    fn align_to(&mut self, unit_bits: usize) {
        if unit_bits > 0 {
            self.pos = (self.pos + unit_bits - 1) / unit_bits * unit_bits;
        }
    }

    fn align_from(&mut self, start: usize, unit_bits: usize) {
        if unit_bits > 0 {
            let rel = self.pos - start;
            self.pos = start + (rel + unit_bits - 1) / unit_bits * unit_bits;
        }
    }
}

/// One decoded uncompressed component plane (native bit depth values).
#[derive(Debug)]
struct UncPlane {
    width: usize,
    height: usize,
    data: Vec<u16>,
}

/// Component types for an unci item: the associated `cmpd` property
/// when present, else the conventional fallback by sampling.
fn unci_component_types(cfg: &UncConfig, props: &ItemProps, n: usize) -> Vec<u16> {
    if props.cmpd.len() == n {
        return props.cmpd.clone();
    }
    match (cfg.sampling, n) {
        (_, 1) => vec![0],
        (0, 3) => vec![4, 5, 6],
        (0, 4) => vec![4, 5, 6, 7],
        _ => vec![1, 2, 3].into_iter().take(n).collect(),
    }
}

/// Subsampling of component `c`: chroma components (types 2 and 3)
/// follow the uncC sampling type; everything else is full resolution.
fn comp_subsampling(cfg: &UncConfig, types: &[u16], c: usize) -> (usize, usize) {
    let is_chroma = types.get(c).map_or(false, |&t| t == 2 || t == 3);
    if !is_chroma {
        (1, 1)
    } else {
        match cfg.sampling {
            1 => (2, 1),
            2 => (2, 2),
            _ => (1, 1),
        }
    }
}

fn read_unci_sample(
    br: &mut BitReader<'_>,
    comp: &UncComp,
    little_endian: bool,
) -> Result<u32> {
    let bd = comp.bit_depth;
    if comp.align_size > 0 {
        // The sample sits right-aligned in an `align_size`-byte field:
        // align to the field boundary, skip the leading pad bits, then
        // read the sample bits.
        let unit = comp.align_size as usize * 8;
        br.align_to(unit);
        if (unit as u32) > bd {
            let _ = br.read_bits(unit as u32 - bd)?;
        }
        // (little-endian multi-byte fields need no leading pad skip
        // beyond this when bd is a multiple of 8)
    }
    let v = if bd > 8 && little_endian {
        // Multi-byte little-endian sample.
        let lo = br.read_bits(8)?;
        let hi = br.read_bits(8)?;
        let mut val = (hi << 8) | lo;
        for _ in 3..bd / 8 {
            val = (val << 8) | br.read_bits(8)?;
        }
        val
    } else {
        br.read_bits(bd)?
    };
    Ok(v)
}

/// The most that the samples of an uncompressed image may take, and also what
/// they are decompressed to.
const MAX_UNCI_BYTES: usize = 1 << 30;

/// Checks the components and the size of an uncompressed image, before anything
/// is decompressed or memory is taken for it. Returns the number of samples.
fn check_unci(cfg: &UncConfig, types: &[u16], w: usize, h: usize) -> Result<usize> {
    // Grey, colours, alpha, and one for padding; more have no meaning here.
    let count = cfg.comps.len();
    if count == 0 || count > 8 || types.len() != count || types.iter().any(|&t| t > 7 && t != 12) {
        return err("unci component types are not supported");
    }
    if cfg.comps.iter().any(|c| c.bit_depth == 0 || c.bit_depth > 32) {
        return err("unci component depth is not supported");
    }
    // Two bytes for each sample, of which chroma may have fewer.
    match picture_area(w, h).and_then(|area| area.checked_mul(count)) {
        Some(samples) if samples <= MAX_UNCI_BYTES / 2 => Ok(samples),
        _ => err("unci image is too large"),
    }
}

/// Whether the data has all samples of the picture. Padding would only add to it.
fn check_unci_size(cfg: &UncConfig, types: &[u16], raw: &[u8], w: usize, h: usize) -> Result<()> {
    check_unci(cfg, types, w, h)?;
    let bits: u64 = cfg
        .comps
        .iter()
        .enumerate()
        .map(|(c, comp)| {
            let (sx, sy) = comp_subsampling(cfg, types, c);
            (w.div_ceil(sx) * h.div_ceil(sy)) as u64 * comp.bit_depth as u64
        })
        .sum();
    if bits > raw.len() as u64 * 8 {
        return err("unci data ends unexpectedly");
    }
    Ok(())
}

/// Block-packed uncompressed layouts (`uncC.block_size > 0`, ISO/IEC 23001-17).
///
/// Two forms exist: component interleave packs one component sample into each
/// `block_size`-byte block (planar within a tile), while pixel interleave packs
/// all components of one pixel into a single `block_size`-byte block.  The
/// block byte order is selected by `block_little_endian`; `block_pad_lsb`
/// places the padding bits below the sample bits; `block_reversed` reverses
/// the component order inside a pixel block.
fn decode_unci_blocks(
    cfg: &UncConfig,
    types: &[u16],
    raw: &[u8],
    w: usize,
    h: usize,
) -> Result<Vec<UncPlane>> {
    let block_size = cfg.block_size as usize;
    if block_size == 0 || block_size > 8 {
        return err("unci block_size must be between 1 and 8 bytes");
    }
    if cfg.comps.is_empty() {
        return err("unci has no components");
    }
    if cfg.comps.iter().any(|c| c.format != 0) {
        return err("unci component format is not supported");
    }
    if cfg.components_little_endian() {
        return err("unci block packing with components_little_endian is not supported");
    }
    if cfg.comps.iter().any(|c| c.bit_depth == 0 || c.bit_depth > 16) {
        return err("unci block packing supports components up to 16 bits");
    }
    let (cols, rows, tw, th) = unci_tile_grid(cfg, w, h, raw.len())?;
    let subs = |c: usize| comp_subsampling(cfg, types, c);
    check_unci_size(cfg, types, raw, w, h)?;
    let mut planes: Vec<UncPlane> = cfg
        .comps
        .iter()
        .enumerate()
        .map(|(c, _)| {
            let (sx, sy) = subs(c);
            let (pw, ph) = (w.div_ceil(sx), h.div_ceil(sy));
            UncPlane {
                width: pw,
                height: ph,
                data: vec![0u16; pw * ph],
            }
        })
        .collect();
    let align_up = |v: usize, a: usize| -> usize {
        if a == 0 {
            v
        } else {
            v.div_ceil(a) * a
        }
    };
    let block_bits = (block_size * 8) as u32;
    let little_endian = cfg.block_little_endian();
    let read_block = |bytes: &[u8]| -> u64 {
        let mut value = 0u64;
        if little_endian {
            for (i, &byte) in bytes.iter().enumerate() {
                value |= (byte as u64) << (8 * i);
            }
        } else {
            for &byte in bytes {
                value = (value << 8) | byte as u64;
            }
        }
        value
    };

    match cfg.interleave {
        0 => {
            // Component interleave: each block holds one sample of one
            // component; tiles hold the components in sequence.
            if cfg.sampling != 0 {
                return err("unci block packing with subsampling is not supported");
            }
            if cfg.pixel_size != 0 {
                return err("unci block component interleave requires pixel_size 0");
            }
            for (c, comp) in cfg.comps.iter().enumerate() {
                if comp.bit_depth > block_bits {
                    return err(format!(
                        "unci component {c} bit depth exceeds block_size for block packing"
                    ));
                }
            }
            let mut pos = 0usize;
            for tr in 0..rows {
                for tc in 0..cols {
                    let (x0, y0) = (tc * tw, tr * th);
                    let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                    let (tile_w, tile_h) = (x1 - x0, y1 - y0);
                    let tile_start = pos;
                    for c in 0..cfg.comps.len() {
                        let row_bytes = tile_w * block_size;
                        let stride = align_up(row_bytes, cfg.row_align as usize);
                        let comp_bytes = stride
                            .checked_mul(tile_h)
                            .ok_or_else(|| Error("unci block layout overflows".into()))?;
                        if pos + comp_bytes > raw.len() {
                            return err("unci data ends unexpectedly");
                        }
                        let depth = cfg.comps[c].bit_depth;
                        let mask = if depth >= 16 {
                            0xffffu64
                        } else {
                            (1u64 << depth) - 1
                        };
                        let shift = if cfg.block_pad_lsb() {
                            block_bits - depth
                        } else {
                            0
                        };
                        let pw = planes[c].width;
                        for ly in 0..tile_h {
                            let row = pos + ly * stride;
                            for lx in 0..tile_w {
                                let at = row + lx * block_size;
                                let block = read_block(&raw[at..at + block_size]);
                                planes[c].data[(y0 + ly) * pw + (x0 + lx)] =
                                    ((block >> shift) & mask) as u16;
                            }
                        }
                        pos += comp_bytes;
                    }
                    let used = pos - tile_start;
                    let aligned = align_up(used, cfg.tile_align as usize);
                    if tile_start + aligned > raw.len() {
                        return err("unci data ends unexpectedly");
                    }
                    pos = tile_start + aligned;
                }
            }
        }
        1 => {
            // Pixel interleave: all components of a pixel share one block.
            if cfg.sampling != 0 {
                return err("unci block packing with subsampling is not supported");
            }
            if cfg.pixel_size as usize != block_size {
                return err("unci block pixel interleave requires block_size == pixel_size");
            }
            let total_bits: u32 = cfg.comps.iter().map(|c| c.bit_depth).sum();
            if total_bits > block_bits {
                return err("unci block packing components exceed block_size");
            }
            let n = cfg.comps.len();
            let mut shifts = vec![0u32; n];
            if cfg.block_pad_lsb() {
                let mut bit = block_bits;
                for i in 0..n {
                    let idx = if cfg.block_reversed() { i } else { n - 1 - i };
                    bit -= cfg.comps[idx].bit_depth;
                    shifts[idx] = bit;
                }
            } else {
                let mut bit = 0u32;
                for i in 0..n {
                    let idx = if cfg.block_reversed() { i } else { n - 1 - i };
                    shifts[idx] = bit;
                    bit += cfg.comps[idx].bit_depth;
                }
            }
            let mut pos = 0usize;
            for tr in 0..rows {
                for tc in 0..cols {
                    let (x0, y0) = (tc * tw, tr * th);
                    let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                    let (tile_w, tile_h) = (x1 - x0, y1 - y0);
                    let row_bytes = tile_w * block_size;
                    let stride = align_up(row_bytes, cfg.row_align as usize);
                    let tile_size = align_up(
                        stride
                            .checked_mul(tile_h)
                            .ok_or_else(|| Error("unci block layout overflows".into()))?,
                        cfg.tile_align as usize,
                    );
                    if pos + tile_size > raw.len() {
                        return err("unci data ends unexpectedly");
                    }
                    for ly in 0..tile_h {
                        let row = pos + ly * stride;
                        for lx in 0..tile_w {
                            let at = row + lx * block_size;
                            let block = read_block(&raw[at..at + block_size]);
                            for c in 0..n {
                                let depth = cfg.comps[c].bit_depth;
                                let mask = if depth >= 16 {
                                    0xffffu64
                                } else {
                                    (1u64 << depth) - 1
                                };
                                let value = ((block >> shifts[c]) & mask) as u16;
                                let pw = planes[c].width;
                                planes[c].data[(y0 + ly) * pw + (x0 + lx)] = value;
                            }
                        }
                    }
                    pos += tile_size;
                }
            }
        }
        5 => return err("unci multi-Y block packing is not supported"),
        other => {
            return err(format!(
                "unsupported unci block packing interleave type {other}"
            ));
        }
    }
    Ok(planes)
}

/// Decodes the (already decompressed) uncompressed sample layout into
/// per-component planes.
fn decode_unci_layout(
    cfg: &UncConfig,
    types: &[u16],
    raw: &[u8],
    w: usize,
    h: usize,
) -> Result<Vec<UncPlane>> {
    if cfg.block_size > 0 {
        return decode_unci_blocks(cfg, types, raw, w, h);
    }
    if cfg.comps.iter().any(|c| c.format != 0) {
        return err("unci component format is not supported");
    }
    if cfg.interleave == 5 {
        return err("unci multi-Y packing is not supported");
    }
    let (cols, rows, tw, th) = unci_tile_grid(cfg, w, h, raw.len())?;
    let little_endian = cfg.flags & 0x80 != 0;
    let subs = |c: usize| comp_subsampling(cfg, types, c);
    check_unci_size(cfg, types, raw, w, h)?;
    let mut planes: Vec<UncPlane> = cfg
        .comps
        .iter()
        .enumerate()
        .map(|(c, _)| {
            let (sx, sy) = subs(c);
            let (pw, ph) = (w.div_ceil(sx), h.div_ceil(sy));
            UncPlane {
                width: pw,
                height: ph,
                data: vec![0u16; pw * ph],
            }
        })
        .collect();

    let mut br = BitReader::new(raw);

    // Reads one sample of component `c` into its plane at (cx, cy).
    macro_rules! put_sample {
        ($c:expr, $cx:expr, $cy:expr) => {{
            let c: usize = $c;
            let v = read_unci_sample(&mut br, &cfg.comps[c], little_endian)?;
            let pw = planes[c].width;
            planes[c].data[$cy * pw + $cx] = v as u16;
        }};
    }
    // End-of-row padding: rows are byte-aligned, or aligned to
    // `row_align` bytes when configured (relative to the row start).
    macro_rules! pad_row {
        ($start:expr) => {
            if cfg.row_align > 0 {
                br.align_from($start, cfg.row_align as usize * 8);
            } else {
                br.align_from($start, 8);
            }
        };
    }
    // One component's rows within a tile rectangle.
    macro_rules! comp_segment {
        ($c:expr, $x0:expr, $y0:expr, $x1:expr, $y1:expr) => {{
            let c: usize = $c;
            let (sx, sy) = subs(c);
            let (cx0, cy0) = ($x0 / sx, $y0 / sy);
            let (cx1, cy1) = ($x1.div_ceil(sx), $y1.div_ceil(sy));
            for cy in cy0..cy1 {
                let row_start = br.pos;
                for cx in cx0..cx1 {
                    put_sample!(c, cx, cy);
                }
                pad_row!(row_start);
            }
        }};
    }

    let tiles: Vec<(usize, usize)> = (0..rows)
        .flat_map(|tr| (0..cols).map(move |tc| (tc * tw, tr * th)))
        .collect();

    match cfg.interleave {
        4 => {
            // Tile-component: component-major; each component's tiles
            // in sequence, tile_align padding each tile segment.
            for c in 0..cfg.comps.len() {
                for &(x0, y0) in &tiles {
                    let seg_start = br.pos;
                    let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                    comp_segment!(c, x0, y0, x1, y1);
                    if cfg.tile_align > 0 {
                        br.align_from(seg_start, cfg.tile_align as usize * 8);
                    }
                }
            }
        }
        0 => {
            // Component: within each tile, component planes in sequence.
            for &(x0, y0) in &tiles {
                let tile_start = br.pos;
                let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                for c in 0..cfg.comps.len() {
                    comp_segment!(c, x0, y0, x1, y1);
                }
                if cfg.tile_align > 0 {
                    br.align_from(tile_start, cfg.tile_align as usize * 8);
                }
            }
        }
        1 => {
            // Pixel-interleaved within each tile.
            for &(x0, y0) in &tiles {
                let tile_start = br.pos;
                let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                for ly in y0..y1 {
                    let row_start = br.pos;
                    for lx in x0..x1 {
                        let pix_start = br.pos;
                        for c in 0..cfg.comps.len() {
                            let (sx, sy) = subs(c);
                            if lx % sx == 0 && ly % sy == 0 {
                                put_sample!(c, lx / sx, ly / sy);
                            }
                        }
                        if cfg.pixel_size > 0 {
                            let end = pix_start + cfg.pixel_size as usize * 8;
                            if br.pos < end {
                                br.pos = end;
                            }
                        }
                    }
                    pad_row!(row_start);
                }
                if cfg.tile_align > 0 {
                    br.align_from(tile_start, cfg.tile_align as usize * 8);
                }
            }
        }
        3 => {
            // Row-interleaved: each luma row holds every component's
            // corresponding sample row segment.
            for &(x0, y0) in &tiles {
                let tile_start = br.pos;
                let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                for ly in y0..y1 {
                    for c in 0..cfg.comps.len() {
                        let (sx, sy) = subs(c);
                        if ly % sy != 0 {
                            continue;
                        }
                        let seg_start = br.pos;
                        let (cx0, cx1) = (x0 / sx, x1.div_ceil(sx));
                        for cx in cx0..cx1 {
                            put_sample!(c, cx, ly / sy);
                        }
                        pad_row!(seg_start);
                    }
                }
                if cfg.tile_align > 0 {
                    br.align_from(tile_start, cfg.tile_align as usize * 8);
                }
            }
        }
        2 => {
            // Mixed: segments follow component order; full-resolution
            // components are planar, subsampled components form one
            // pixel-interleaved group emitted at their first component.
            for &(x0, y0) in &tiles {
                let tile_start = br.pos;
                let (x1, y1) = ((x0 + tw).min(w), (y0 + th).min(h));
                let pixel_comps: Vec<usize> = (0..cfg.comps.len())
                    .filter(|&c| subs(c) != (1, 1))
                    .collect();
                let mut emitted_pixel = false;
                for c in 0..cfg.comps.len() {
                    if subs(c) != (1, 1) {
                        if emitted_pixel {
                            continue;
                        }
                        emitted_pixel = true;
                        for ly in y0..y1 {
                            let row_start = br.pos;
                            for lx in x0..x1 {
                                for &pc in &pixel_comps {
                                    let (sx, sy) = subs(pc);
                                    if lx % sx == 0 && ly % sy == 0 {
                                        put_sample!(pc, lx / sx, ly / sy);
                                    }
                                }
                            }
                            pad_row!(row_start);
                        }
                    } else {
                        comp_segment!(c, x0, y0, x1, y1);
                    }
                }
                if cfg.tile_align > 0 {
                    br.align_from(tile_start, cfg.tile_align as usize * 8);
                }
            }
        }
        5 => return err("unci multi-Y packing is not supported"),
        other => {
            return err(format!("unsupported unci interleave type {other}"));
        }
    }
    Ok(planes)
}

/// Scales a native-depth sample to 8 bit: bit replication below
/// 8 bit, truncating shift-down above 8 bit (ISO/IEC 23008-12
/// colour-conversion output).
fn scale_to_8bit(v: u16, bit_depth: u32) -> u8 {
    let bd = bit_depth.min(16);
    if bd == 0 {
        return 0;
    }
    if bd < 8 {
        let mask = (1u32 << bd) - 1;
        let mut out = 0u32;
        let mut bits = 0u32;
        while bits < 8 {
            out = (out << bd) | ((v as u32) & mask);
            bits += bd;
        }
        (out >> (bits - 8)) as u8
    } else if bd == 8 {
        v.min(255) as u8
    } else {
        (v >> (bd - 8)) as u8
    }
}

/// Assembles decoded uncompressed components into an image according
/// to their `cmpd` types.
fn unci_planes_to_image(
    planes: &[UncPlane],
    cfg: &UncConfig,
    props: &ItemProps,
    w: usize,
    h: usize,
) -> Result<Image> {
    let types = unci_component_types(cfg, props, planes.len());
    let find = |t: u16| types.iter().position(|&x| x == t);
    // YCbCr family (types 1/2/3), optionally luma-only (type 1 alone).
    if types.iter().all(|&t| (1..=3).contains(&t)) && types.contains(&1) {
        let wrap = |idx: Option<usize>| -> oc_hevc::picture::Plane {
            match idx {
                Some(i) => oc_hevc::picture::Plane {
                    width: planes[i].width,
                    height: planes[i].height,
                    data: planes[i].data.clone(),
                },
                None => oc_hevc::picture::Plane {
                    width: w,
                    height: h,
                    data: vec![0; w * h],
                },
            }
        };
        let y_plane = wrap(find(1));
        let u_plane = wrap(find(2));
        let v_plane = wrap(find(3));
        let (sub_w, sub_h) = match cfg.sampling {
            1 => (2, 1),
            2 => (2, 2),
            _ => (1, 1),
        };
        let bd = cfg.comps[find(1).unwrap()].bit_depth;
        let mono = types.len() == 1;
        // Uncompressed YCbCr without a limited-range colour description
        // converts full-range in the native bit depth: integer chroma
        // offsets from the mid-point, nearest chroma samples, then a
        // rounded downscale to 8 bit.
        let same_bd = types
            .iter()
            .all(|&t| find(t).map(|i| cfg.comps[i].bit_depth) == Some(bd));
        if same_bd && bd >= 1 && !(props.color.matrix != 0 && !props.color.full_range) {
            let bdc = bd.min(16);
            let maxv = ((1u32 << bdc) - 1) as f32;
            let centre = (1u32 << (bdc - 1)) as f32;
            let matrix = if props.color.matrix == 0 || props.color.matrix == 2 {
                if h >= 576 {
                    1
                } else {
                    5
                }
            } else {
                props.color.matrix
            };
            let (kr, kb) = match matrix {
                1 => (0.2126, 0.0722),
                5 | 6 => (0.299, 0.114),
                9 | 10 => (0.2627, 0.0593),
                _ => (0.2126, 0.0722),
            };
            let kg = 1.0 - kr - kb;
            let cr_r = 2.0 * (1.0 - kr);
            let cb_b = 2.0 * (1.0 - kb);
            let cb_g = 2.0 * kb * (1.0 - kb) / kg;
            let cr_g = 2.0 * kr * (1.0 - kr) / kg;
            let yi = find(1).unwrap();
            let ui = find(2);
            let vi = find(3);
            let (csx, csy) = ui
                .map(|i| comp_subsampling(cfg, &types, i))
                .unwrap_or((1, 1));
            let sample_at = |plane: &UncPlane, x: usize, y: usize| -> u16 {
                if plane.data.is_empty() || plane.width == 0 || plane.height == 0 {
                    0
                } else {
                    plane.data[y.min(plane.height - 1) * plane.width + x.min(plane.width - 1)]
                }
            };
            let mut rgb = vec![0u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let luma = sample_at(&planes[yi], x, y) as f32;
                    let (cb, cr) = match (ui, vi) {
                        (Some(ui), Some(vi)) => (
                            sample_at(&planes[ui], x / csx, y / csy) as f32 - centre,
                            sample_at(&planes[vi], x / csx, y / csy) as f32 - centre,
                        ),
                        _ => (0.0, 0.0),
                    };
                    let vals = [
                        luma + cr_r * cr,
                        luma - cb_g * cb - cr_g * cr,
                        luma + cb_b * cb,
                    ];
                    let at = (y * w + x) * 3;
                    for (c, v) in vals.iter().enumerate() {
                        let native = v.round().clamp(0.0, maxv) as u16;
                        rgb[at + c] = scale_to_8bit(native, bd);
                    }
                }
            }
            return Ok(Image {
                width: w,
                height: h,
                rgb,
                alpha: None,
                gain: None,
            });
        }
        return planes_to_image(&y_plane, &u_plane, &v_plane, w, h, sub_w, sub_h, bd, &props.color, mono);
    }
    // Monochrome (type 0) or single luma plane: gray image.
    if types.len() == 1 && (types[0] == 0 || types[0] == 1) {
        let bd = cfg.comps[0].bit_depth;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for &v in &planes[0].data {
            let g = scale_to_8bit(v, bd);
            rgb.extend_from_slice(&[g, g, g]);
        }
        return Ok(Image {
            width: w,
            height: h,
            rgb,
            alpha: None,
            gain: None,
        });
    }
    // RGB(A) family (types 4/5/6/7 in any order; type 12 is an
    // ignored padding component).
    if types.iter().all(|&t| (4..=7).contains(&t) || t == 12)
        && [4u16, 5, 6].iter().all(|&t| types.contains(&t))
    {
        let bd_of = |t: u16| -> Option<(usize, u32)> {
            find(t).map(|i| (i, cfg.comps[i].bit_depth))
        };
        let sample8 = |t: u16, idx: usize, planes: &[UncPlane]| -> u8 {
            match bd_of(t) {
                Some((ci, bd)) => scale_to_8bit(planes[ci].data[idx], bd),
                None => 0,
            }
        };
        let mut rgb = Vec::with_capacity(w * h * 3);
        let mut alpha = Vec::new();
        let has_alpha = types.contains(&7);
        for i in 0..w * h {
            rgb.push(sample8(4, i, planes));
            rgb.push(sample8(5, i, planes));
            rgb.push(sample8(6, i, planes));
            if has_alpha {
                alpha.push(sample8(7, i, planes));
            }
        }
        return Ok(Image {
            width: w,
            height: h,
            rgb,
            alpha: if has_alpha { Some(alpha) } else { None },
            gain: None,
        });
    }
    err(format!(
        "unsupported unci component type combination {types:?}"
    ))
}

/// Decompresses generically compressed item data entity by entity
/// (whole-image, per-tile and per-row entities are all just a sequence
/// of self-terminating streams in layout order).
/// More than `limit` bytes are an error.
fn decompress_entities(raw: &[u8], cmp: &CmpConfig, limit: usize) -> Result<Vec<u8>> {
    let ct = &cmp.comp_type;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let left = limit - out.len();
        let (data, used) = match ct {
            b"zlib" => inflate_zlib(&raw[pos..], left)?,
            b"defl" => inflate_raw(&raw[pos..], left)?,
            b"brot" => brotli::decompress_at_most(&raw[pos..], left)?,
            other => {
                return err(format!(
                    "unsupported unci compression type '{}'",
                    fourcc(other)
                ));
            }
        };
        if used == 0 {
            return err("unci compressed entity made no progress");
        }
        out.extend_from_slice(&data);
        pos += used;
    }
    Ok(out)
}

/// The message for data that expands to more than its picture can have.
const TOO_LONG: &str = "compressed data is too long for its picture";

fn inflate_zlib(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    if data.len() < 2 {
        return err("truncated zlib stream");
    }
    let (out, used) = inflate_raw(&data[2..], limit)?;
    // 2-byte zlib header + 4-byte Adler-32 trailer.
    Ok((out, used + 2 + 4))
}

/// RFC 1951 inflate; returns (output, input bytes consumed, without
/// any wrapper).  Used for zlib (after the 2-byte header) and raw
/// deflate generic-compressed entities.
fn inflate_raw(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Bits<'_> {
        fn bit(&mut self) -> Result<u32> {
            if self.pos >= self.data.len() * 8 {
                return err("deflate stream ends unexpectedly");
            }
            let b = (self.data[self.pos >> 3] >> (self.pos & 7)) & 1;
            self.pos += 1;
            Ok(b as u32)
        }
        fn bits(&mut self, n: u32) -> Result<u32> {
            let mut v = 0u32;
            for i in 0..n {
                v |= self.bit()? << i;
            }
            Ok(v)
        }
        fn align_byte(&mut self) {
            self.pos = (self.pos + 7) / 8 * 8;
        }
    }

    struct Huffman {
        // canonical decoding tables via (code, len) sorted lookup by
        // walking bits MSB-first (codes are stored reversed on the wire).
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl Huffman {
        fn new(lengths: &[u8]) -> Huffman {
            let mut counts = [0u16; 16];
            for &l in lengths {
                counts[l as usize] += 1;
            }
            counts[0] = 0;
            let mut offsets = [0u16; 16];
            for i in 1..16 {
                offsets[i] = offsets[i - 1] + counts[i - 1];
            }
            let mut symbols = vec![0u16; lengths.iter().filter(|&&l| l > 0).count()];
            for (sym, &l) in lengths.iter().enumerate() {
                if l > 0 {
                    symbols[offsets[l as usize] as usize] = sym as u16;
                    offsets[l as usize] += 1;
                }
            }
            Huffman { counts, symbols }
        }

        fn decode(&self, br: &mut Bits<'_>) -> Result<u16> {
            let mut code: i32 = 0;
            let mut first: i32 = 0;
            let mut index: i32 = 0;
            for len in 1..16 {
                code |= br.bit()? as i32;
                let count = self.counts[len] as i32;
                if code - first < count {
                    return Ok(self.symbols[(index + (code - first)) as usize]);
                }
                index += count;
                first = (first + count) << 1;
                code <<= 1;
            }
            err("invalid deflate Huffman code")
        }
    }

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
        1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut br = Bits { data, pos: 0 };
    let mut out: Vec<u8> = Vec::new();
    loop {
        let bfinal = br.bits(1)?;
        let btype = br.bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let byte_pos = br.pos / 8;
                if byte_pos + 4 > data.len() {
                    return err("truncated deflate stored block");
                }
                let len = u16::from_le_bytes([data[byte_pos], data[byte_pos + 1]]) as usize;
                if byte_pos + 4 + len > data.len() {
                    return err("truncated deflate stored block");
                }
                out.extend_from_slice(&data[byte_pos + 4..byte_pos + 4 + len]);
                br.pos = (byte_pos + 4 + len) * 8;
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    let mut lit_lengths = [0u8; 288];
                    for (i, l) in lit_lengths.iter_mut().enumerate() {
                        *l = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    let dist_lengths = [5u8; 32];
                    (Huffman::new(&lit_lengths), Huffman::new(&dist_lengths))
                } else {
                    let hlit = br.bits(5)? as usize + 257;
                    let hdist = br.bits(5)? as usize + 1;
                    let hclen = br.bits(4)? as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut code_lengths = [0u8; 19];
                    for i in 0..hclen {
                        code_lengths[ORDER[i]] = br.bits(3)? as u8;
                    }
                    let code_huff = Huffman::new(&code_lengths);
                    let total = hlit + hdist;
                    let mut lengths = vec![0u8; total];
                    let mut i = 0usize;
                    while i < total {
                        let sym = code_huff.decode(&mut br)?;
                        match sym {
                            0..=15 => {
                                lengths[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return err("deflate repeat with no previous length");
                                }
                                let prev = lengths[i - 1];
                                let repeat = 3 + br.bits(2)? as usize;
                                if i + repeat > total {
                                    return err("deflate length repeat overruns");
                                }
                                for _ in 0..repeat {
                                    lengths[i] = prev;
                                    i += 1;
                                }
                            }
                            17 => {
                                let repeat = 3 + br.bits(3)? as usize;
                                i += repeat;
                            }
                            _ => {
                                let repeat = 11 + br.bits(7)? as usize;
                                i += repeat;
                            }
                        }
                    }
                    if i > total {
                        return err("deflate length repeat overruns");
                    }
                    (
                        Huffman::new(&lengths[..hlit]),
                        Huffman::new(&lengths[hlit..]),
                    )
                };
                loop {
                    let sym = lit.decode(&mut br)?;
                    if out.len() > limit {
                        return err(TOO_LONG);
                    }
                    match sym {
                        0..=255 => out.push(sym as u8),
                        256 => break,
                        257..=285 => {
                            let li = (sym - 257) as usize;
                            let length = LEN_BASE[li] as usize + br.bits(LEN_EXTRA[li])? as usize;
                            let dsym = dist.decode(&mut br)? as usize;
                            if dsym >= 30 {
                                return err("deflate distance symbol out of range");
                            }
                            let distance =
                                DIST_BASE[dsym] as usize + br.bits(DIST_EXTRA[dsym])? as usize;
                            if distance > out.len() {
                                return err("deflate distance too far back");
                            }
                            let start = out.len() - distance;
                            for k in 0..length {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                        _ => return err("deflate literal/length symbol out of range"),
                    }
                }
            }
            _ => return err("deflate reserved block type"),
        }
        if bfinal == 1 {
            break;
        }
    }
    if out.len() > limit {
        return err(TOO_LONG);
    }
    Ok((out, br.pos.div_ceil(8)))
}

/// Pictures of more than `max_pixels` are an error before they are decoded.
fn decode_hevc_payload(
    data: &[u8],
    hvcc: &HvcC,
    props: &ItemProps,
    max_pixels: usize,
) -> Result<(Picture, Option<oc_hevc::param::Vui>)> {
    let mut decoder = Decoder::new();
    let check = |nal: &[u8]| -> Result<()> {
        let is_sps = nal.first().is_some_and(|&b| b >> 1 & 0x3f == 33);
        if max_pixels == usize::MAX || !is_sps {
            return Ok(());
        }
        // The decoder says what is wrong with one that cannot be read.
        match oc_hevc::param::Sps::parse_nal(nal) {
            Ok(sps) if sps.width as u64 * sps.height as u64 > max_pixels as u64 => {
                err("HEVC picture is larger than its place")
            }
            _ => Ok(()),
        }
    };
    for nal in &hvcc.parameter_sets {
        check(nal)?;
        decoder
            .decode_nal(nal)
            .map_err(|e| Error(format!("HEVC parameter set: {e}")))?;
    }
    let mut index = 0usize;
    let mut last: Option<Picture> = None;
    while index < data.len() {
        if index + hvcc.length_size > data.len() {
            return err("truncated HEVC item NAL length");
        }
        let mut length = 0usize;
        for k in 0..hvcc.length_size {
            length = (length << 8) | data[index + k] as usize;
        }
        index += hvcc.length_size;
        if length == 0 || index + length > data.len() {
            return err("invalid HEVC item NAL length");
        }
        check(&data[index..index + length])?;
        if let Some(pic) = decoder
            .decode_nal(&data[index..index + length])
            .map_err(|e| Error(format!("HEVC item: {e}")))?
        {
            last = Some(pic);
        }
        index += length;
    }
    if let Some(pic) = decoder.flush().last() {
        last = Some(pic.map_err(|e| Error(format!("HEVC item: {e}")))?);
    }
    let mut picture = last.ok_or_else(|| Error("HEVC item produced no picture".into()))?;
    picture.equalize_depths();
    if let (Some(w), Some(h)) = (props.width, props.height) {
        if w != 0 && h != 0 && (picture.visible_width != w || picture.visible_height != h) {
            // The ispe box is authoritative for display.  HEVC conformance
            // windows normally match it; if not, the crop below still uses the
            // decoded visible area.
        }
    }
    let vui = decoder.active_sps().and_then(|sps| sps.vui.clone());
    Ok((picture, vui))
}

fn picture_to_image(picture: Picture, color: &Color) -> Result<Image> {
    let mono = picture.chroma_format_idc == 0;
    planes_to_image(
        &picture.y,
        &picture.u,
        &picture.v,
        picture.visible_width,
        picture.visible_height,
        picture.sub_w,
        picture.sub_h,
        picture.bit_depth,
        color,
        mono,
    )
}

/// Effective colour description for an HEVC item.  A `colr` nclx
/// property wins; otherwise the SPS VUI supplies matrix and range
/// (ISO/IEC 23008-12 Annex B/B.3); with neither the default nclx applies.
fn hevc_color(props: &Color, vui: Option<&oc_hevc::param::Vui>) -> Color {
    if props.has_colr {
        return props.clone();
    }
    match vui {
        Some(vui) => Color {
            primaries: vui.colour_primaries.unwrap_or(2) as u16,
            transfer: vui.transfer_characteristics.unwrap_or(2) as u16,
            matrix: vui.matrix_coeffs.unwrap_or(2) as u16,
            full_range: vui.video_full_range,
            has_colr: false,
        },
        None => Color {
            primaries: 2,
            transfer: 2,
            matrix: 2,
            full_range: true,
            has_colr: false,
        },
    }
}

/// CIE xy chromaticity coordinates of a standard colour primary set
/// (Rx,Ry,Gx,Gy,Bx,By,Wx,Wy), from ISO/IEC 23091-2.
fn primaries_xy(index: u16) -> Option<[f32; 8]> {
    match index {
        1 => Some([0.640, 0.330, 0.300, 0.600, 0.150, 0.060, 0.3127, 0.3290]),
        4 => Some([0.67, 0.33, 0.21, 0.71, 0.14, 0.08, 0.310, 0.316]),
        5 => Some([0.640, 0.330, 0.290, 0.600, 0.150, 0.060, 0.3127, 0.3290]),
        6 => Some([0.640, 0.330, 0.290, 0.600, 0.150, 0.060, 0.3127, 0.3290]),
        7 => Some([0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290]),
        9 => Some([0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290]),
        11 => Some([0.265, 0.690, 0.150, 0.060, 0.680, 0.320, 0.314, 0.351]),
        12 => Some([0.265, 0.690, 0.150, 0.060, 0.680, 0.320, 0.3127, 0.3290]),
        22 => Some([0.295, 0.605, 0.155, 0.077, 0.630, 0.340, 0.3127, 0.3290]),
        _ => None,
    }
}

/// Luma coefficients (Kr, Kb) for a `colr` matrix / primaries pair.
fn ycbcr_kr_kb(matrix: u16, primaries: u16) -> (f32, f32) {
    if matrix == 12 || matrix == 13 {
        if let Some([rx, ry, gx, gy, bx, by, wx, wy]) = primaries_xy(primaries) {
            let zr = 1.0 - rx - ry;
            let zg = 1.0 - gx - gy;
            let zb = 1.0 - bx - by;
            let zw = 1.0 - wx - wy;
            let denom = wy * (rx * (gy * zb - by * zg) + gx * (by * zr - ry * zb)
                + bx * (ry * zg - gy * zr));
            if denom != 0.0 {
                let kr = (ry * (wx * (gy * zb - by * zg) + wy * (bx * zg - gx * zb)
                    + zw * (gx * by - gy * bx))) / denom;
                let kb = (by * (wx * (ry * zg - gx * zr) + wy * (gx * zr - rx * zg)
                    + zw * (rx * gy - ry * gx))) / denom;
                return (kr, kb);
            }
        }
    }
    match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    }
}

#[inline]
fn clip_f_i32(fx: f32, maxi: i32) -> i32 {
    ((fx + 0.5) as i32).clamp(0, maxi)
}

/// Upsample one chroma plane from 4:2:0 or 4:2:2 to 4:4:4 using the
/// integer bilinear weights of ISO/IEC 23008-12 colour conversion
/// (3:1 on borders, 9:3:3:1 in the interior).
fn upsample_chroma(
    plane: &oc_hevc::picture::Plane,
    w: usize,
    h: usize,
    sub_w: usize,
    sub_h: usize,
) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    let pw = plane.width.max(1);
    let ph = plane.height.max(1);
    let at = |x: usize, y: usize| -> u32 {
        if plane.data.is_empty() {
            return 0;
        }
        plane.data[(y.min(ph - 1) * pw + x.min(pw - 1)).min(plane.data.len() - 1)] as u32
    };
    let mix3_1 = |a: u32, b: u32| -> u32 { (3 * a + b + 2) / 4 };
    let upsample_row = |cy: usize, out_row: &mut [u32]| {
        out_row[0] = at(0, cy);
        let cw = w.div_ceil(2);
        for cx in 0..(w - 1) / 2 {
            let a = at(cx, cy);
            let b = at((cx + 1).min(cw - 1), cy);
            out_row[2 * cx + 1] = mix3_1(a, b);
            out_row[2 * cx + 2] = mix3_1(b, a);
        }
        if w % 2 == 0 {
            out_row[w - 1] = at(cw - 1, cy);
        }
    };
    if sub_w == 2 && sub_h == 2 {
        let ch = h.div_ceil(2);
        upsample_row(0, &mut out[0..w]);
        for cy in 0..(h - 1) / 2 {
            let a = at(0, cy);
            let b = at(0, (cy + 1).min(ch - 1));
            out[(2 * cy + 1) * w] = mix3_1(a, b);
            out[(2 * cy + 2).min(h - 1) * w] = mix3_1(b, a);
        }
        if w % 2 == 0 {
            let cw = w.div_ceil(2);
            for cy in 0..(h - 1) / 2 {
                let a = at(cw - 1, cy);
                let b = at(cw - 1, (cy + 1).min(ch - 1));
                out[(2 * cy + 1) * w + w - 1] = mix3_1(a, b);
                out[(2 * cy + 2).min(h - 1) * w + w - 1] = mix3_1(b, a);
            }
        }
        if h % 2 == 0 {
            upsample_row(ch - 1, &mut out[(h - 1) * w..h * w]);
        }
        for y in (1..h.saturating_sub(1)).step_by(2) {
            for x in (1..w.saturating_sub(1)).step_by(2) {
                let cx = x / 2;
                let cy = y / 2;
                let c00 = at(cx, cy);
                let c01 = at(cx + 1, cy);
                let c10 = at(cx, cy + 1);
                let c11 = at(cx + 1, cy + 1);
                out[y * w + x] = (9 * c00 + 3 * c01 + 3 * c10 + c11 + 8) / 16;
                out[y * w + x + 1] = (3 * c00 + 9 * c01 + c10 + 3 * c11 + 8) / 16;
                out[(y + 1) * w + x] = (3 * c00 + c01 + 9 * c10 + 3 * c11 + 8) / 16;
                out[(y + 1) * w + x + 1] = (c00 + 3 * c01 + 3 * c10 + 9 * c11 + 8) / 16;
            }
        }
    } else if sub_w == 2 {
        for y in 0..h {
            upsample_row(y, &mut out[y * w..(y + 1) * w]);
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = at(x, y);
            }
        }
    }
    out
}

/// Converts tightly packed u16 planes (full-range or limited-range
/// YCbCr, or identity RGB when `color.matrix == 0` came from an AV1
/// identity signal) to 8-bit RGB.  `mono` treats chroma as zero.
#[allow(clippy::too_many_arguments)]
fn planes_to_image(
    y_plane: &oc_hevc::picture::Plane,
    u_plane: &oc_hevc::picture::Plane,
    v_plane: &oc_hevc::picture::Plane,
    w: usize,
    h: usize,
    sub_w: usize,
    sub_h: usize,
    bit_depth: u32,
    color: &Color,
    mono: bool,
) -> Result<Image> {
    if w == 0 || h == 0 {
        return err("decoded picture is empty");
    }
    let bd = bit_depth.clamp(1, 16);
    let max = ((1u32 << bd) - 1) as i32;
    let half = 1i32 << (bd - 1);
    let limited_offset = 16i32 << bd.saturating_sub(8);
    let out_shift = bd.saturating_sub(8);
    let (sub_w, sub_h) = if mono { (1, 1) } else { (sub_w.max(1), sub_h.max(1)) };
    let full = color.full_range;
    // Identity: the planes are G, B and R (H.273 Table 4). That takes a chroma
    // sample for every pixel, so with subsampling the signal must be wrong.
    let identity = color.matrix == 0 && full && !mono && (sub_w, sub_h) == (1, 1);
    // Matrix 0 (absent) and 2 (unspecified) both take the same default:
    // BT.709 for high-definition pictures, BT.601 otherwise.
    let matrix = if color.matrix == 0 || color.matrix == 2 {
        if h >= 576 { 1 } else { 5 }
    } else {
        color.matrix
    };
    let (kr, kb) = ycbcr_kr_kb(matrix, color.primaries);
    let r_cr = 2.0 * (1.0 - kr);
    let g_cr = 2.0 * kr * (1.0 - kr) / (kr + kb - 1.0);
    let g_cb = 2.0 * kb * (1.0 - kb) / (kr + kb - 1.0);
    let b_cb = 2.0 * (1.0 - kb);

    let plane_at = |plane: &oc_hevc::picture::Plane, x: usize, y: usize| -> i32 {
        if plane.data.is_empty() || plane.width == 0 || plane.height == 0 {
            return 0;
        }
        let idx = (y.min(plane.height - 1) * plane.width + x.min(plane.width - 1))
            .min(plane.data.len() - 1);
        plane.data[idx] as i32
    };
    let code = |v: u16| u8::try_from(v).unwrap_or(0);
    let hdr = Hdr::of(oc_media::Color {
        primaries: code(color.primaries),
        transfer: code(color.transfer),
        matrix: code(color.matrix),
        full_range: full,
    });
    let mut gain = hdr.map(|_| Vec::with_capacity(w * h));
    let rgb = if hdr.is_none() && !identity && !mono && (sub_w > 1 || sub_h > 1) && full && bd == 8
        && matrix != 0 && matrix != 8 && matrix != 11 && matrix != 14
    {
        // Fast integer path for full-range 8-bit subsampled YCbCr:
        // 3:1 integer coefficients with arithmetic right shift by 8.
        let r_cr_i = (256.0 * r_cr).round() as i32;
        let g_cr_i = (256.0 * g_cr).round() as i32;
        let g_cb_i = (256.0 * g_cb).round() as i32;
        let b_cb_i = (256.0 * b_cb).round() as i32;
        let mut rgb = vec![0u8; w * h * 3];
        let row_of = |plane: &oc_hevc::picture::Plane, y: usize, len: usize| -> Vec<i32> {
            (0..len).map(|x| plane_at(plane, x, y)).collect()
        };
        for (cy, rows) in rgb.chunks_mut(w * 3 * sub_h).enumerate() {
            let cb = row_of(u_plane, cy, w.div_ceil(sub_w));
            let cr = row_of(v_plane, cy, w.div_ceil(sub_w));
            let chroma: Vec<[i32; 3]> = cb
                .iter()
                .zip(&cr)
                .map(|(cb, cr)| {
                    let (cb, cr) = (cb - 128, cr - 128);
                    [
                        (r_cr_i * cr + 128) >> 8,
                        (g_cb_i * cb + g_cr_i * cr + 128) >> 8,
                        (b_cb_i * cb + 128) >> 8,
                    ]
                })
                .collect();
            for (line, out) in rows.chunks_exact_mut(w * 3).enumerate() {
                let luma = row_of(y_plane, cy * sub_h + line, w);
                let pixels = out.chunks_mut(3 * sub_w).zip(luma.chunks(sub_w));
                for ((out, luma), chroma) in pixels.zip(&chroma) {
                    for (px, &y) in out.chunks_exact_mut(3).zip(luma) {
                        for (out, &chroma) in px.iter_mut().zip(chroma) {
                            *out = (y + chroma).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
        rgb
    } else {
        let upsample = !mono && (sub_w > 1 || sub_h > 1);
        let u444 = if upsample { upsample_chroma(u_plane, w, h, sub_w, sub_h) } else { Vec::new() };
        let v444 = if upsample { upsample_chroma(v_plane, w, h, sub_w, sub_h) } else { Vec::new() };
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let at = (y * w + x) * 3;
                if let (true, Some(hdr), Some(gain)) = (identity, hdr, &mut gain) {
                    let planes = [v_plane, y_plane, u_plane];
                    let px = planes.map(|plane| (plane_at(plane, x, y).clamp(0, max) * HDR_MAX + max / 2) / max);
                    rgb[at..at + 3].copy_from_slice(&hdr.map(px));
                    gain.push(hdr.gain(px));
                    continue;
                }
                if identity {
                    // The nearest 8-bit value; samples of eight bits stay.
                    let scale = |v: i32| ((v.clamp(0, max) * 255 + max / 2) / max) as u8;
                    rgb[at] = scale(plane_at(v_plane, x, y));
                    rgb[at + 1] = scale(plane_at(y_plane, x, y));
                    rgb[at + 2] = scale(plane_at(u_plane, x, y));
                    continue;
                }
                let yv = plane_at(y_plane, x, y) as f32;
                let (cb, cr) = if mono {
                    (0.0f32, 0.0f32)
                } else {
                    let uc = if upsample { u444[y * w + x] as i32 } else { plane_at(u_plane, x, y) };
                    let vc = if upsample { v444[y * w + x] as i32 } else { plane_at(v_plane, x, y) };
                    ((uc - half) as f32, (vc - half) as f32)
                };
                if let (Some(hdr), Some(gain)) = (hdr, &mut gain) {
                    // From 0 to 1, or to 1/2 on both sides of 0.
                    let step = (1i32 << bd.saturating_sub(8)) as f32;
                    let (yv, cb, cr) = match full {
                        true => (yv / max as f32, cb / max as f32, cr / max as f32),
                        false => ((yv / step - 16.0) / 219.0, cb / step / 224.0, cr / step / 224.0),
                    };
                    let px = [yv + r_cr * cr, yv + g_cb * cb + g_cr * cr, yv + b_cb * cb]
                        .map(|v| ((v * HDR_MAX as f32 + 0.5) as i32).clamp(0, HDR_MAX));
                    rgb[at..at + 3].copy_from_slice(&hdr.map(px));
                    gain.push(hdr.gain(px));
                    continue;
                }
                let (yv, cb, cr) = if full {
                    (yv, cb as f32, cr as f32)
                } else {
                    (
                        (yv - limited_offset as f32) * (256.0 / 219.0),
                        cb as f32 * (256.0 / 224.0),
                        cr as f32 * (256.0 / 224.0),
                    )
                };
                let r = clip_f_i32(yv + r_cr * cr, max) >> out_shift;
                let g = clip_f_i32(yv + g_cb * cb + g_cr * cr, max) >> out_shift;
                let b = clip_f_i32(yv + b_cb * cb, max) >> out_shift;
                rgb[at] = r as u8;
                rgb[at + 1] = g as u8;
                rgb[at + 2] = b as u8;
            }
        }
        rgb
    };
    Ok(Image {
        width: w,
        height: h,
        rgb,
        alpha: None,
        gain,
    })
}

fn apply_mirror_rotation(image: Image, rotation: u8, mirror: Option<u8>) -> Image {
    if rotation == 0 && mirror.is_none() {
        return image;
    }
    let mut current = image;
    for _ in 0..(rotation & 3) {
        current = rotate_ccw(current);
    }
    if let Some(axis) = mirror {
        current = mirror_image(current, axis);
    }
    current
}

fn mirror_image(image: Image, axis: u8) -> Image {
    let rgb = mirror_pixels(image.width, image.height, 3, &image.rgb, axis);
    let plane = |plane: Vec<u8>| mirror_pixels(image.width, image.height, 1, &plane, axis);
    Image {
        width: image.width,
        height: image.height,
        rgb,
        alpha: image.alpha.map(plane),
        gain: image.gain.map(plane),
    }
}

fn mirror_pixels(w: usize, h: usize, ch: usize, data: &[u8], axis: u8) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = if axis == 0 { (w - 1 - x, y) } else { (x, h - 1 - y) };
            let src = (sy * w + sx) * ch;
            let dst = (y * w + x) * ch;
            out[dst..dst + ch].copy_from_slice(&data[src..src + ch]);
        }
    }
    out
}

fn rotate_ccw(image: Image) -> Image {
    let (w, h) = (image.height, image.width);
    let rgb = rotate_ccw_pixels(image.width, image.height, 3, &image.rgb);
    let plane = |plane: Vec<u8>| rotate_ccw_pixels(image.width, image.height, 1, &plane);
    Image {
        width: w,
        height: h,
        rgb,
        alpha: image.alpha.map(plane),
        gain: image.gain.map(plane),
    }
}

fn rotate_ccw_pixels(w: usize, h: usize, ch: usize, data: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    for y in 0..h {
        for x in 0..w {
            let nx = y;
            let ny = w - 1 - x;
            let src = (y * w + x) * ch;
            let dst = (ny * h + nx) * ch;
            out[dst..dst + ch].copy_from_slice(&data[src..src + ch]);
        }
    }
    out
}

fn apply_clap(image: Image, clap: [u32; 8]) -> Image {
    if clap[1] == 0 || clap[3] == 0 {
        return image;
    }
    // The clean aperture width/height are rational values in pixels, not
    // fractions of the image.
    let cw = (clap[0] as u64 + clap[1] as u64 / 2) / clap[1] as u64;
    let ch = (clap[2] as u64 + clap[3] as u64 / 2) / clap[3] as u64;
    if cw == 0 || ch == 0 || cw > image.width as u64 || ch > image.height as u64 {
        return image;
    }
    // The offsets are signed rationals giving the clean aperture centre
    // relative to the image centre.
    let h_off = if clap[5] != 0 {
        clap[4] as i32 as f64 / clap[5] as f64
    } else {
        0.0
    };
    let v_off = if clap[7] != 0 {
        clap[6] as i32 as f64 / clap[7] as f64
    } else {
        0.0
    };
    let left = ((image.width as f64 - cw as f64) / 2.0 + h_off).floor() as i64;
    let top = ((image.height as f64 - ch as f64) / 2.0 + v_off).floor() as i64;
    let left = left.clamp(0, (image.width as i64 - cw as i64).max(0)) as usize;
    let top = top.clamp(0, (image.height as i64 - ch as i64).max(0)) as usize;
    let (cw, ch) = (cw as usize, ch as usize);
    let rgb = crop_pixels(image.width, 3, &image.rgb, left, top, cw, ch);
    let plane = |plane: Vec<u8>| crop_pixels(image.width, 1, &plane, left, top, cw, ch);
    Image {
        width: cw,
        height: ch,
        rgb,
        alpha: image.alpha.map(plane),
        gain: image.gain.map(plane),
    }
}

fn crop_pixels(w: usize, ch: usize, data: &[u8], left: usize, top: usize, cw: usize, ch_h: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch_h * ch];
    for y in 0..ch_h {
        let src = ((top + y) * w + left) * ch;
        let dst = y * cw * ch;
        out[dst..dst + cw * ch].copy_from_slice(&data[src..src + cw * ch]);
    }
    out
}

/// Nearest-neighbour resample of a single-channel image.
fn resample_nearest(data: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    let mut out = vec![0u8; tw * th];
    if w == 0 || h == 0 || tw == 0 || th == 0 {
        return out;
    }
    for y in 0..th {
        let sy = (y * h / th).min(h - 1);
        for x in 0..tw {
            let sx = (x * w / tw).min(w - 1);
            out[y * tw + x] = data[sy * w + sx];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Box helpers

pub(crate) struct BoxRef<'a> {
    pub(crate) kind: [u8; 4],
    pub(crate) payload: &'a [u8],
    /// Offset of `payload` from the start of the buffer passed to `boxes`.
    pub(crate) payload_start: usize,
}

pub(crate) fn boxes(data: &[u8], base: usize) -> Result<Vec<BoxRef<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = read_u32(data, pos)?;
        let kind = read_fourcc(data, pos + 4)?;
        let mut header = 8usize;
        let size = match size32 {
            0 => data.len() - pos,
            1 => {
                if pos + 16 > data.len() {
                    return err("truncated extended box size");
                }
                usize::try_from(read_u64(data, pos + 8)?)
                    .map_err(|_| Error("extended box size exceeds address space".into()))?
            }
            v => v as usize,
        };
        if size == 1 {
            header = 16;
        }
        if &kind == b"uuid" {
            header += 16;
        }
        if size < header {
            return err("invalid box size");
        }
        let Some(end) = pos.checked_add(size).filter(|&end| end <= data.len()) else {
            return err("invalid box size");
        };
        out.push(BoxRef {
            kind,
            payload: &data[pos + header..end],
            payload_start: base + pos + header,
        });
        pos = end;
    }
    Ok(out)
}

fn full_box(data: &[u8]) -> Result<(u8, u32)> {
    if data.len() < 4 {
        return err("box is too short for a full box header");
    }
    Ok((
        data[0],
        ((data[1] as u32) << 16) | ((data[2] as u32) << 8) | data[3] as u32,
    ))
}

pub(crate) fn read_u8(data: &[u8], pos: usize) -> Result<u8> {
    data.get(pos)
        .copied()
        .ok_or_else(|| Error("unexpected end of box".into()))
}

pub(crate) fn read_u16(data: &[u8], pos: usize) -> Result<u16> {
    if pos + 2 > data.len() {
        return err("unexpected end of box");
    }
    Ok(u16::from_be_bytes([data[pos], data[pos + 1]]))
}

pub(crate) fn read_u32(data: &[u8], pos: usize) -> Result<u32> {
    if pos + 4 > data.len() {
        return err("unexpected end of box");
    }
    Ok(u32::from_be_bytes([
        data[pos],
        data[pos + 1],
        data[pos + 2],
        data[pos + 3],
    ]))
}

pub(crate) fn read_u64(data: &[u8], pos: usize) -> Result<u64> {
    if pos + 8 > data.len() {
        return err("unexpected end of box");
    }
    Ok(u64::from_be_bytes([
        data[pos],
        data[pos + 1],
        data[pos + 2],
        data[pos + 3],
        data[pos + 4],
        data[pos + 5],
        data[pos + 6],
        data[pos + 7],
    ]))
}

fn read_fourcc(data: &[u8], pos: usize) -> Result<[u8; 4]> {
    if pos + 4 > data.len() {
        return err("unexpected end of box");
    }
    Ok([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
}

fn read_uint(data: &[u8], pos: &mut usize, size: usize) -> Result<u64> {
    if size == 0 {
        return Ok(0);
    }
    if *pos + size > data.len() || size > 8 {
        return err("unexpected end of box");
    }
    let mut value = 0u64;
    for &byte in &data[*pos..*pos + size] {
        value = (value << 8) | byte as u64;
    }
    *pos += size;
    Ok(value)
}

fn cstring(data: &[u8], pos: usize) -> String {
    let end = data[pos.min(data.len())..]
        .iter()
        .position(|&b| b == 0)
        .map(|n| pos + n)
        .unwrap_or(data.len());
    String::from_utf8_lossy(&data[pos.min(data.len())..end]).to_string()
}

pub(crate) fn fourcc(value: &[u8; 4]) -> String {
    value
        .iter()
        .map(|&b| {
            if b.is_ascii_graphic() || b == b' ' {
                b as char
            } else {
                '.'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// PNG writer (stored deflate blocks)

pub mod png {
    pub fn encode_rgb(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
        encode(width, height, rgb, 2)
    }

    pub fn encode_rgba(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
        encode(width, height, rgba, 6)
    }

    fn encode(width: usize, height: usize, pixels: &[u8], color_type: u8) -> Vec<u8> {
        let channels = if color_type == 6 { 4 } else { 3 };
        assert_eq!(pixels.len(), width * height * channels);
        let mut scanlines = Vec::with_capacity(height * (width * channels + 1));
        for row in pixels.chunks_exact(width * channels) {
            scanlines.push(0u8);
            scanlines.extend_from_slice(row);
        }
        let idat = zlib_store(&scanlines);
        let mut out = Vec::with_capacity(64 + idat.len());
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(width as u32).to_be_bytes());
        ihdr.extend_from_slice(&(height as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(&mut out, b"IDAT", &idat);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc = Crc32::new();
        crc.update(kind);
        crc.update(data);
        out.extend_from_slice(&crc.finish().to_be_bytes());
    }

    fn zlib_store(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 16);
        out.extend_from_slice(&[0x78, 0x01]);
        if data.is_empty() {
            out.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
        } else {
            let mut pos = 0usize;
            while pos < data.len() {
                let len = (data.len() - pos).min(65535);
                let final_block = pos + len == data.len();
                out.push(if final_block { 1 } else { 0 });
                out.extend_from_slice(&(len as u16).to_le_bytes());
                out.extend_from_slice(&(!(len as u16)).to_le_bytes());
                out.extend_from_slice(&data[pos..pos + len]);
                pos += len;
            }
        }
        let mut adler = Adler32::new();
        adler.update(data);
        out.extend_from_slice(&adler.finish().to_be_bytes());
        out
    }

    struct Crc32 {
        value: u32,
    }

    impl Crc32 {
        fn new() -> Crc32 {
            Crc32 { value: 0xffff_ffff }
        }

        fn update(&mut self, data: &[u8]) {
            for &byte in data {
                self.value ^= byte as u32;
                for _ in 0..8 {
                    let mask = (self.value & 1).wrapping_neg();
                    self.value = (self.value >> 1) ^ (0xedb8_8320 & mask);
                }
            }
        }

        fn finish(self) -> u32 {
            !self.value
        }
    }

    struct Adler32 {
        a: u32,
        b: u32,
    }

    impl Adler32 {
        fn new() -> Adler32 {
            Adler32 { a: 1, b: 0 }
        }

        fn update(&mut self, data: &[u8]) {
            for &byte in data {
                self.a = (self.a + byte as u32) % 65521;
                self.b = (self.b + self.a) % 65521;
            }
        }

        fn finish(self) -> u32 {
            (self.b << 16) | self.a
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_has_signature_and_crc() {
        let png = png::encode_rgb(2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.windows(4).any(|w| w == b"IHDR"));
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert!(png.windows(4).any(|w| w == b"IEND"));
    }

    #[test]
    fn grid_layout_parses_version_zero() {
        let data = [0, 0, 1, 1, 0x01, 0x00, 0x00, 0x80];
        assert_eq!(grid_layout(&data).unwrap(), (256, 128, 2, 2));
    }

    #[test]
    fn rgba_without_alpha_is_opaque_rgb() {
        let image = Image {
            width: 2,
            height: 1,
            rgb: vec![10, 20, 30, 40, 50, 60],
            alpha: None,
            gain: None,
        };
        let rgba = image.to_rgba();
        assert_eq!((rgba.width, rgba.height, rgba.has_alpha), (2, 1, false));
        assert_eq!(rgba.rgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
    }

    #[test]
    fn rgba_with_alpha_interleaves_alpha_plane() {
        let image = Image {
            width: 2,
            height: 1,
            rgb: vec![10, 20, 30, 40, 50, 60],
            alpha: Some(vec![7, 9]),
            gain: None,
        };
        let rgba = image.to_rgba();
        assert!(rgba.has_alpha);
        assert_eq!(rgba.rgba, vec![10, 20, 30, 7, 40, 50, 60, 9]);
        // The PNG path must keep emitting RGBA for the same image.
        let png = image.to_png();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    // In debug builds the mismatched-alpha case trips the
    // `debug_assert` in `to_rgba` by design (and would abort this
    // test); the graceful opaque fallback is exercised in release.
    #[cfg(not(debug_assertions))]
    #[test]
    fn rgba_with_wrong_alpha_length_falls_back_to_opaque() {
        let image = Image {
            width: 2,
            height: 1,
            rgb: vec![10, 20, 30, 40, 50, 60],
            alpha: Some(vec![7]),
            gain: None,
        };
        let rgba = image.to_rgba();
        assert!(!rgba.has_alpha);
        assert_eq!(rgba.rgba, vec![10, 20, 30, 255, 40, 50, 60, 255]);
    }

    #[test]
    fn decode_rgba_rejects_garbage_by_name() {
        let err = decode_rgba(b"nope").unwrap_err();
        assert!(err.0.contains("HEIF"), "unexpected message: {err}");
    }

    #[test]
    fn rotation_is_reversible() {
        let image = Image {
            width: 2,
            height: 3,
            rgb: (0..18).collect(),
            alpha: None,
            gain: None,
        };
        let rotated = apply_mirror_rotation(image.clone(), 1, None);
        assert_eq!((rotated.width, rotated.height), (3, 2));
        let back = apply_mirror_rotation(rotated, 3, None);
        assert_eq!(back, image);
    }

    fn aux_c(urn: &str) -> Property {
        let mut payload = vec![0u8; 4];
        payload.extend_from_slice(urn.as_bytes());
        payload.push(0);
        Property {
            kind: *b"auxC",
            payload,
            essential: false,
        }
    }

    fn test_item(id: u32, item_type: &[u8; 4]) -> Item {
        Item {
            id,
            item_type: *item_type,
            name: String::new(),
            construction_method: 0,
            base_offset: 0,
            extents: Vec::new(),
        }
    }

    fn aux_file(
        items: Vec<Item>,
        refs: Vec<([u8; 4], u32, Vec<u32>)>,
        props: Vec<Property>,
        assoc: Vec<(u32, Vec<(bool, usize)>)>,
    ) -> File<'static> {
        File {
            data: &[],
            idat: None,
            primary: 1,
            items,
            refs,
            props,
            assoc,
        }
    }

    #[test]
    fn auxc_full_box_type_is_parsed() {
        let file = aux_file(
            vec![test_item(1, b"hvc1"), test_item(2, b"hvc1")],
            vec![],
            vec![
                aux_c("urn:mpeg:hevc:2015:auxid:1"),
                aux_c("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"),
            ],
            vec![(2, vec![(true, 1)]), (1, vec![(false, 2)])],
        );
        assert_eq!(
            file.item_props(2).aux_type.as_deref(),
            Some("urn:mpeg:hevc:2015:auxid:1")
        );
        assert_eq!(
            file.item_props(1).aux_type.as_deref(),
            Some("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha")
        );
        assert!(is_alpha_aux_type("urn:mpeg:hevc:2015:auxid:1"));
        assert!(is_alpha_aux_type(
            "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"
        ));
        assert!(!is_alpha_aux_type(
            "tag:apple.com,2023:photo:aux:styledeltamap"
        ));
        assert!(!is_alpha_aux_type(
            "urn:com:apple:photo:2020:aux:hdrgainmap"
        ));
        assert!(!is_alpha_aux_type(
            "urn:mpeg:mpegB:cicp:systems:auxiliary:depth"
        ));
    }

    #[test]
    fn non_alpha_aux_items_are_ignored() {
        // The first auxl target is Apple's styledeltamap grid: before the
        // auxC check this failed with "unsupported HEIF alpha item type
        // 'grid'".  A gain map follows it.
        let file = aux_file(
            vec![
                test_item(1, b"hvc1"),
                test_item(2, b"grid"),
                test_item(3, b"hvc1"),
            ],
            vec![(*b"auxl", 2, vec![1]), (*b"auxl", 3, vec![1])],
            vec![
                aux_c("tag:apple.com,2023:photo:aux:styledeltamap"),
                aux_c("urn:com:apple:photo:2020:aux:hdrgainmap"),
            ],
            vec![(2, vec![(true, 1)]), (3, vec![(true, 2)])],
        );
        assert_eq!(file.decode_alpha_for(1, 64, 48).unwrap(), None);
    }

    #[test]
    fn alpha_aux_item_is_selected_past_non_alpha_ones() {
        // Item 2 is a non-alpha grid; item 3 claims to be alpha with an
        // item type the decoder does not know, so the error must name
        // 'zzzz' (proving 2 was skipped and 3 selected).
        let file = aux_file(
            vec![
                test_item(1, b"hvc1"),
                test_item(2, b"grid"),
                test_item(3, b"zzzz"),
            ],
            vec![(*b"auxl", 2, vec![1]), (*b"auxl", 3, vec![1])],
            vec![
                aux_c("tag:apple.com,2023:photo:aux:styledeltamap"),
                aux_c("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"),
            ],
            vec![(2, vec![(true, 1)]), (3, vec![(true, 2)])],
        );
        let error = file.decode_alpha_for(1, 64, 48).unwrap_err();
        assert!(error.0.contains("'zzzz'"), "unexpected error: {error}");
    }

    fn block_cfg(comps: Vec<UncComp>, interleave: u8, block_size: u32, flags: u8, pixel_size: u32) -> UncConfig {
        UncConfig {
            profile: 0,
            comps,
            sampling: 0,
            interleave,
            block_size,
            flags,
            pixel_size,
            row_align: 0,
            tile_align: 0,
            tile_cols: 1,
            tile_rows: 1,
        }
    }

    #[test]
    fn unc_config_parses_block_packing_fields() {
        // uncC v0 with 3 8-bit components and block_size=3, flags=0x60
        // (block_pad_lsb | block_little_endian), pixel_size=3.
        let mut payload = Vec::new();
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&3u32.to_be_bytes());
        for i in 0..3u16 {
            payload.extend_from_slice(&i.to_be_bytes());
            payload.extend_from_slice(&[7, 0, 0]);
        }
        payload.extend_from_slice(&[0, 1, 3, 0x60]);
        payload.extend_from_slice(&3u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        let cfg = parse_unc_config(&payload).expect("parse uncC");
        assert_eq!(cfg.block_size, 3);
        assert_eq!(cfg.flags, 0x60);
        assert_eq!(cfg.pixel_size, 3);
        assert!(cfg.block_pad_lsb());
        assert!(cfg.block_little_endian());
        assert!(!cfg.block_reversed());
        assert!(!cfg.components_little_endian());
    }

    #[test]
    fn block_pixel_interleave_unpacks_components() {
        // 2x1 RGB8 pixels in 3-byte big-endian blocks.
        let comps = vec![
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
        ];
        let cfg = block_cfg(comps, 1, 3, 0, 3);
        let raw = [1, 2, 3, 4, 5, 6];
        let planes = decode_unci_layout(&cfg, &[4, 5, 6], &raw, 2, 1).unwrap();
        assert_eq!(planes[0].data, vec![1, 4]);
        assert_eq!(planes[1].data, vec![2, 5]);
        assert_eq!(planes[2].data, vec![3, 6]);
    }

    #[test]
    fn block_pixel_pad_lsb_reversed_little_endian() {
        // RGBA8 little-endian, reversed component order and LSB padding.
        let comps = vec![
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
            UncComp { bit_depth: 8, format: 0, align_size: 0 },
        ];
        let cfg = block_cfg(comps, 1, 4, 0x20 | 0x10 | 0x40, 4);
        // pad_lsb + reversed puts component 0 in the most significant byte;
        // little-endian blocks therefore store the components in reverse byte order.
        let raw = [10, 20, 30, 40, 50, 60, 70, 80];
        let planes = decode_unci_layout(&cfg, &[4, 5, 6, 7], &raw, 2, 1).unwrap();
        assert_eq!(planes[0].data, vec![40, 80]);
        assert_eq!(planes[1].data, vec![30, 70]);
        assert_eq!(planes[2].data, vec![20, 60]);
        assert_eq!(planes[3].data, vec![10, 50]);
    }

    #[test]
    fn block_component_pack_pads_and_aligns() {
        // Two 12-bit components in 2-byte blocks, pad_lsb, little endian,
        // row_align 4 bytes and tile_align 8 bytes.
        let comps = vec![
            UncComp { bit_depth: 12, format: 0, align_size: 0 },
            UncComp { bit_depth: 12, format: 0, align_size: 0 },
        ];
        let mut cfg = block_cfg(comps, 0, 2, 0x20 | 0x40, 0);
        cfg.row_align = 4;
        cfg.tile_align = 8;
        // 1x2 image: two rows per component, each row 2 bytes padded to 4.
        // Values 0x123 and 0x456 (shifted left 4 for pad_lsb).
        let mut raw = Vec::new();
        for v in [0x123u16, 0x456] {
            raw.extend_from_slice(&(v << 4).to_le_bytes());
            raw.extend_from_slice(&[0, 0]);
        }
        // tile_align pads the 8-byte component to 8, then next component follows.
        for v in [0x789u16, 0xabcu16] {
            raw.extend_from_slice(&(v << 4).to_le_bytes());
            raw.extend_from_slice(&[0, 0]);
        }
        let planes = decode_unci_layout(&cfg, &[4, 5], &raw, 1, 2).unwrap();
        assert_eq!(planes[0].data, vec![0x123, 0x456]);
        assert_eq!(planes[1].data, vec![0x789, 0xabc]);
    }

    #[test]
    fn block_packing_rejects_multi_y_by_name() {
        let comps = vec![UncComp { bit_depth: 8, format: 0, align_size: 0 }];
        let cfg = block_cfg(comps, 5, 1, 0, 1);
        let err = decode_unci_layout(&cfg, &[1], &[0], 1, 1).unwrap_err();
        assert!(err.0.contains("multi-Y block packing"), "{err}");
    }

    #[test]
    fn grids_must_have_a_reasonable_size() {
        let grid = |w: u32, h: u32| {
            let mut data = vec![1, 0, 0, 0];
            data.extend(w.to_be_bytes());
            data.extend(h.to_be_bytes());
            grid_layout(&data)
        };
        assert_eq!(grid(16384, 16384).unwrap(), (16384, 16384, 1, 1));
        assert!(grid(16384, 16385).unwrap_err().0.contains("too large"));
        assert!(grid(u32::MAX, u32::MAX).unwrap_err().0.contains("too large"));
        assert!(grid(0, 8).unwrap_err().0.contains("no pixels"));
        assert!(grid(8, 0).unwrap_err().0.contains("no pixels"));
    }

    /// A 2x2 grid whose tiles are all item `tile`, read from `data`.
    fn nested_grid_file(data: &[u8], tile: u32) -> File<'_> {
        let grid = |id| {
            let mut item = test_item(id, b"grid");
            item.extents = vec![Extent { offset: 0, length: data.len() as u64 }];
            item
        };
        File {
            data,
            idat: None,
            primary: 1,
            items: vec![grid(1), grid(2), test_item(3, b"iden")],
            refs: vec![
                (*b"dimg", 1, vec![tile; 4]),
                (*b"dimg", 2, vec![1; 4]),
                (*b"dimg", 3, vec![1]),
            ],
            props: Vec::new(),
            assoc: Vec::new(),
        }
    }

    #[test]
    fn grids_inside_grids_are_rejected() {
        let layout = [0, 0, 1, 1, 0, 64, 0, 64];
        // Itself, another grid, and itself through an identity item.
        for tile in [1, 2, 3] {
            let file = nested_grid_file(&layout, tile);
            let error = file.decode_primary().unwrap_err();
            assert!(error.0.contains("inside a grid"), "{tile}: {error}");
            if tile != 3 {
                let item = file.item(1).unwrap();
                let error = file.decode_alpha_item(item, &ItemProps::default(), None).unwrap_err();
                assert!(error.0.contains("inside a grid"), "{tile}: {error}");
            }
        }
    }

    #[test]
    fn alpha_grid_tiles_are_stitched_and_cropped() {
        // 2x2 grid of 4x6 tiles cropped to 7x11.
        let mut grid = TileGrid::new((7, 11), 2, 2);
        grid.check((4, 6)).unwrap();
        let mut plane = vec![0; 77];
        for (index, value) in [10, 20, 30, 40].into_iter().enumerate() {
            grid.place(index, &[value; 24], &mut plane, 1);
        }
        let at = |x: usize, y: usize| plane[y * 7 + x];
        assert_eq!(at(0, 0), 10);
        assert_eq!(at(3, 5), 10);
        assert_eq!(at(4, 0), 20);
        assert_eq!(at(6, 5), 20);
        assert_eq!(at(0, 6), 30);
        assert_eq!(at(3, 10), 30);
        assert_eq!(at(4, 6), 40);
        assert_eq!(at(6, 10), 40);
    }

    /// MSB-first bit writer for constructing synthetic `mini` boxes.
    struct MiniBits {
        bits: Vec<u8>,
        bytes: Vec<u8>,
    }

    impl MiniBits {
        fn new() -> Self {
            MiniBits { bits: Vec::new(), bytes: Vec::new() }
        }
        fn u(&mut self, v: u32, n: u32) {
            for i in (0..n).rev() {
                self.bits.push(((v >> i) & 1) as u8);
            }
        }
        fn flag(&mut self, v: bool) {
            self.u(u32::from(v), 1);
        }
        fn align(&mut self) {
            while self.bits.len() % 8 != 0 {
                self.bits.push(0);
            }
        }
        fn bytes(&mut self, data: &[u8]) {
            self.align();
            self.bytes.extend_from_slice(data);
        }
        fn finish(self) -> Vec<u8> {
            let mut bits = self.bits;
            while bits.len() % 8 != 0 {
                bits.push(0);
            }
            let mut out = Vec::with_capacity(bits.len() / 8 + self.bytes.len());
            for chunk in bits.chunks(8) {
                let mut v = 0u8;
                for &bit in chunk {
                    v = (v << 1) | bit;
                }
                out.push(v);
            }
            out.extend_from_slice(&self.bytes);
            out
        }
    }

    fn synthetic_mini_hdr() -> Vec<u8> {
        let mut b = MiniBits::new();
        b.u(0, 2); // version
        b.flag(false); // explicit codec types
        b.flag(false); // float
        b.flag(true); // full range
        b.flag(false); // alpha
        b.flag(true); // explicit cicp
        b.flag(true); // hdr
        b.flag(false); // icc
        b.flag(false); // exif
        b.flag(false); // xmp
        b.u(1, 2); // chroma 4:2:0
        b.u(0, 3); // orientation 1
        b.flag(false); // large dimensions
        b.u(63, 7); // width 64
        b.u(47, 7); // height 48
        b.flag(true); b.flag(true); // chroma centered
        b.flag(false); // 8 bit
        b.u(1, 8); b.u(13, 8); b.u(6, 8); // CICP
        b.flag(true); // gainmap
        b.flag(true); // same dimensions
        b.u(6, 8); // gainmap matrix
        b.flag(true); // gainmap full range
        b.u(1, 2); // gainmap chroma 4:2:0
        b.flag(true); b.flag(true);
        b.flag(false); // gainmap not float
        b.flag(false); // gainmap 8 bit
        b.flag(false); // no tmap icc
        b.flag(true); // tmap explicit cicp
        b.u(1, 8); b.u(13, 8); b.u(6, 8);
        b.flag(true); // tmap full range
        // Main HDR metadata: flags then payloads (clli and mdcv).
        b.flag(true); b.flag(true); b.flag(false);
        b.flag(false); b.flag(false); b.flag(false);
        b.u(1000, 16); b.u(400, 16); // clli
        for (x, y) in [(13250u32, 34500u32), (7500, 3000), (34000, 16000)] {
            b.u(x, 16); b.u(y, 16);
        }
        b.u(15635, 16); b.u(16450, 16);
        b.u(10000000, 32); b.u(1, 32); // mdcv
        // Tone-mapped HDR metadata: flags then payloads (clli only).
        b.flag(true); b.flag(false); b.flag(false);
        b.flag(false); b.flag(false); b.flag(false);
        b.u(900, 16); b.u(300, 16); // tmap clli
        // Chunk sizes: large_metadata (gainmap present), config, data.
        b.flag(false); // large metadata
        b.flag(true); // large config
        b.flag(false); // large item data
        b.u(4, 10); // gainmap metadata size
        b.u(7, 15); // gainmap data size
        b.u(0, 12); // gainmap config reuses main
        b.u(3, 12); // main config size
        b.u(10, 15); // main data size - 1 => 11
        b.align();
        b.bytes(b"CFG");
        b.bytes(b"GM01");
        b.bytes(b"GM-DATA");
        b.bytes(b"MAIN-DATA11");
        b.finish()
    }

    #[test]
    fn mini_hdr_gainmap_parses_metadata_and_offsets() {
        let payload = synthetic_mini_hdr();
        let img = mini::parse(&payload, 100, u32::from_be_bytes(*b"heic")).unwrap();
        assert_eq!((img.width, img.height), (64, 48));
        assert_eq!(img.codec_config, b"CFG");
        assert_eq!(img.data_size, 11);
        assert_eq!(img.hdr_props.len(), 2);
        assert_eq!(img.hdr_props[0].0, *b"clli");
        assert_eq!(img.hdr_props[0].1, vec![0x03, 0xe8, 0x01, 0x90]);
        assert_eq!(img.hdr_props[1].0, *b"mdcv");
        assert_eq!(img.hdr_props[1].1.len(), 24);
        let gm = img.gain_map.unwrap();
        assert_eq!((gm.aux.width, gm.aux.height), (64, 48));
        assert_eq!(gm.aux.data_size, 7);
        assert_eq!(gm.aux.codec_config, b"CFG");
        assert_eq!(gm.metadata, b"GM01");
        assert_eq!(gm.tmap_matrix, 6);
        assert_eq!(gm.tmap_full_range, true);
        assert_eq!(gm.tmap_hdr_props.len(), 1);
        assert_eq!(gm.tmap_hdr_props[0].0, *b"clli");
        assert_eq!(gm.tmap_hdr_props[0].1, vec![0x03, 0x84, 0x01, 0x2c]);
        // Main data follows the byte-aligned header and the config/metadata/
        // gain-map chunks in Annex O order.
        let main_start = img.data_offset as usize - 100;
        assert_eq!(&payload[main_start..main_start + 11], b"MAIN-DATA11");
        assert_eq!(&payload[main_start - 7..main_start], b"GM-DATA");
        assert_eq!(&payload[main_start - 11..main_start - 7], b"GM01");
        assert_eq!(&payload[main_start - 14..main_start - 11], b"CFG");
    }

    #[test]
    fn mini_metadata_exposes_hdr_and_gain_map_properties() {
        let payload = synthetic_mini_hdr();
        let mut file = Vec::new();
        let mut ftyp = b"mif3heicmif3heic".to_vec();
        ftyp[4..8].copy_from_slice(b"heic");
        file.extend_from_slice(&((8 + ftyp.len()) as u32).to_be_bytes());
        file.extend_from_slice(b"ftyp");
        file.extend_from_slice(&ftyp);
        file.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        file.extend_from_slice(b"mini");
        file.extend_from_slice(&payload);
        let meta = mini_metadata(&file).unwrap();
        assert_eq!(meta.hdr_properties.len(), 2);
        assert_eq!(meta.hdr_properties[0].0, "clli");
        assert_eq!(meta.hdr_properties[0].1, vec![0x03, 0xe8, 0x01, 0x90]);
        assert_eq!(meta.hdr_properties[1].0, "mdcv");
        let gm = meta.gain_map.unwrap();
        assert_eq!((gm.width, gm.height), (64, 48));
        assert_eq!(gm.data_size, 7);
        assert_eq!(gm.metadata, b"GM01");
        assert_eq!(gm.tmap_matrix, 6);
        assert!(gm.tmap_full_range);
        assert_eq!(gm.tmap_hdr_properties.len(), 1);
        assert_eq!(gm.tmap_hdr_properties[0].0, "clli");
        assert_eq!(gm.tmap_hdr_properties[0].1, vec![0x03, 0x84, 0x01, 0x2c]);
        assert!(!meta.has_alpha);
    }

    fn synthetic_mini_explicit(infe: &[u8; 4], config: &[u8; 4]) -> Vec<u8> {
        let mut b = MiniBits::new();
        b.u(0, 2); // version
        b.flag(true); // explicit codec types
        b.flag(false); // float
        b.flag(true); // full range
        b.flag(false); // alpha
        b.flag(false); // explicit cicp (defaults)
        b.flag(false); // hdr
        b.flag(false); // icc
        b.flag(false); // exif
        b.flag(false); // xmp
        b.u(0, 2); // chroma 4:4:4
        b.u(0, 3); // orientation 1
        b.flag(false); // large dimensions
        b.u(63, 7); // width 64
        b.u(47, 7); // height 48
        b.flag(false); // 8 bit
        b.u(u32::from_be_bytes(*infe), 32);
        b.u(u32::from_be_bytes(*config), 32);
        b.flag(false); // large codec config
        b.flag(false); // large item data
        b.u(3, 3); // main config size
        b.u(10, 15); // main data size - 1 => 11
        b.align();
        b.bytes(b"CFG");
        b.bytes(b"MAIN-DATA11");
        b.finish()
    }

    #[test]
    fn mini_explicit_codec_types_override_and_validate() {
        // Explicit hvc1/hev1 with hvcC is accepted under an heic brand.
        for (infe, expected) in [(*b"hvc1", *b"hvc1"), (*b"hev1", *b"hev1")] {
            let p = synthetic_mini_explicit(&infe, b"hvcC");
            let img = mini::parse(&p, 0, u32::from_be_bytes(*b"heic")).unwrap();
            assert_eq!(img.item_type, expected);
        }
        // Unsupported infe_type is rejected by name.
        let p = synthetic_mini_explicit(b"zzzz", b"hvcC");
        let err = mini::parse(&p, 0, u32::from_be_bytes(*b"heic")).unwrap_err();
        assert!(err.contains("infe_type"), "unexpected error: {err}");
        // infe_type/config_type mismatch is rejected.
        let p = synthetic_mini_explicit(b"av01", b"hvcC");
        let err = mini::parse(&p, 0, u32::from_be_bytes(*b"av01")).unwrap_err();
        assert!(err.contains("config_type"), "unexpected error: {err}");
        // Conflicting explicit type vs ftyp brand is rejected.
        let p = synthetic_mini_explicit(b"av01", b"av1C");
        let err = mini::parse(&p, 0, u32::from_be_bytes(*b"heic")).unwrap_err();
        assert!(err.contains("conflicting"), "unexpected error: {err}");
    }

    fn unc_payload(
        interleave: u8,
        block_size: u8,
        tile_cols_minus_one: u32,
        tile_rows_minus_one: u32,
    ) -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&0u32.to_be_bytes()); // version/flags
        p.extend_from_slice(&0u32.to_be_bytes()); // profile
        p.extend_from_slice(&3u32.to_be_bytes()); // component count
        for i in 0..3u16 {
            p.extend_from_slice(&i.to_be_bytes());
            p.extend_from_slice(&[7, 0, 0]); // 8-bit unsigned, align 0
        }
        p.extend_from_slice(&[0, interleave, block_size, 0]);
        p.extend_from_slice(&0u32.to_be_bytes()); // pixel_size
        p.extend_from_slice(&0u32.to_be_bytes()); // row_align
        p.extend_from_slice(&0u32.to_be_bytes()); // tile_align
        p.extend_from_slice(&tile_cols_minus_one.to_be_bytes());
        p.extend_from_slice(&tile_rows_minus_one.to_be_bytes());
        p
    }

    #[test]
    fn unc_config_rejects_tile_count_overflow() {
        assert!(parse_unc_config(&unc_payload(1, 0, u32::MAX, 0)).is_none());
        assert!(parse_unc_config(&unc_payload(1, 0, 0, u32::MAX)).is_none());
    }

    #[test]
    fn unci_rejects_multi_y_without_block_packing() {
        let cfg = parse_unc_config(&unc_payload(5, 0, 0, 0)).unwrap();
        let err = decode_unci_layout(&cfg, &[4, 5, 6], &[0u8; 64], 8, 6).unwrap_err();
        assert!(err.0.contains("multi-Y"), "unexpected error: {err}");
    }

    #[test]
    fn unci_rejects_tile_counts_exceeding_dimensions() {
        let cfg = parse_unc_config(&unc_payload(1, 1, 99, 0)).unwrap();
        let err = decode_unci_blocks(&cfg, &[4, 5, 6], &[0u8; 64], 8, 6).unwrap_err();
        assert!(err.0.contains("tile counts"), "unexpected error: {err}");
        let cfg = parse_unc_config(&unc_payload(1, 0, 99, 0)).unwrap();
        let err = decode_unci_layout(&cfg, &[4, 5, 6], &[0u8; 64], 8, 6).unwrap_err();
        assert!(err.0.contains("tile counts"), "unexpected error: {err}");
    }

    #[test]
    fn boxes_reject_overflowing_extended_size() {
        let mut data = 16u32.to_be_bytes().to_vec();
        data.extend_from_slice(b"ftyp");
        data.extend_from_slice(b"mif1\0\0\0\0");
        data.extend_from_slice(&1u32.to_be_bytes());
        data.extend_from_slice(b"free");
        data.extend_from_slice(&u64::MAX.to_be_bytes());
        data.extend_from_slice(&[0; 8]);
        let Err(err) = boxes(&data, 0) else {
            panic!("overflowing extended box size was accepted");
        };
        assert!(err.0.contains("invalid box size"), "unexpected error: {err}");
    }

    #[test]
    fn identity_planes_are_green_blue_red() {
        let color = Color { primaries: 1, transfer: 1, matrix: 0, full_range: true, has_colr: true };
        for (bit_depth, shift) in [(8, 0), (10, 2)] {
            let plane = |v: u16| oc_hevc::picture::Plane { width: 1, height: 1, data: vec![v << shift] };
            let image = planes_to_image(
                &plane(20), &plane(30), &plane(10), 1, 1, 1, 1, bit_depth, &color, false,
            );
            assert_eq!(image.unwrap().rgb, [10, 20, 30], "{bit_depth} bits");
        }
    }

    #[test]
    fn identity_samples_are_rounded_and_stay_in_range() {
        let color = Color { primaries: 1, transfer: 1, matrix: 0, full_range: true, has_colr: true };
        let gray = |bit_depth: u32, v: u16| {
            let plane = oc_hevc::picture::Plane { width: 1, height: 1, data: vec![v] };
            let image = planes_to_image(&plane, &plane, &plane, 1, 1, 1, 1, bit_depth, &color, false);
            image.unwrap().rgb[0]
        };
        for (bit_depth, max) in [(8, 255u16), (10, 1023), (12, 4095), (16, 65535)] {
            for v in (0..=max).step_by(1 + max as usize / 997) {
                let want = (v as f64 / max as f64 * 255.0).round() as u8;
                assert_eq!(gray(bit_depth, v), want, "{v} in {bit_depth} bits");
            }
            assert_eq!(gray(bit_depth, max), 255);
        }
        // A damaged file can have samples above its depth.
        assert_eq!((gray(8, 256), gray(10, 1024)), (255, 255));
    }

    #[test]
    fn memory_is_limited_by_what_the_file_has() {
        // Tiles that are far larger than the picture of the grid.
        let check = |out, rows, cols, tile| TileGrid::new(out, rows, cols).check(tile);
        assert!(check((4032, 3024), 6, 8, (512, 512)).is_ok());
        assert!(check((4032, 3024), 6, 9, (512, 512)).is_err());
        assert!(check((64, 64), 256, 256, (4096, 4096)).is_err());
        // One column, whose tiles together are far too high.
        assert!(check((64, 1 << 20), 200, 1, (64, 1 << 16)).is_err());
        let mut grid = TileGrid::new((4032, 3024), 6, 8);
        assert_eq!(grid.max_pixels(), 4032 * 3072);
        grid.check((512, 512)).unwrap();
        assert_eq!(grid.max_pixels(), 512 * 512);
        assert!(grid.check((512, 512)).is_ok() && grid.check((512, 513)).is_err());
        assert_eq!(TileGrid::new((64, 64), 1, 1).max_pixels(), 1024 * 1024);

        // An item that repeats the bytes of the file.
        let data = vec![0u8; 1000];
        let mut file = nested_grid_file(&data, 1);
        let mut item = test_item(9, b"hvc1");
        item.extents = vec![Extent { offset: 0, length: 500 }; 2];
        assert_eq!(file.item_payload(&item).unwrap().len(), 1000);
        item.extents = vec![Extent { offset: 0, length: 1000 }; 60_000];
        assert!(file.item_payload(&item).is_err());
        file.items.clear();

        // Uncompressed images need their samples in the file.
        let cfg = block_cfg(vec![UncComp { bit_depth: 8, format: 0, align_size: 0 }; 3], 1, 0, 0, 0);
        for (w, h) in [(16384, 16384), (1 << 20, 1 << 20), (usize::MAX, 2)] {
            assert!(decode_unci_layout(&cfg, &[4, 5, 6], &[0; 100], w, h).is_err());
        }

        // Components that have no meaning, or too many of them.
        let comps = |n: usize| vec![UncComp { bit_depth: 1, format: 0, align_size: 0 }; n];
        let cfg = |n: usize| block_cfg(comps(n), 1, 0, 0, 0);
        assert_eq!(check_unci(&cfg(4), &[4, 5, 6, 7], 100, 10).unwrap(), 4000);
        assert!(check_unci(&cfg(4), &[4, 5, 6, 99], 100, 10).is_err());
        assert!(check_unci(&cfg(4), &[4, 5, 6], 100, 10).is_err());
        assert!(check_unci(&cfg(1000), &[4; 1000], 100, 10).is_err());
        assert!(check_unci(&cfg(4), &[4, 5, 6, 7], 16384, 16384).is_err());

        // Stored and copied bytes both count.
        let stored = [1, 5, 0, 0xFA, 0xFF, 1, 2, 3, 4, 5];
        assert_eq!(inflate_raw(&stored, 5).unwrap(), (vec![1, 2, 3, 4, 5], 10));
        assert!(inflate_raw(&stored, 4).is_err());
        // "a", and 258 copies of it.
        let copies = [0x4B, 0x1C, 0x05, 0x00];
        let (out, _) = inflate_raw(&copies, 1000).unwrap();
        assert!(out.len() > 250 && inflate_raw(&copies, 200).is_err());
        let brotli = [0x0b, 0x02, 0x80, b'h', b'e', b'l', b'l', b'o', 0x03];
        assert_eq!(brotli::decompress(&brotli).unwrap().0, b"hello");
        assert!(brotli::decompress_at_most(&brotli, 5).is_ok());
        assert!(brotli::decompress_at_most(&brotli, 4).is_err());
    }
}
