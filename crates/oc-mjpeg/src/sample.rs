//! A sample of a container: one image, or the two fields of a frame.
//!
//! The OpenDML AVI File Format Extensions (chapter 7) put the two fields of
//! an interlaced frame into one chunk, as two images of half the height. The
//! polarity in the AVI1 segment says which is which, and the first field
//! starts at the line above the second (their table of 5.0: lines 20 and
//! 283 of a 525-line signal). QuickTime does the same for Motion JPEG A.

use crate::error::{Error, Result};
use crate::marker::{Avi1, Field};
use crate::scan::Plane;
use crate::split::split_frames;
use crate::{probe, reconstruct, Decoder, Info, Picture};

/// What the container says of the pictures in a track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Container {
    /// Lines of a picture. An image with about half as many is a field.
    pub height: Option<usize>,
    /// The field that is stored first has the lines 1, 3 and so on instead of
    /// 0, 2 and so on, whatever its AVI1 segment says.
    pub second_field_on_top: bool,
}

impl Decoder {
    /// Decodes a sample of a container: the image in it, or the frame whose
    /// two fields it holds. A lone field gives both, each line twice, as the
    /// OpenDML extensions ask for. `None` when there are only tables.
    pub fn decode_sample(&mut self, sample: &[u8], container: &Container) -> Result<Option<Picture>> {
        let mut first: Option<Picture> = None;
        for image in images(sample) {
            let Some(picture) = &first else {
                let Some((picture, still)) = self.picture(image, &mut reconstruct)? else {
                    continue;
                };
                if still {
                    return Ok(Some(picture));
                }
                first = Some(picture);
                continue;
            };
            if !picture.is_field(container, true) {
                break;
            }
            let first = first.take().expect("just seen");
            return match self.picture(image, &mut reconstruct) {
                Ok(Some((second, _))) if same_shape(&first, &second) => {
                    weave(first, second, container).map(Some)
                }
                // No field of this frame.
                _ if !first.is_field(container, false) => Ok(Some(first)),
                Ok(_) => alone(first, Error::Malformed("fields of different sizes"), self.tolerant),
                Err(error) => alone(first, error, self.tolerant),
            };
        }
        Ok(match first {
            Some(picture) if picture.is_field(container, false) => {
                let second = picture.clone();
                Some(weave(picture, second, container)?)
            }
            first => first,
        })
    }

    /// [`Decoder::prepare`] for a sample: keeps the tables of every image in
    /// it, and hands back the decoder for [`Decoder::decode_sample`].
    pub fn prepare_sample(&mut self, sample: &[u8]) -> Result<Option<Decoder>> {
        let before = self.without_scan();
        let mut found = None;
        for image in images(sample) {
            match self.prepare(image) {
                Ok(None) => {}
                Ok(Some(_)) if found.is_none() => found = Some(before.clone()),
                Err(error) if found.is_none() => return Err(error),
                // Whatever is wrong with the second field, the decoder of the
                // sample finds it, too.
                _ => break,
            }
        }
        Ok(found)
    }
}

/// What the first image of a sample says, and how many fields of a picture
/// [`Decoder::decode_sample`] finds in the sample: none if the image is whole.
pub fn probe_sample(sample: &[u8], container: &Container) -> Result<(Info, usize)> {
    // Tables can come first.
    let no_frame = Error::Malformed("data ends before a frame header");
    let mut infos = images(sample).into_iter().map(probe).skip_while(|info| *info == Err(no_frame.clone()));
    let first = infos.next().unwrap_or(Err(no_frame.clone()))?;
    let marked = first.avi1.is_some_and(|avi1| avi1.field != Field::Frame);
    let height = first.height as usize;
    let fields = match infos.next() {
        _ if first.multi_picture => 0,
        Some(Ok(second))
            if is_field(height, marked, container, true)
                && first.width == second.width
                && first.height.abs_diff(second.height) <= 1
                && first.sampling == second.sampling =>
        {
            2
        }
        _ => usize::from(is_field(height, marked, container, false)),
    };
    Ok((first, fields))
}

fn images(sample: &[u8]) -> Vec<&[u8]> {
    match split_frames(sample) {
        // Says that there is no image.
        none if none.is_empty() => vec![sample],
        images => images,
    }
}

/// Whether an image with so many lines is a field of a picture, as far as it
/// is known. It may be marked as one, and have another image after it.
fn is_field(height: usize, marked: bool, container: &Container, another: bool) -> bool {
    match container.height {
        Some(whole) => 2 * whole > 3 * height || (marked && another),
        None => marked || another,
    }
}

impl Picture {
    fn is_field(&self, container: &Container, another: bool) -> bool {
        is_field(self.height, field_of(self) != Field::Frame, container, another)
    }
}

fn field_of(picture: &Picture) -> Field {
    picture.avi1.map_or(Field::Frame, |avi1| avi1.field)
}

/// Whether both can be fields of one picture. With an odd number of lines one
/// has a line more.
fn same_shape(first: &Picture, second: &Picture) -> bool {
    first.width == second.width
        && first.height.abs_diff(second.height) <= 1
        && first.sampling == second.sampling
        && first.precision == second.precision
}

/// The first field, for both, if that is good enough.
fn alone(first: Picture, error: Error, tolerant: bool) -> Result<Option<Picture>> {
    if !tolerant {
        return Err(error);
    }
    let mut second = first.clone();
    second.damage = Some(error);
    weave(first, second, &Container::default()).map(Some)
}

fn weave(first: Picture, second: Picture, container: &Container) -> Result<Picture> {
    let first_on_top = (field_of(&first), field_of(&second)) != (Field::Even, Field::Odd);
    let height = first.height + second.height;
    if (first.width * height) as u64 > crate::MAX_SAMPLES {
        return Err(Error::Unsupported("frames over 2^26 samples"));
    }
    let vertical = |picture: &Picture| picture.sampling.iter().map(|&(_, v)| v as usize).max().unwrap_or(1);
    let most = vertical(&first);
    let planes = first.planes.iter().zip(&second.planes).zip(&first.sampling);
    let planes = planes
        .map(|((first, second), &(_, v))| {
            let (top, bottom) = match first_on_top != container.second_field_on_top {
                true => (first, second),
                false => (second, first),
            };
            Plane::weave(top, bottom, (height * v as usize).div_ceil(most))
        })
        .collect();
    Ok(Picture {
        height,
        planes,
        avi1: first.avi1.map(|avi1| Avi1 { field: Field::Frame, ..avi1 }),
        interlaced: true,
        damage: first.damage.or(second.damage),
        ..first
    })
}
