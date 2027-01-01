//! A sample of a container: one image, or the two fields of a frame.
//!
//! The OpenDML AVI File Format Extensions (chapter 7) put the two fields of
//! an interlaced frame into one chunk, as two images of half the height. The
//! polarity in the AVI1 segment says which is which, and the first field
//! starts at the line above the second (their table of 5.0: lines 20 and
//! 283 of a 525-line signal). QuickTime does the same for Motion JPEG A.

use crate::error::{Error, Result};
use crate::idct::Exact;
use crate::marker::{Avi1, Field};
use crate::scan::Plane;
use crate::split::split_frames;
use crate::{probe, Decoder, Info, Picture};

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
        let mut first: Option<Image> = None;
        for data in images(sample) {
            let Some(image) = &first else {
                first = self.image(data, &mut Exact)?;
                continue;
            };
            if !image.shape.is_field(container, true) {
                break;
            }
            let second = self.image(data, &mut Exact);
            return match second {
                Ok(Some(second)) if image.shape.fits(&second.shape, container) => {
                    weave(image, &second, container).map(Some)
                }
                // No field of this frame.
                _ if !image.shape.is_field(container, false) => Ok(first.map(|image| image.picture)),
                Ok(_) => alone(image, Error::Malformed("fields of different sizes"), self.tolerant),
                Err(error) => alone(image, error, self.tolerant),
            };
        }
        match first {
            Some(image) if image.shape.is_field(container, false) => weave(&image, &image, container).map(Some),
            first => Ok(first.map(|image| image.picture)),
        }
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
/// [`Decoder::decode_sample`] finds in the sample, as far as the headers tell:
/// none if the image is whole.
pub fn probe_sample(sample: &[u8], container: &Container) -> Result<(Info, usize)> {
    // Tables can come first.
    let no_frame = Error::Malformed("data ends before a frame header");
    let mut infos = images(sample).into_iter().map(probe).skip_while(|info| *info == Err(no_frame.clone()));
    let first = infos.next().unwrap_or(Err(no_frame.clone()))?;
    let shape = Shape::of(&first);
    let fields = match infos.next() {
        Some(Ok(second))
            if shape.is_field(container, true) && shape.fits(&Shape::of(&second), container) =>
        {
            2
        }
        _ => usize::from(shape.is_field(container, false)),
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

/// A decoded image and its [`Shape`].
pub(crate) struct Image {
    pub picture: Picture,
    pub shape: Shape,
}

/// What tells whether an image is a field, and of what.
pub(crate) struct Shape {
    /// `X` and `Y` of the frame header. All components follow from these and
    /// the sampling factors, and not from the size of the first one, which
    /// can have fewer samples than others.
    size: (u32, u32),
    sampling: Vec<(u8, u8)>,
    precision: u8,
    field: Field,
    /// A still: the images after it are no part of it in any way.
    still: bool,
}

impl Shape {
    pub fn of(info: &Info) -> Shape {
        Shape {
            size: (info.width, info.height),
            sampling: info.sampling.clone(),
            precision: info.precision,
            field: info.avi1.map_or(Field::Frame, |avi1| avi1.field),
            still: info.multi_picture,
        }
    }

    /// Whether this is a field of a picture, as far as it is known, and with or
    /// without an image after it.
    fn is_field(&self, container: &Container, another: bool) -> bool {
        let marked = self.field != Field::Frame;
        let is_field = match container.height {
            Some(whole) => 2 * whole > 3 * self.size.1 as usize || (marked && another),
            None => marked || another,
        };
        is_field && !self.still
    }

    /// Whether this field has the first line, and not the second one.
    fn is_on_top(&self, second: &Shape, container: &Container) -> bool {
        let first_on_top = (self.field, second.field) != (Field::Even, Field::Odd);
        first_on_top != container.second_field_on_top
    }

    /// Whether both are fields of one picture, each component of the one as
    /// wide and as deep as that of the other. The field with the first line has
    /// one line more if the picture has an odd number of them.
    fn fits(&self, second: &Shape, container: &Container) -> bool {
        let (top, bottom) = match self.is_on_top(second, container) {
            true => (self.size.1, second.size.1),
            false => (second.size.1, self.size.1),
        };
        self.size.0 == second.size.0
            && (top == bottom || top == bottom + 1)
            && self.sampling == second.sampling
            && self.precision == second.precision
    }
}

/// The first field, for both, if that is good enough.
fn alone(first: &Image, error: Error, tolerant: bool) -> Result<Option<Picture>> {
    if !tolerant {
        return Err(error);
    }
    let mut picture = weave(first, first, &Container::default())?;
    picture.damage.get_or_insert(error);
    Ok(Some(picture))
}

/// Two fields as one picture, or one twice.
fn weave(first: &Image, second: &Image, container: &Container) -> Result<Picture> {
    let height = first.shape.size.1 + second.shape.size.1;
    if u64::from(first.shape.size.0) * u64::from(height) > crate::MAX_SAMPLES {
        return Err(Error::Unsupported("frames over 2^26 samples"));
    }
    let (top, bottom) = match first.shape.is_on_top(&second.shape, container) {
        true => (&first.picture, &second.picture),
        false => (&second.picture, &first.picture),
    };
    let most = first.shape.sampling.iter().map(|&(_, vertical)| vertical).max().unwrap_or(1);
    let fields = top.planes.iter().zip(&bottom.planes);
    let planes: Vec<Plane> = fields
        .zip(&first.shape.sampling)
        .map(|((top, bottom), &(_, vertical))| {
            // A.1.1, as for an image of this height.
            let lines = (height * u32::from(vertical)).div_ceil(most.into());
            Plane::weave(top, bottom, lines as usize)
        })
        .collect::<Result<_>>()?;
    let picture = &first.picture;
    Ok(Picture {
        width: planes[0].width(),
        height: planes[0].height(),
        process: picture.process,
        arithmetic: picture.arithmetic,
        colour: picture.colour,
        precision: picture.precision,
        sampling: picture.sampling.clone(),
        planes,
        jfif: picture.jfif,
        avi1: picture.avi1.map(|avi1| Avi1 { field: Field::Frame, ..avi1 }),
        adobe_transform: picture.adobe_transform,
        hierarchical: picture.hierarchical,
        interlaced: true,
        damage: picture.damage.clone().or_else(|| second.picture.damage.clone()),
    })
}
