//! What `ocprobe` says about the Opus and FLAC streams of an Ogg file.

use std::io::{self, Read};

use oc_opus::Head;

use crate::sound::flac;
use crate::{flac_fields, opus_fields, Fields};

pub struct Stream {
    pub codec: &'static str,
    pub serial: u32,
    pub fields: Fields,
}

struct Open {
    serial: u32,
    open: bool,
    packets: u64,
    kind: Kind,
}

enum Kind {
    Opus {
        fields: Fields,
        pre_skip: i64,
        /// The position of the first sample, once it is known, and the last one.
        start: Option<i64>,
        page: i64,
        end: i64,
    },
    /// The packets before the first frame.
    Flac { headers: Vec<Vec<u8>>, whole: bool },
}

pub fn streams(file: impl Read) -> io::Result<Vec<Stream>> {
    let mut streams: Vec<Open> = Vec::new();
    let mut reader = oc_ogg::Reader::new(file);
    let mut packet = Vec::new();
    while let Some(found) = reader.next_packet(&mut packet)? {
        let of_this = |stream: &&mut Open| stream.open && stream.serial == found.serial;
        if found.first {
            if let Some(stream) = streams.iter_mut().find(of_this) {
                stream.open = false;
            }
            if let Some(kind) = Kind::of(&packet) {
                streams.push(Open {
                    serial: found.serial,
                    open: !found.last,
                    packets: 1,
                    kind,
                });
            }
            continue;
        }
        let Some(stream) = streams.iter_mut().find(of_this) else {
            continue;
        };
        stream.packets += 1;
        stream.open = !found.last;
        let position = found.granule.map(|end| (end, found.last));
        stream.kind.add(&packet, stream.packets, position);
    }
    Ok(streams.into_iter().map(Open::describe).collect())
}

impl Kind {
    fn of(first: &[u8]) -> Option<Kind> {
        if oc_opus::is_head(first) {
            let head = Head::parse(first);
            return Some(Kind::Opus {
                pre_skip: head.as_ref().map_or(0, |head| head.pre_skip.into()),
                fields: opus_fields::of_head(head),
                start: None,
                page: 0,
                end: 0,
            });
        }
        flac::starts_stream(first).then(|| Kind::Flac {
            headers: vec![first.to_vec()],
            whole: false,
        })
    }

    /// Takes the next packet, and the position after it if that is known, with whether
    /// the stream ends there.
    fn add(&mut self, packet: &[u8], number: u64, position: Option<(i64, bool)>) {
        match self {
            // The second one has the comments.
            Kind::Opus { .. } if number == 2 => {}
            Kind::Opus {
                fields,
                start,
                page,
                end,
                ..
            } => {
                if number == 3 {
                    fields.extend(opus_fields::of_packet(packet));
                }
                *page += oc_opus::samples(packet).unwrap_or(0) as i64;
                if let Some((position, last)) = position {
                    *end = position;
                    // The last page can end before all of its sound.
                    start.get_or_insert(if last { 0 } else { position - *page });
                    *page = 0;
                }
            }
            Kind::Flac { headers, whole } => {
                *whole |= flac::is_frame(packet);
                if !*whole {
                    headers.push(packet.to_vec());
                }
            }
        }
    }
}

impl Open {
    fn describe(self) -> Stream {
        let (codec, fields) = match self.kind {
            Kind::Opus {
                mut fields,
                pre_skip,
                start,
                end,
                ..
            } => {
                let sound = self.packets.saturating_sub(2);
                fields.push(("packets", sound.to_string()));
                let length = (end - start.unwrap_or(0) - pre_skip).max(0);
                let seconds = length as f64 / 48_000.0;
                fields.push(("duration", format!("{length} samples ({seconds:.3} s)")));
                ("OPUS", fields)
            }
            Kind::Flac { headers, .. } => {
                let blocks = flac::ogg_blocks(&headers);
                let mut fields = flac_fields::of_container(&blocks.unwrap_or_default());
                fields.push(("packets", self.packets.to_string()));
                ("FLAC", fields)
            }
        };
        Stream {
            codec,
            serial: self.serial,
            fields,
        }
    }
}
