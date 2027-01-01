//! The peak bit rate smoothing buffer of lossless data (clause 7.5.3.4).
//!
//! Lossless frames vary in size and are sent at a smoothed rate, so a frame
//! may arrive in pieces, several access units before it is due.

use crate::substream::XllData;
use crate::{xll, Error};

/// Lossless data waiting for its turn.
///
/// Holds at most what the stream declares, 240 kB by the format, plus the data
/// of one access unit.
#[derive(Default)]
pub struct Smoothing {
    data: Vec<u8>,
    /// Bytes that may wait from one access unit to the next.
    capacity: usize,
    delay: usize,
    synchronised: bool,
    stream_id: u32,
}

impl Smoothing {
    pub fn reset(&mut self) {
        self.data.clear();
        self.synchronised = false;
    }

    /// Adds the lossless data of one access unit and returns the frame that is
    /// due in it, if any.
    pub fn push(
        &mut self,
        xll: &XllData,
        stream_id: u32,
        data: &[u8],
    ) -> Result<Option<Vec<u8>>, Error> {
        if stream_id != self.stream_id {
            self.reset();
            self.stream_id = stream_id;
        }
        let result = self.add(xll, data);
        if result.is_err() {
            self.reset();
        }
        result
    }

    fn add(&mut self, xll: &XllData, data: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        if let Some(start) = xll.start {
            self.capacity = (start.buffer_kb as usize) << 10;
        }
        if self.synchronised {
            if self.data.len() > self.capacity {
                return Err(Error::Malformed("XLL smoothing buffer overflow"));
            }
            self.data.extend_from_slice(data);
        } else {
            let Some(start) = xll.start else {
                return Ok(None);
            };
            // Every access unit until the first frame is due adds at least
            // one byte, and all of them have to fit into the buffer.
            if start.delay > self.capacity {
                return Err(Error::Malformed("XLL decoding delay exceeds its buffer"));
            }
            let data = data
                .get(start.offset..)
                .ok_or(Error::Malformed("XLL sync offset"))?;
            self.data.clear();
            self.data.extend_from_slice(data);
            self.delay = start.delay;
            self.synchronised = true;
        }
        if self.delay > 0 {
            self.delay -= 1;
            return Ok(None);
        }
        let size = xll::frame_size(&self.data)?.unwrap_or(usize::MAX);
        let Some(frame) = self.data.get(..size) else {
            return Err(Error::Malformed("XLL frame ends early"));
        };
        let frame = frame.to_vec();
        // Frames start on 32-bit boundaries.
        let next = ((size + 3) & !3).min(self.data.len());
        self.data.drain(..next);
        Ok(Some(frame))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::substream::XllStart;
    use oc_bitstream::BitWriter;

    fn start(buffer_kb: u32, delay: usize) -> XllData {
        XllData {
            size: 0,
            start: Some(XllStart {
                buffer_kb,
                delay,
                offset: 0,
            }),
        }
    }

    const MORE: XllData = XllData {
        size: 0,
        start: None,
    };

    /// A frame of `size` bytes, of which only the size is real.
    fn frame(size: usize) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.u(0x41a2_9547, 32);
        w.u(0, 12);
        w.u(23, 5);
        w.u(size as u32 - 1, 24);
        let mut data = w.into_bytes();
        data.resize(size, 7);
        data
    }

    #[test]
    fn a_frame_sent_early_comes_out_when_it_is_due() {
        let mut buffer = Smoothing::default();
        let data = [frame(1000), frame(500)].concat();
        assert_eq!(buffer.push(&start(16, 2), 0, &data[..600]), Ok(None));
        assert_eq!(buffer.push(&MORE, 0, &data[600..900]), Ok(None));
        let due = buffer.push(&MORE, 0, &data[900..1300]).unwrap();
        assert_eq!(due.as_deref(), Some(&data[..1000]));
        let due = buffer.push(&MORE, 0, &data[1300..]).unwrap();
        assert_eq!(due.as_deref(), Some(&data[1000..]));
    }

    #[test]
    fn a_delay_longer_than_the_buffer_is_refused() {
        let mut buffer = Smoothing::default();
        for (kb, delay) in [(0, 1), (16, 16385), (240, usize::MAX)] {
            assert_eq!(
                buffer.push(&start(kb, delay), 0, &[1; 100]),
                Err(Error::Malformed("XLL decoding delay exceeds its buffer"))
            );
            assert!(buffer.data.is_empty());
        }
    }

    #[test]
    fn a_frame_that_never_comes_does_not_fill_memory() {
        let mut buffer = Smoothing::default();
        let mut most = 0;
        let mut errors = 0;
        for unit in 0..100_000 {
            let xll = if unit % 5000 == 0 {
                start(240, 100_000)
            } else {
                MORE
            };
            errors += buffer.push(&xll, 0, &[1; 1000]).is_err() as usize;
            most = most.max(buffer.data.len());
        }
        assert_eq!(errors, 20);
        assert!(most <= (240 << 10) + 1000, "{most}");
        assert!(buffer.data.capacity() <= 2 * ((240 << 10) + 1000));
    }

    #[test]
    fn a_frame_larger_than_its_data_is_an_error() {
        let mut buffer = Smoothing::default();
        let data = frame(5000);
        assert!(buffer.push(&start(16, 0), 0, &data[..4000]).is_err());
        assert!(buffer.push(&MORE, 0, &data[4000..]).unwrap().is_none());
        // Too short to say its size.
        assert!(buffer.push(&start(16, 0), 0, &data[..4]).is_err());
    }

    #[test]
    fn a_new_stream_starts_over() {
        let mut buffer = Smoothing::default();
        assert_eq!(buffer.push(&start(16, 1), 0, &frame(800)[..400]), Ok(None));
        let data = frame(300);
        let due = buffer.push(&start(16, 0), 1, &data).unwrap();
        assert_eq!(due, Some(data));
    }
}
