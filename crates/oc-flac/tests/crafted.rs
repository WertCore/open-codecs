//! Frames with every syntax of RFC 9639 there is, and with what it forbids.

mod support;

use oc_flac::{Config, Decoder, Error, StreamInfo};
use support::{stream_info, Coding, Frame, Rice, Rng};

fn info(bits: u32, channels: usize, rate: u32) -> StreamInfo {
    StreamInfo::parse(&stream_info((4096, 4096), rate, channels, bits, 0, [0; 16])).unwrap()
}

/// Decodes with and without vector code.
fn decode(info: Option<StreamInfo>, frame: &[u8]) -> Result<(Vec<i32>, usize), Error> {
    let [fast, slow] = [Decoder::new(info), Decoder::scalar(info)].map(|mut decoder| {
        let mut out = vec![7];
        let result = decoder.decode(frame, &mut out);
        assert_eq!(out[0], 7);
        out.remove(0);
        assert!(result.is_ok() || out.is_empty());
        result.map(|(header, length)| {
            assert_eq!(out.len(), header.block_size as usize * header.channels);
            (out, length)
        })
    });
    assert_eq!(fast, slow);
    fast
}

/// Samples like sound, or like noise, or constant, up to the ends of the range.
fn samples(rng: &mut Rng, kind: u32, bits: u32, count: usize) -> Vec<i32> {
    let most = (1i64 << (bits - 1)) - 1;
    let (mut level, mut slope) = (rng.signed(bits), 0);
    let wasted = if rng.below(3) == 0 {
        rng.below(bits)
    } else {
        0
    };
    let small = 1 + rng.below(bits);
    let sample = |_| {
        let x = match kind {
            0 => level,
            1 => rng.signed(bits),
            2 => rng.signed(small),
            3 => [-most - 1, most][rng.below(2) as usize],
            _ => {
                slope = (slope + rng.signed(small)).clamp(-most / 8 - 1, most / 8 + 1);
                level = (level + slope).clamp(-most - 1, most);
                if level.abs() > most / 2 {
                    slope = -level.signum() * (slope.abs() / 2);
                }
                level
            }
        };
        (x >> wasted << wasted) as i32
    };
    (0..count).map(sample).collect()
}

fn coding(rng: &mut Rng) -> Coding {
    match rng.below(8) {
        0 => Coding::Constant,
        1 => Coding::Verbatim,
        2 | 3 => Coding::Fixed(rng.below(5) as usize),
        _ => {
            let order = 1 + rng.below(32) as usize;
            let precision = 1 + rng.below(15);
            Coding::Linear {
                coefs: (0..order).map(|_| rng.signed(precision)).collect(),
                precision,
                // Before 2007 there were negative ones.
                shift: match rng.below(4) {
                    0 => -1 - rng.below(3 + 29 * (precision < 3) as u32).min(15) as i32,
                    _ => rng.below(16) as i32,
                },
            }
        }
    }
}

#[test]
fn samples_come_back() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let runs = if cfg!(debug_assertions) { 1000 } else { 20000 };
    let mut wide = 0;
    for run in 0..runs {
        let bits = 4 + run % 29;
        let channels = if run % 2 == 0 {
            2
        } else {
            1 + rng.below(8) as usize
        };
        let block = match rng.below(8) {
            0 => 1 + rng.below(16),
            1 => [192, 576, 1152, 256, 512, 4096][rng.below(6) as usize],
            _ => 16 * (1 + rng.below(40)),
        };
        let kind = rng.below(6);
        let mut input = samples(&mut rng, kind, bits, block as usize * channels);
        if channels == 2 && rng.below(3) == 0 {
            // Left and right as far apart as they can be.
            let most = (1i64 << (bits - 1)) - 1;
            input.chunks_exact_mut(2).for_each(|pair| {
                pair[1] = (-1 - i64::from(pair[0])).clamp(-most - 1, most) as i32;
            });
        }
        let rates = [
            8000, 11025, 44100, 48000, 250_000, 352_800, 384_000, 655_351, 1,
        ];
        let frame = Frame {
            variable: rng.below(2) == 0,
            number: rng.next() >> (33 + rng.below(31)),
            sample_rate: rates[rng.below(9) as usize],
            stereo: (channels == 2)
                .then(|| 8 + rng.below(3))
                .filter(|_| run % 8 != 0),
            explicit: rng.below(4) == 0,
            codings: (0..channels).map(|_| coding(&mut rng)).collect(),
            rice: Rice {
                wide: rng.below(2) == 0,
                partitions: rng.below(16),
                offset: rng.below(5) as i32 - 2,
                escape: rng.below(4),
            },
            ..Frame::new(bits, channels)
        };
        wide += (frame.stereo.is_some() && bits == 32) as u32;
        let mut bytes = frame.write(&input);
        let length = bytes.len();
        let info = Some(info(bits, channels, frame.sample_rate));
        bytes.extend([0xff; 9]);
        let (got, used) = decode(info, &bytes).unwrap_or_else(|e| panic!("{e}: {frame:?}"));
        assert_eq!(used, length);
        assert!(got == input, "{frame:?}");
        // Every start of a frame asks for more.
        let cut = rng.below(length as u32) as usize;
        assert_eq!(
            decode(info, &bytes[..cut]),
            Err(Error::EndsEarly),
            "{cut} {frame:?}"
        );
        // No single bit can change unseen.
        let bit = rng.below(8 * length as u32) as usize;
        bytes[bit / 8] ^= 0x80 >> (bit % 8);
        assert!(decode(info, &bytes).is_err(), "bit {bit}: {frame:?}");
    }
    assert!(wide > 0);
}

#[test]
fn headers_say_what_they_should() {
    let frame = Frame {
        variable: true,
        number: 51_000_000_000,
        sample_rate: 255_000,
        codings: vec![Coding::Constant; 3],
        ..Frame::new(20, 3)
    };
    let mut out = Vec::new();
    let bytes = frame.write(&[5; 3 * 65535]);
    let (header, _) = Decoder::new(None).decode(&bytes, &mut out).unwrap();
    assert_eq!((header.block_size, header.sample_rate), (65535, 255_000));
    assert_eq!((header.channels, header.bit_depth), (3, 20));
    assert!(header.variable && header.number == 51_000_000_000);
    assert!(out.len() == 3 * 65535 && out.iter().all(|&s| s == 5));
}

/// A block size that STREAMINFO cannot have.
#[test]
fn a_block_of_65536_samples() {
    let mut rng = Rng(3);
    let input: Vec<i32> = (0..65536).map(|_| rng.signed(5) as i32).collect();
    let frame = Frame::new(16, 1).write(&input);
    assert!(decode(None, &frame).unwrap().0 == input);
}

/// The name of the error that a frame gives.
fn error(info: Option<StreamInfo>, frame: &[u8]) -> String {
    decode(info, frame).unwrap_err().to_string()
}

/// A frame of one channel with 16 samples of 16 bits, and these bytes in it.
fn subframe(bytes: &[u8]) -> Vec<u8> {
    support::finish([&Frame::new(16, 1).header(16), bytes].concat())
}

#[test]
fn what_is_forbidden_has_a_name() {
    let header = |change: fn(&mut Vec<u8>)| {
        let mut header = Frame::new(16, 1).header(16);
        header.pop();
        change(&mut header);
        let sum = (0..header.len()).fold(0u8, |crc, i| {
            (0..8).fold(crc ^ header[i], |c, _| {
                c << 1 ^ if c & 0x80 != 0 { 7 } else { 0 }
            })
        });
        header.push(sum);
        header
    };
    for (bytes, name) in [
        (header(|h| h[0] = 0xfe), "no frame sync code"),
        (header(|h| h[1] |= 2), "no frame sync code"),
        (header(|h| h[3] |= 1), "reserved bit of a frame header"),
        (header(|h| h[2] &= 0x0f), "reserved block size"),
        (header(|h| h[2] |= 0x0f), "forbidden sample rate"),
        (header(|h| h[3] |= 0xb0), "reserved channels"),
        (header(|h| h[3] = 0x06), "reserved bit depth"),
        (header(|h| h[3] = 0x00), "needs a STREAMINFO"),
        (header(|h| h[2] &= 0xf0), "needs a STREAMINFO"),
        (header(|h| h[4] = 0xff), "no coded number"),
        (header(|h| h[4] = 0x80), "no coded number"),
        (subframe(&[0x80]), "does not start with a zero"),
        (subframe(&[0x04, 0, 0]), "reserved subframe type"),
        (subframe(&[0x1a, 0, 0]), "reserved subframe type"),
        (subframe(&[0x3e, 0, 0]), "reserved subframe type"),
        (subframe(&[0x01, 0, 1, 0]), "wastes all bits"),
        (subframe(&[0x10, 0x80]), "reserved residual coding"),
        (subframe(&[0x10, 0x14, 0]), "cannot be split"),
        (
            subframe(&[0x40, 0, 0, 0xf0, 0]),
            "forbidden coefficient precision",
        ),
        // A prefix of 32 zeros with a parameter of 28.
        (
            subframe(&[0x10, 0x43, 0x80, 0, 0, 0, 0x10, 0, 0, 0, 0]),
            "more than 32 bits",
        ),
        // One more than 32767.
        (
            subframe(&[0x12, 0x7f, 0xff, 0x00, 0x0f, 0xff, 0xe0]),
            "more bits",
        ),
    ] {
        let got = error(None, &bytes);
        assert!(got.contains(name), "{got}, not {name}: {bytes:x?}");
    }
    let mut frame = Frame::new(16, 1).write(&[1; 16]);
    *frame.last_mut().unwrap() ^= 1;
    assert!(error(None, &frame).contains("the checksum of a frame is wrong"));
    frame[5] ^= 1;
    assert!(error(None, &frame).contains("the checksum of a frame header"));
}

/// Little data must not become much work.
#[test]
fn a_long_row_of_zeros_ends() {
    let mut frame = subframe(&[0x10, 0]);
    frame.truncate(frame.len() - 2);
    frame.resize(1 << 20, 0);
    assert_eq!(decode(None, &frame), Err(Error::EndsEarly));
}

#[test]
fn private_data_of_containers() {
    let info = stream_info((16, 16), 48000, 2, 24, 99, [1; 16]);
    let blocks = support::block(0, true, &info);
    let dfla = [&[0, 0, 0, 50][..], b"dfLa\0\0\0\0", &blocks].concat();
    let file = [b"fLaC", &blocks[..]].concat();
    for private in [&blocks[..], &dfla, &file] {
        let info = Config::parse(private).unwrap().info;
        assert_eq!(
            (info.sample_rate, info.channels, info.bit_depth),
            (48000, 2, 24)
        );
        assert_eq!((info.total, info.md5), (Some(99), Some([1; 16])));
    }
    for private in [&b""[..], b"fLaC", &file[..40], &dfla[..11]] {
        assert!(Config::parse(private).is_err());
    }
}
