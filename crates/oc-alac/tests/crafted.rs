//! Streams no encoder writes, made to find out what the descriptions of the
//! format leave open: every header field at its limits, odd element types,
//! packets of a few samples, sums that overflow.
//!
//! The hashes are of what CoreAudio makes of the same streams, as the decoder
//! of those who own the format. To check them again on a Mac, let
//! `OC_ALAC_CRAFTED=<directory> cargo test -p oc-alac --test crafted` write
//! the streams there as CAF files.

mod support;

use oc_bitstream::BitWriter;
use support::{caf, finish, write_verbatim, Channel, Cookie, Element, Rng};

struct Stream {
    name: String,
    cookie: Cookie,
    packets: Vec<Vec<u8>>,
    frames: u64,
}

/// Six packets of 512 samples, which `tweak` changes before they are written.
fn stream(
    name: String,
    (depth, channels): (u8, u8),
    residual_bits: u32,
    tweak: &dyn Fn(&mut Rng, &mut Element, &mut Cookie),
) -> Stream {
    let mut rng = Rng(name.bytes().fold(77, |h, b| h * 31 % 1_000_003 + b as u64));
    let mut cookie = Cookie::new(depth, channels);
    cookie.frame_length = 512;
    let mut packets = Vec::new();
    let mut frames = 0;
    for number in 0..6 {
        let order = [4, 8, 6][number % 3];
        let mut element = Element {
            tag: (channels == 2) as u32,
            low_bytes: if depth > 20 {
                (depth as u32 - 16) / 8
            } else {
                0
            },
            ..Default::default()
        };
        for _ in 0..channels {
            element.channels.push(Channel {
                shift: 9,
                rice_modifier: 4,
                coefs: (0..order)
                    .map(|j| if j == 0 { 700 } else { rng.residual(8) as i16 })
                    .collect(),
                residuals: (0..512)
                    .map(|_| rng.residual(residual_bits).into())
                    .collect(),
                ..Default::default()
            });
        }
        tweak(&mut rng, &mut element, &mut cookie);
        let count = element.channels[0].residuals.len();
        frames += count as u64;
        if element.low_bytes > 0 {
            let mask = (1u32 << (8 * element.low_bytes)) - 1;
            let low = || rng.next() as u32 & mask;
            element.low = std::iter::repeat_with(low)
                .take(count * channels as usize)
                .collect();
        }
        let mut w = BitWriter::new();
        element.write(&mut w, &cookie);
        packets.push(finish(w));
    }
    Stream {
        name,
        cookie,
        packets,
        frames,
    }
}

fn streams() -> Vec<Stream> {
    const MONO16: (u8, u8) = (16, 1);
    let mut all = Vec::new();
    for value in 0..8 {
        all.push(stream(
            format!("rice modifier {value}"),
            MONO16,
            9,
            &|_, e, _| {
                e.channels[0].rice_modifier = value;
            },
        ));
    }
    for mode in [1, 7, 14, 15] {
        for order in [0, 1, 4, 8, 30, 31] {
            let name = format!("prediction type {mode} order {order}");
            all.push(stream(name, MONO16, 5, &|r, e, _| {
                e.channels[0].mode = mode;
                e.channels[0].coefs = (0..order).map(|_| r.residual(8) as i16).collect();
            }));
        }
    }
    for order in 0..32 {
        all.push(stream(format!("order {order}"), MONO16, 9, &|r, e, _| {
            e.channels[0].coefs = (0..order).map(|_| r.residual(9) as i16).collect();
        }));
        all.push(stream(
            format!("order {order} of 5 samples"),
            MONO16,
            6,
            &|r, e, _| {
                e.channels[0].coefs = (0..order).map(|_| r.residual(9) as i16).collect();
                e.channels[0].residuals.truncate(5);
            },
        ));
    }
    for shift in 0..16 {
        all.push(stream(format!("shift {shift}"), MONO16, 9, &|r, e, _| {
            e.channels[0].shift = shift;
            for c in &mut e.channels[0].coefs {
                *c = r.residual(shift + 1) as i16;
            }
        }));
    }
    // Residuals and coefficients of any size, so that everything overflows.
    for depth in [16, 20, 24, 32] {
        for channels in [1, 2] {
            for low_bytes in 0..3 {
                let bits = depth as u32 + channels as u32 - 1 - 8 * low_bytes;
                // CoreAudio clips 16-bit pairs, but only when there is something
                // to clip, which takes residuals that no samples have.
                if !(1..=32).contains(&bits) || (depth, channels, low_bytes) == (16, 2, 0) {
                    continue;
                }
                let name = format!("{depth} bits {channels} channels {low_bytes} low bytes");
                all.push(stream(name, (depth, channels), bits, &|r, e, _| {
                    e.low_bytes = low_bytes;
                    (e.mix_shift, e.mix_weight) = (2, 1);
                    for c in &mut e.channels {
                        if bits == 32 && c.coefs.len() == 6 {
                            // Differences of 32-bit samples can take 33 bits.
                            // That wraps, but not in the same way for the
                            // orders that no encoder writes.
                            c.coefs.truncate(4);
                        }
                        for c in &mut c.coefs {
                            *c = r.residual(16) as i16;
                        }
                    }
                }));
            }
        }
    }
    all.push(stream(
        "coefficients at their limits".into(),
        (24, 1),
        8,
        &|r, e, _| {
            for c in &mut e.channels[0].coefs {
                let room = r.below(40) as i16;
                *c = if r.below(2) == 0 {
                    i16::MAX - room
                } else {
                    i16::MIN + room
                };
            }
        },
    ));
    for (shift, weight) in [
        (0, 0),
        (0, 1),
        (1, 1),
        (2, 3),
        (7, 100),
        (31, 5),
        (0, 255),
        (2, 200),
        (32, 1),
        (35, 3),
        (255, 200),
    ] {
        for depth in [24, 32] {
            let name = format!("mix {weight} >> {shift} at {depth} bits");
            all.push(stream(name, (depth, 2), 16, &|_, e, _| {
                (e.mix_shift, e.mix_weight) = (shift, weight);
            }));
        }
    }
    for (pb, mb, kb) in [
        (0, 10, 14),
        (1, 0, 14),
        (3, 3, 14),
        (40, 0, 14),
        (40, 255, 14),
        (255, 10, 14),
        (255, 255, 16),
        (40, 10, 1),
        (40, 10, 2),
        (10, 200, 2),
        (4, 0, 3),
        (1, 40, 4),
        (40, 10, 4),
        (40, 10, 5),
        (40, 10, 16),
        (40, 10, 255),
    ] {
        for bits in [3, 16] {
            let name = format!("cookie {pb} {mb} {kb} with residuals of {bits} bits");
            all.push(stream(name, (24, 1), bits, &|r, e, c| {
                (c.pb, c.mb, c.kb) = (pb, mb, kb);
                e.channels[0].rice_modifier = 4 + r.below(4);
                // Runs of zeros, up to the end of some packets.
                let mut rest = &mut e.channels[0].residuals[..];
                while !rest.is_empty() {
                    let run = (r.below(90) as usize).min(rest.len());
                    rest[..run].fill(0);
                    let after = (run + 1 + r.below(9) as usize).min(rest.len());
                    rest = &mut rest[after..];
                }
            }));
        }
    }
    for count in [1, 2, 4, 5, 6, 9, 300] {
        all.push(stream(format!("{count} samples"), MONO16, 8, &|_, e, _| {
            e.channels[0].residuals.truncate(count);
        }));
    }
    all.push(stream("the LFE element".into(), MONO16, 8, &|_, e, _| {
        e.tag = 3
    }));

    // Elements to skip, before and after the audio.
    type Extra<'a> = &'a dyn Fn(&mut BitWriter);
    let bytes = |w: &mut BitWriter, n: u32| (0..n).for_each(|i| w.u((i * 7) & 255, 8));
    let fill: Extra = &|w| {
        w.u(6 << 4 | 5, 7);
        bytes(w, 5);
    };
    let long_fill: Extra = &|w| {
        w.u(6 << 4 | 15, 7);
        w.u(3, 8);
        bytes(w, 17);
    };
    let data: Extra = &|w| {
        w.u(4 << 5, 8);
        w.u(7, 8);
        bytes(w, 7);
    };
    let long_aligned_data: Extra = &|w| {
        w.u(4 << 5 | 3 << 1 | 1, 8);
        w.u(255, 8);
        w.u(2, 8);
        while !w.is_byte_aligned() {
            w.u(1, 1);
        }
        bytes(w, 257);
    };
    let nothing: Extra = &|_| {};
    for (name, before, after) in [
        ("fill before", fill, nothing),
        ("fill after", nothing, fill),
        ("long fill before", long_fill, nothing),
        ("data before", data, nothing),
        ("data after", nothing, data),
        ("long aligned data before", long_aligned_data, nothing),
    ] {
        let mut s = stream(name.into(), MONO16, 8, &|_, _, _| {});
        let mut rng = Rng(99);
        for packet in &mut s.packets {
            let mut w = BitWriter::new();
            before(&mut w);
            let element = Element {
                channels: vec![Channel {
                    shift: 9,
                    rice_modifier: 4,
                    coefs: vec![400, 30, -20, 5],
                    residuals: (0..512).map(|_| rng.residual(8).into()).collect(),
                    ..Default::default()
                }],
                ..Default::default()
            };
            element.write(&mut w, &s.cookie);
            after(&mut w);
            *packet = finish(w);
        }
        all.push(s);
    }
    // Anything after the last channel.
    for (name, tail) in [
        ("no end", None),
        ("a program config after", Some(5)),
        ("a coupling channel after", Some(2)),
    ] {
        let mut s = stream(name.into(), MONO16, 8, &|_, _, _| {});
        let mut rng = Rng(98);
        for packet in &mut s.packets {
            let mut w = BitWriter::new();
            let residuals = (0..512).map(|_| rng.residual(8).into()).collect();
            let channel = Channel {
                shift: 9,
                rice_modifier: 4,
                coefs: vec![300, 30, -20, 5],
                residuals,
                ..Default::default()
            };
            let element = Element {
                channels: vec![channel],
                ..Default::default()
            };
            element.write(&mut w, &s.cookie);
            if let Some(tag) = tail {
                w.u(tag, 3);
                w.u(0x5a5a, 16);
            }
            *packet = w.into_bytes();
        }
        all.push(s);
    }
    // The number of the element and the twelve bits after it.
    let mut s = stream("reserved bits".into(), MONO16, 8, &|_, _, _| {});
    for packet in &mut s.packets {
        packet[0] |= 0x1f;
        packet[1] = 0xff;
        packet[2] |= 0xe0;
    }
    all.push(s);
    for (depth, channels) in [(16, 1), (16, 2), (20, 2), (24, 1), (32, 2)] {
        let mut s = stream(
            format!("verbatim {depth} bits {channels}"),
            (depth, channels),
            8,
            &|_, _, _| {},
        );
        let mut rng = Rng(depth as u64);
        for packet in &mut s.packets {
            let count = 512 * channels as usize;
            let samples: Vec<i32> = (0..count).map(|_| rng.residual(depth as u32)).collect();
            let mut w = BitWriter::new();
            write_verbatim(
                &mut w,
                channels as u32 - 1,
                depth as u32,
                channels as usize,
                &samples,
            );
            *packet = finish(w);
        }
        all.push(s);
    }
    for depth in [16, 20, 24, 32] {
        for (channels, low_bytes) in [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)] {
            // Mono samples are narrower then, those of pairs are not.
            let less = if channels == 1 { 8 * low_bytes } else { 0 };
            let bits = (depth as u32).saturating_sub(less);
            if depth < 8 * low_bytes as u8 || bits == 0 {
                continue;
            }
            let name = format!("verbatim {depth} bits {channels} with {low_bytes} low bytes");
            let mut s = stream(name, (depth, channels), 8, &|_, _, _| {});
            let mut rng = Rng(depth as u64 + low_bytes as u64);
            for packet in &mut s.packets {
                let width = channels as usize;
                let samples = (0..512 * width).map(|_| rng.residual(bits));
                let samples: Vec<i32> = samples.collect();
                let mut w = BitWriter::new();
                let tag = channels as u32 - 1;
                support::write_narrow(&mut w, tag, bits, low_bytes, width, &samples);
                *packet = finish(w);
            }
            all.push(s);
        }
    }
    all
}

/// FNV-1a over the samples as left-justified little endian 32-bit integers.
fn hash(samples: &[i32], depth: u8) -> u64 {
    let bytes = samples
        .iter()
        .flat_map(|s| (s << (32 - depth)).to_le_bytes());
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn decodes_crafted_streams_as_coreaudio_does() {
    let expected = include_str!("crafted.hashes");
    let mut expected = expected.lines().map(|line| line.split_once(' ').unwrap());
    let directory = std::env::var_os("OC_ALAC_CRAFTED").map(std::path::PathBuf::from);
    let mut wrong = Vec::new();
    for s in streams() {
        if let Some(directory) = &directory {
            let name = s.name.replace(' ', "_") + ".caf";
            std::fs::write(directory.join(name), caf(&s.cookie, &s.packets, s.frames)).unwrap();
        }
        let config = oc_alac::Config::parse(&s.cookie.bytes()).unwrap();
        let mut decoder = oc_alac::Decoder::new(config);
        let mut samples = Vec::new();
        for packet in &s.packets {
            decoder.decode_packet(packet, &mut samples).expect(&s.name);
        }
        assert_eq!(samples.len() as u64, s.frames * s.cookie.channels as u64);
        let got = format!("{:016x}", hash(&samples, s.cookie.bit_depth));
        if expected.next() != Some((&got, &s.name)) {
            wrong.push(format!("{got} {}", s.name));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    assert_eq!(expected.next(), None);
}
