//! Small files of the encoders of CoreAudio and FFmpeg. The hashes are of the
//! samples they were made from.

mod support;

use oc_alac::{Config, Decoder, Error};
use oc_bitstream::BitWriter;
use support::{finish, write_verbatim, Channel, Cookie, Element, Rng};

/// Name, bit depth, channels, sample rate, samples per channel, hash.
const FILES: [(&str, u32, usize, u32, u64, u64); 9] = [
    (
        "coreaudio_16_stereo.caf",
        16,
        2,
        44100,
        5000,
        0x528d_9019_806d_705c,
    ),
    (
        "coreaudio_24_stereo.caf",
        24,
        2,
        96000,
        4500,
        0x8817_3b1a_2047_926c,
    ),
    (
        "coreaudio_32_mono.caf",
        32,
        1,
        192000,
        2500,
        0xabf8_e2f6_ccde_47f4,
    ),
    (
        "coreaudio_20_mono.caf",
        20,
        1,
        48000,
        3000,
        0x912b_8620_1b91_d33e,
    ),
    (
        "coreaudio_16_5.1.caf",
        16,
        6,
        48000,
        1500,
        0xcecb_6750_e5ad_5313,
    ),
    (
        "coreaudio_24_7.1.caf",
        24,
        8,
        48000,
        700,
        0xe25e_cbf8_efb7_c1d2,
    ),
    (
        "coreaudio_16_noise.caf",
        16,
        2,
        8000,
        900,
        0x029f_fe99_006d_1e4e,
    ),
    (
        "ffmpeg_16_stereo.caf",
        16,
        2,
        22050,
        5000,
        0x528d_9019_806d_705c,
    ),
    (
        "ffmpeg_24_mono.caf",
        24,
        1,
        48000,
        4097,
        0x2039_0fe1_709f_a45d,
    ),
];

fn read(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(path).unwrap()
}

/// FNV-1a over the samples as left-justified little endian 32-bit integers.
fn hash(samples: &[i32], depth: u32) -> u64 {
    let bytes = samples
        .iter()
        .flat_map(|s| (s << (32 - depth)).to_le_bytes());
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
fn files_decode_to_the_samples_they_were_made_from() {
    for (name, depth, channels, rate, frames, want) in FILES {
        let data = read(name);
        let caf = oc_caf::File::parse(&data).unwrap();
        let config = Config::parse(&caf.cookie).unwrap();
        assert_eq!(
            (config.bit_depth, config.channels),
            (depth, channels),
            "{name}"
        );
        assert_eq!(config.sample_rate, rate, "{name}");
        assert_eq!(config.channel_mask().count_ones() as usize, channels);
        for mut decoder in [Decoder::new(config.clone()), Decoder::scalar(config)] {
            let mut samples = Vec::new();
            for packet in &caf.packets {
                decoder.decode_packet(packet.data, &mut samples).unwrap();
            }
            samples.truncate(frames as usize * channels);
            assert_eq!(hash(&samples, depth), want, "{name}");
        }
    }
}

#[test]
fn cookies_of_every_form() {
    let bare = Cookie::new(24, 2).bytes();
    let want = Config::parse(&bare).unwrap();
    assert_eq!(
        (want.frame_length, want.bit_depth, want.sample_rate),
        (4096, 24, 44100)
    );
    let atom = |name: &[u8; 4], body: &[u8]| {
        let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
        out.extend(name);
        out.extend(body);
        out
    };
    let full = atom(b"alac", &[&[0; 4], &bare[..]].concat());
    let end = atom(&[0; 4], &[]);
    let old = [atom(b"frma", b"alac"), full.clone(), end].concat();
    for cookie in [full, old.clone(), atom(b"wave", &old)] {
        assert_eq!(Config::parse(&cookie).as_ref(), Ok(&want));
        for cut in 0..cookie.len() {
            // The terminator may be missing.
            if let Ok(config) = Config::parse(&cookie[..cut]) {
                assert_eq!(config, want);
            }
        }
    }
    let layout = atom(
        b"chan",
        &[&[0; 4][..], &(101u32 << 16 | 2).to_be_bytes(), &[0; 8]].concat(),
    );
    let config = Config::parse(&[bare, layout].concat()).unwrap();
    assert_eq!(config.channel_layout_tag, Some(101 << 16 | 2));

    let other = atom(b"frma", b"mp4a");
    assert!(matches!(Config::parse(&other), Err(Error::Unsupported(_))));
    assert!(matches!(Config::parse(&[]), Err(Error::Malformed(_))));
    for change in [
        |c: &mut Cookie| c.version = 1,
        |c: &mut Cookie| c.bit_depth = 8,
        |c: &mut Cookie| c.channels = 0,
        |c: &mut Cookie| c.channels = 9,
        |c: &mut Cookie| c.frame_length = 0,
        |c: &mut Cookie| c.frame_length = u32::MAX,
    ] {
        let mut cookie = Cookie::new(16, 2);
        change(&mut cookie);
        let result = Config::parse(&cookie.bytes());
        assert!(matches!(result, Err(Error::Unsupported(_))), "{cookie:?}");
    }
}

fn decode(cookie: &Cookie, packet: &[u8]) -> Result<Vec<i32>, Error> {
    let mut decoder = Decoder::new(Config::parse(&cookie.bytes()).unwrap());
    let mut samples = vec![7];
    let result = decoder.decode_packet(packet, &mut samples);
    if result.is_err() {
        assert_eq!(samples, [7], "an error leaves the samples alone");
    }
    result.map(|_| samples.split_off(1))
}

#[test]
fn channels_come_out_in_the_order_of_wave_files() {
    for (elements, want) in [
        (&[1usize, 2][..], &[2, 3, 1][..]),
        (&[1, 2, 1], &[2, 3, 1, 4]),
        (&[1, 2, 2], &[2, 3, 1, 4, 5]),
        (&[1, 2, 2, 1], &[2, 3, 1, 6, 4, 5]),
        (&[1, 2, 2, 1, 1], &[2, 3, 1, 7, 6, 4, 5]),
        (&[1, 2, 2, 2, 1], &[4, 5, 1, 8, 2, 3, 6, 7]),
        // CoreAudio counts channels, whatever elements they come in.
        (&[2, 1], &[2, 3, 1]),
        (&[1, 1, 2], &[2, 3, 1, 4]),
        (&[2, 2, 2], &[2, 3, 1, 6, 4, 5]),
        (&[2, 2, 2, 2], &[4, 5, 1, 8, 2, 3, 6, 7]),
    ] {
        let mut w = BitWriter::new();
        let mut next = 1..;
        for &width in elements {
            let samples: Vec<i32> = next.by_ref().take(width).collect();
            write_verbatim(&mut w, width as u32 - 1, 16, width, &samples);
        }
        assert_eq!(
            decode(&Cookie::new(16, want.len() as u8), &finish(w)).unwrap(),
            want
        );
    }
}

#[test]
fn what_is_not_implemented_is_named() {
    let element = |change: &dyn Fn(&mut Element)| {
        let mut element = Element {
            channels: vec![Channel {
                residuals: vec![1; 20],
                ..Default::default()
            }],
            ..Default::default()
        };
        change(&mut element);
        element.low = vec![
            0;
            if element.low_bytes > 0 {
                20 * element.channels.len()
            } else {
                0
            }
        ];
        element
    };
    let written = |cookie: &Cookie, element: Element| {
        let mut w = BitWriter::new();
        element.write(&mut w, cookie);
        finish(w)
    };
    let unsupported = |cookie: &Cookie, packet: &[u8], what: &str| match decode(cookie, packet) {
        Err(Error::Unsupported(name)) => assert!(name.contains(what), "{name}"),
        other => panic!("{what}: {other:?}"),
    };
    let mono = Cookie::new(16, 1);
    assert!(decode(&mono, &written(&mono, element(&|_| {}))).is_ok());
    unsupported(&mono, &[2 << 5, 0], "coupling");
    unsupported(&mono, &[5 << 5, 0], "program config");
    // More bytes shifted off than there are, and a channel too few.
    let deep = Cookie::new(32, 1);
    let more = written(&deep, element(&|e| e.low_bytes = 3));
    let few = written(&deep, element(&|_| {}));
    for (cookie, packet) in [(Cookie::new(16, 1), more), (Cookie::new(32, 2), few)] {
        let result = decode(&cookie, &packet);
        assert!(matches!(result, Err(Error::Malformed(_))), "{result:?}");
    }
}

#[test]
fn a_packet_takes_bytes_for_what_it_holds() {
    // CoreAudio refuses longer packets, and says nothing about samples of no
    // bits but gives zeros for them.
    let mut long = Cookie::new(16, 1);
    long.frame_length = 4097;
    assert!(Config::parse(&long.bytes()).is_err());
    for (depth, low_bytes) in [(16, 2), (24, 3)] {
        let mut w = BitWriter::new();
        support::write_narrow(&mut w, 0, 0, low_bytes, 1, &[0; 4096]);
        let result = decode(&Cookie::new(depth, 1), &finish(w));
        assert!(matches!(result, Err(Error::Malformed(_))), "{result:?}");
    }
    // The most samples for the fewest bytes are silence. Each channel has a
    // header, a first residual, and a run of zeros that is written out.
    for channels in 1..=8u8 {
        let cookie = Cookie::new(32, channels);
        let mut w = BitWriter::new();
        for _ in 0..channels {
            let element = Element {
                low_bytes: 0,
                channels: vec![Channel {
                    rice_modifier: 4,
                    residuals: vec![0; 4096],
                    ..Default::default()
                }],
                ..Default::default()
            };
            element.write(&mut w, &cookie);
        }
        let packet = finish(w);
        let samples = decode(&cookie, &packet).unwrap();
        assert_eq!(samples, vec![0; 4096 * channels as usize]);
        assert!(packet.len() >= 13 * channels as usize, "{}", packet.len());
    }
}

/// Encodes channels of any samples of 32 bits.
fn encode(cookie: &Cookie, x: &[i64], y: &[i64], low_bytes: u32, mix: (u32, u32)) -> Vec<u8> {
    let low = 8 * low_bytes;
    let lows = x.iter().zip(y).flat_map(|(&x, &y)| [x, y]);
    let lows = lows.map(|v| (v & ((1 << low) - 1)) as u32);
    let (x, y): (Vec<i64>, Vec<i64>) = (x.iter().zip(y))
        .map(|(x, y)| (x >> low, y >> low))
        .map(|(l, r)| match mix.1 {
            0 => (l, r),
            weight => (r + ((l - r) * weight as i64 >> mix.0), l - r),
        })
        .unzip();
    let bits = cookie.bit_depth as u32 - low + 1;
    let channel = |x: &[i64], coefs: &[i16], shift| Channel {
        shift,
        rice_modifier: 4,
        coefs: coefs.to_vec(),
        residuals: support::predict(x, coefs, shift, bits),
        ..Default::default()
    };
    let element = Element {
        tag: 1,
        low_bytes,
        mix_shift: mix.0,
        mix_weight: mix.1,
        low: if low > 0 { lows.collect() } else { Vec::new() },
        channels: vec![
            channel(&x, &[700, -200, 30, -5], 9),
            channel(&y, &[300, 20, 3, 5, -8, 1], 8),
        ],
    };
    let mut w = BitWriter::new();
    element.write(&mut w, cookie);
    finish(w)
}

/// What CoreAudio cannot play: it takes 33 bits for other numbers, loses bits of
/// three shifted off bytes, and with a Rice limit of 0 shifts a word by all of its
/// bits. The description has an answer for each.
#[test]
fn what_only_the_description_defines_gives_back_the_samples() {
    let mut rng = Rng(21);
    let mut wave = |bits: u32, walk: u32| -> Vec<i64> {
        let most = (1i64 << (bits - 1)) - 1;
        let mut at = 0i64;
        (0..400)
            .map(|i| {
                at = (at + i64::from(rng.residual(walk))).clamp(-most - 1, most);
                if i % 97 == 0 {
                    [most, -most - 1][i / 97 % 2]
                } else {
                    at
                }
            })
            .collect()
    };
    for walk in [6, 20, 32] {
        for mix in [(0, 0), (0, 1), (2, 1), (2, 3)] {
            for (depth, low_bytes, kb) in [
                (32, 0, 14),
                (32, 3, 14),
                (32, 2, 0),
                (24, 3, 14),
                (16, 0, 0),
            ] {
                let walk = walk.min(depth as u32);
                let (x, y) = (wave(depth as u32, walk), wave(depth as u32, walk));
                let mut cookie = Cookie::new(depth, 2);
                cookie.kb = kb;
                let samples = decode(&cookie, &encode(&cookie, &x, &y, low_bytes, mix)).unwrap();
                let want = x.iter().zip(&y).flat_map(|(&x, &y)| [x as i32, y as i32]);
                assert!(
                    samples.into_iter().eq(want),
                    "{depth} {low_bytes} {kb} {mix:?} {walk}"
                );
            }
        }
    }
}

#[test]
fn damaged_packets_are_errors_and_never_panic() {
    let mono = Cookie::new(16, 1);
    let malformed = |cookie: &Cookie, packet: &[u8]| {
        let result = decode(cookie, packet);
        assert!(matches!(result, Err(Error::Malformed(_))), "{result:?}");
    };
    malformed(&mono, &[]);
    malformed(&mono, &[0xe0]);
    let mut w = BitWriter::new();
    write_verbatim(&mut w, 0, 16, 1, &[1, 2, 3]);
    let good = finish(w);
    assert_eq!(decode(&mono, &good).unwrap(), [1, 2, 3]);
    malformed(&Cookie::new(16, 2), &good);
    (0..good.len() - 1).for_each(|cut| malformed(&mono, &good[..cut]));
    let mut long = good.clone();
    long[2..7].fill(0xff);
    malformed(&mono, &long);

    let mut rng = Rng(3);
    for (name, ..) in FILES {
        let data = read(name);
        let caf = oc_caf::File::parse(&data).unwrap();
        let config = Config::parse(&caf.cookie).unwrap();
        let mut decoders = [
            Decoder::new(config.clone()),
            Decoder::scalar(config.clone()),
        ];
        for run in 0..300 {
            let mut packet = caf.packets[run % caf.packets.len()].data.to_vec();
            for _ in 0..1 + rng.below(3) {
                // Most often in the headers.
                let within = if rng.below(4) > 0 {
                    60
                } else {
                    packet.len() as u32
                };
                let at = rng.below(within.min(packet.len() as u32)) as usize;
                packet[at] ^= 1 << rng.below(8);
            }
            let [one, other] = &mut decoders;
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let results = (
                one.decode_packet(&packet, &mut a),
                other.decode_packet(&packet, &mut b),
            );
            assert_eq!(results.0, results.1);
            assert!(a == b, "{name}: the vector code differs");
            let depth = config.bit_depth;
            assert!(a.iter().all(|&s| s << (32 - depth) >> (32 - depth) == s));
        }
    }
}
