use super::*;

/// A picture with texture, flat parts, edges and motion of several kinds.
fn picture(w: usize, h: usize, t: usize, depth: u32) -> Vec<u16> {
    let mut out = Vec::with_capacity(w * h * 3 / 2);
    let scale = (1 << (depth - 8)) as f64;
    let mut noise = 1u32 + t as u32;
    let mut next = move || {
        noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
        noise >> 30
    };
    for c in 0..3 {
        let sub = (c > 0) as usize;
        for y in 0..h >> sub {
            for x in 0..w >> sub {
                let (x, y) = ((x << sub) as f64, (y << sub) as f64);
                let shift = if (x / 40.0 + y / 40.0) as usize % 5 == 0 { -2.25 } else { 1.5 } * t as f64;
                let u = x + shift;
                let v = y + 0.75 * t as f64;
                let detail = 120.0 + 60.0 * (u / 9.0).sin() * (v / 13.0).cos() + 30.0 * ((u + 2.0 * v) / 31.0).sin();
                let flat = 90.0 + 0.2 * (x * 0.3 + y + t as f64);
                let hard = if ((u / 7.0) as i64 + (v / 5.0) as i64) % 2 == 0 { 40.0 } else { 200.0 };
                let value = match ((x / 48.0) as usize + (y / 32.0) as usize * 3) % 5 {
                    0 | 1 => detail + next() as f64,
                    2 => hard,
                    _ => flat,
                };
                let value = if c > 0 { 128.0 + (value - 128.0) * 0.4 } else { value };
                out.push((value * scale).clamp(0.0, 255.0 * scale) as u16);
            }
        }
    }
    out
}

/// Encodes pictures, checks that a decoder gets what the encoder has, and gives
/// the packets.
pub(super) fn round_trip(config: EncoderConfig, frames: &[Vec<u16>]) -> Vec<Packet> {
    let what = format!("{}x{} {} bits {:?} {:?} {:?}", config.width, config.height, config.bit_depth, config.rate, config.preset, config.stress);
    let mut encoder = Encoder::new(EncoderConfig { reconstruct: true, ..config.clone() }).unwrap();
    let mut packets = Vec::new();
    for frame in frames {
        packets.extend(if config.bit_depth == 8 {
            encoder.encode(&frame.iter().map(|&v| v as u8).collect::<Vec<_>>()).unwrap()
        } else {
            encoder.encode_words(frame).unwrap()
        });
    }
    packets.extend(encoder.finish());
    assert_eq!(packets.len(), frames.len(), "{what}");
    let mut stream = Vec::new();
    for nal in packets.iter().flat_map(|p| &p.nals) {
        stream.extend([0, 0, 0, 1]);
        stream.extend_from_slice(nal);
    }
    // For a look with other decoders: the stream, and what it should give.
    if let Ok(path) = std::env::var("OC_KEEP") {
        let path = format!("{path}/{}", config.stress.map_or(format!("{:?}", config.preset), |seed| seed.to_string()));
        std::fs::write(path.clone() + ".265", &stream).unwrap();
        let mut all = vec![Vec::new(); frames.len()];
        for p in &packets {
            all[p.index] = p.picture.clone().unwrap();
        }
        let bytes: Vec<u8> = all.iter().flatten().flat_map(|&v| if config.bit_depth == 8 { vec![v as u8] } else { v.to_le_bytes().to_vec() }).collect();
        std::fs::write(path + ".yuv", bytes).unwrap();
    }
    let decoded = oc_hevc::Decoder::new().decode_annex_b(&stream).unwrap_or_else(|error| panic!("{what}: {error}"));
    assert_eq!(decoded.len(), frames.len(), "{what}");
    for packet in &packets {
        let (picture, made) = (&decoded[packet.index], packet.picture.as_ref().unwrap());
        let (w, h) = (config.width, config.height);
        assert_eq!((picture.visible_width, picture.visible_height), (w, h));
        let mut at = 0;
        for (c, (plane, sub)) in [(&picture.y, 0), (&picture.u, 1), (&picture.v, 1)].into_iter().enumerate() {
            for y in 0..h >> sub {
                let (got, want) = (&plane.data[y * plane.width..][..w >> sub], &made[at..][..w >> sub]);
                if let Some(x) = got.iter().zip(want).position(|(a, b)| a != b) {
                    panic!("{what}: picture {} component {c} at {x},{y}: {} {}", packet.index, got[x], want[x]);
                }
                at += w >> sub;
            }
        }
    }
    packets
}

fn psnr(packets: &[Packet], config: &EncoderConfig) -> f64 {
    let error: u64 = packets.iter().map(|p| p.error[0]).sum();
    let mean = error as f64 / (config.width * config.height * packets.len()) as f64;
    20.0 * ((1 << config.bit_depth) as f64 - 1.0).log10() - 10.0 * mean.max(1e-9).log10()
}

#[test]
fn any_choice_is_decoded_the_same() {
    let seeds: Vec<u32> = match std::env::var("OC_SEEDS") {
        Ok(range) => {
            let (a, b) = range.split_once("..").unwrap();
            (a.parse().unwrap()..b.parse().unwrap()).collect()
        }
        Err(_) => (0..60).collect(),
    };
    for seed in seeds {
        let mut random = Random(seed * 2 + 1);
        (0..3).for_each(|_| { random.below(2); });
        let size = |r: &mut Random| [2, 8, 14, 64, 66, 120, 200, 130][r.below(8)];
        let (width, height) = (size(&mut random), size(&mut random));
        let bit_depth = [8, 10][random.below(2)];
        let config = EncoderConfig {
            width,
            height,
            bit_depth,
            rate: RateControl::Quantizer(random.below(52) as i32),
            group: 1 << random.below(4),
            keyframe_interval: [3, 7, 100][random.below(3)],
            slices: [1, 1, 2, 3][random.below(4)],
            threads: 1 + random.below(4),
            stress: Some(seed),
            ..EncoderConfig::default()
        };
        let frames: Vec<_> = (0..10).map(|t| picture(width, height, t, bit_depth)).collect();
        round_trip(config, &frames);
    }
}

#[test]
fn every_preset_gives_what_is_decoded() {
    let mut last = f64::MAX;
    for preset in [Preset::Fastest, Preset::Faster, Preset::Fast, Preset::Medium, Preset::Slow, Preset::Slowest] {
        let config = EncoderConfig { width: 208, height: 120, preset, ..EncoderConfig::default() };
        let frames: Vec<_> = (0..11).map(|t| picture(208, 120, t, 8)).collect();
        let packets = round_trip(config.clone(), &frames);
        let bytes: usize = packets.iter().map(Packet::bytes).sum();
        eprintln!("{preset:?}: {bytes} bytes {:.2} dB", psnr(&packets, &config));
        last = last.min(bytes as f64);
    }
    assert!(last > 0.0);
}

/// Pictures with a change of scene, a part without motion, and noise.
fn scenes(w: usize, h: usize, count: usize) -> Vec<Vec<u16>> {
    let mut state = 77u32;
    (0..count)
        .map(|t| match t {
            0..=29 => picture(w, h, t, 8),
            30..=49 => vec![90; w * h * 3 / 2],
            50..=59 => (0..w * h * 3 / 2)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u16
                })
                .collect(),
            _ => picture(w, h, 2 * t, 8).into_iter().map(|v| 255 - v).collect(),
        })
        .collect()
}

#[test]
fn a_receiver_never_waits_for_bits() {
    let (w, h, fps) = (160, 96, 25);
    let frames = scenes(w, h, 90);
    for (rate, constant, size) in [(300_000, true, 300_000), (300_000, false, 100_000), (60_000, false, 60_000), (2_000_000, true, 500_000)] {
        let config = EncoderConfig {
            width: w,
            height: h,
            fps: (fps, 1),
            preset: Preset::Fastest,
            rate: RateControl::Bitrate(rate * 9 / 10),
            buffer: Some(Buffer { rate, size, constant }),
            signal_buffer: true,
            keyframe_interval: 40,
            ..EncoderConfig::default()
        };
        let packets = round_trip(config, &frames);
        let (more, size) = (rate as f64 / fps as f64, size as f64);
        // Filled up to what the first message says.
        let mut full = size * 0.9;
        for (i, packet) in packets.iter().enumerate() {
            let bits = packet.bytes() as f64 * 8.0;
            assert!(bits <= full, "picture {i} at {rate}: {bits} of {full}");
            full += more - bits;
            assert!(!constant || full <= size + 128.0, "picture {i} at {rate}: {full} of {size}");
            full = full.min(size);
        }
        let total: usize = packets.iter().map(Packet::bytes).sum();
        let mean = total as f64 * 8.0 * fps as f64 / frames.len() as f64;
        assert!(mean <= rate as f64 * 1.15, "{mean} {rate}");
        if constant {
            assert!(mean > rate as f64 * 0.7, "{mean} {rate}");
        }
        assert!(packets.iter().filter(|p| p.keyframe).count() >= 3, "where scenes change");
    }
}

#[test]
fn two_passes_come_close_to_a_rate() {
    let (w, h) = (160, 96);
    let mut frames = scenes(w, h, 130);
    // Without the noise, which nothing foretells.
    frames.drain(50..60);
    for rate in [100_000, 800_000] {
        let config = EncoderConfig { width: w, height: h, preset: Preset::Fastest, rate: RateControl::Bitrate(rate), ..EncoderConfig::default() };
        let mut first = Encoder::new(config.clone()).unwrap();
        for frame in &frames {
            first.encode(&frame.iter().map(|&v| v as u8).collect::<Vec<_>>()).unwrap();
        }
        first.finish();
        let packets = round_trip(EncoderConfig { first_pass: first.statistics(), ..config }, &frames);
        let mean = packets.iter().map(Packet::bytes).sum::<usize>() as f64 * 8.0 * 30.0 / frames.len() as f64;
        assert!((mean / rate as f64 - 1.0).abs() < 0.1, "{mean} {rate}");
    }
}

#[test]
fn a_fade_takes_weights() {
    for bit_depth in [8, 10] {
        let (w, h) = (192, 112);
        let still = picture(w, h, 0, bit_depth);
        let black = 16 << (bit_depth - 8);
        let gray = 128 << (bit_depth - 8);
        // From black, with chroma as well.
        let fade = |t: usize| -> Vec<u16> {
            let part = (t as f64 / 16.0).min(1.0);
            still.iter().enumerate().map(|(i, &v)| {
                let from = if i < w * h { black } else { gray } as f64;
                (from + (v as f64 - from) * part).round() as u16
            }).collect()
        };
        let frames: Vec<_> = (0..20).map(fade).collect();
        let take = |weighted: bool, group: usize| {
            let config = EncoderConfig { width: w, height: h, bit_depth, weighted, group, preset: Preset::Fast, ..EncoderConfig::default() };
            let packets = round_trip(config.clone(), &frames);
            (packets.iter().map(Packet::bytes).sum::<usize>(), psnr(&packets, &config))
        };
        for group in [1, 4] {
            let (with, without) = (take(true, group), take(false, group));
            eprintln!("{bit_depth} bits, groups of {group}: {with:?} instead of {without:?}");
            assert!(with.0 * 10 < without.0 * 8, "{with:?} {without:?}");
        }
    }
}

#[test]
fn threads_do_not_change_the_stream() {
    let frames = scenes(200, 120, 70);
    for (preset, rate, buffer) in [
        (Preset::Faster, RateControl::Quality(24.0), None),
        (Preset::Medium, RateControl::Bitrate(400_000), None),
        (Preset::Fastest, RateControl::Bitrate(400_000), Some(Buffer { rate: 500_000, size: 400_000, constant: false })),
    ] {
        let stream = |threads: usize| -> Vec<Vec<u8>> {
            let config = EncoderConfig { width: 200, height: 120, preset, rate, buffer, threads, ..EncoderConfig::default() };
            round_trip(config, &frames).into_iter().flat_map(|p| p.nals).collect()
        };
        let one = stream(1);
        for threads in [2, 3, 8] {
            assert!(stream(threads) == one, "{preset:?} with {threads} threads");
        }
    }
}

#[test]
fn any_options_work_or_are_refused() {
    let seeds: u32 = std::env::var("OC_OPTIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let mut coded = 0;
    for seed in 0..seeds {
        let mut r = Random(seed * 2 + 1);
        (0..3).for_each(|_| {
            r.below(2);
        });
        let size = |r: &mut Random| [0, 1, 2, 4, 15, 16, 34, 64, 70, 98, 130, 208][r.below(12)];
        let (width, height) = (size(&mut r), size(&mut r));
        let bit_depth = [8, 10, 8, 10, 9][r.below(5)];
        let odd = [f32::NAN, f32::INFINITY, -1.0, 1e30, 0.0, 1.0, 1.0, 2.0][r.below(8)];
        let bits = [0, 999, 1000, 20_000, 1_000_000, 100_000_000, u64::MAX][r.below(7)];
        let config = EncoderConfig {
            width,
            height,
            bit_depth,
            fps: [(30, 1), (1, 1), (120, 1), (30000, 1001), (0, 1), (25, 0), (u32::MAX, 1)][r.below(7).min(r.below(7))],
            preset: Preset::ALL[r.below(6)],
            rate: match r.below(3) {
                0 => RateControl::Quantizer([-1, 0, 20, 51, 52, i32::MAX][r.below(6)]),
                1 => RateControl::Quality([0.0, 17.5, 30.0, 51.0, -1.0, f32::NAN][r.below(6)]),
                _ => RateControl::Bitrate(bits),
            },
            buffer: (r.below(3) == 0).then(|| Buffer { rate: bits, size: [0, 1000, 100_000, 10_000_000, u64::MAX][r.below(5)], constant: r.below(2) == 0 }),
            signal_buffer: r.below(4) == 0,
            first_pass: vec![Statistic { index: 0, bits: bits >> 3, class: r.below(9), base: odd }; r.below(4) * 3],
            keyframe_interval: [0, 1, 2, 9, usize::MAX][r.below(5)],
            group: [0, 1, 2, 3, 8, usize::MAX][r.below(6)],
            lookahead: [0, 1, 24][r.below(3)],
            scene_cuts: r.below(2) == 0,
            tree: odd,
            adaptive: [odd, 1.0][r.below(2)],
            weighted: r.below(2) == 0,
            threads: r.below(5),
            slices: [0, 1, 2, 1000][r.below(4)],
            lossless: r.below(5) == 0,
            ..EncoderConfig::default()
        };
        let count = [0, 1, 2, 9, 12][r.below(5)];
        if Encoder::new(config.clone()).is_ok() {
            let frames: Vec<_> = (0..count).map(|t| picture(width, height, t, bit_depth)).collect();
            let lossless = config.lossless;
            let packets = round_trip(config, &frames);
            coded += 1;
            if lossless {
                assert!(packets.iter().all(|p| p.error == [0; 3]), "seed {seed} loses something");
            }
        }
    }
    assert!(coded > seeds / 20);
}
