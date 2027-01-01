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
