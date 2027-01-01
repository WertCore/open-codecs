//! What the encoder writes, read by `oc-aac`.

use oc_aac::{parse_audio_specific_config, Decoder};
use oc_aac_enc::{Encoder, FrameEncoder, Sequence, Window, DELAY};

/// A sound of each kind: tones, noise and clicks, by channel, interleaved.
fn sound(rate: u32, channels: usize, samples: usize) -> Vec<f32> {
    let mut state = 1u32;
    let mut low = vec![0f32; channels];
    let mut out = Vec::with_capacity(samples * channels);
    for n in 0..samples {
        let turns = std::f32::consts::TAU * n as f32 / rate as f32;
        let click = (-((n % 9000) as f32) / 300.0).exp();
        for (c, low) in low.iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (state >> 16) as f32 / 32768.0 - 1.0;
            *low += (noise - *low) * 0.2;
            let tone = (turns * (220.0 + 110.0 * c as f32)).sin() * 0.3 + (turns * 1870.0).sin() * 0.1;
            out.push(tone + 0.1 * *low + 0.3 * noise * click);
        }
    }
    out
}

fn there_and_back(rate: u32, channels: usize, bitrate: u32, input: &[f32]) -> (Vec<f32>, usize) {
    let mut encoder = Encoder::new(rate, channels, bitrate).unwrap();
    let config = parse_audio_specific_config(&encoder.configuration()).unwrap();
    assert_eq!((config.sample_rate, config.channels), (rate, channels));
    let mut packets = Vec::new();
    for part in input.chunks(channels * 777) {
        encoder.push(part, |packet| packets.push(packet)).unwrap();
    }
    encoder.finish(|packet| packets.push(packet)).unwrap();
    let mut decoder = Decoder::new(config).unwrap();
    let mut out = Vec::new();
    for packet in &packets {
        assert!(packet.len() <= 768 * channels);
        decoder.decode_frame(packet, &mut out).unwrap();
    }
    assert!(out.len() >= input.len() + DELAY * channels);
    out.drain(..DELAY * channels);
    out.truncate(input.len());
    (out, packets.iter().map(Vec::len).sum::<usize>() * 8)
}

fn signal_to_noise(a: &[f32], b: &[f32]) -> f32 {
    let signal: f64 = a.iter().map(|&v| (v as f64).powi(2)).sum();
    let noise: f64 = a.iter().zip(b).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
    (10.0 * (signal / noise.max(1e-12)).log10()) as f32
}

#[test]
fn every_layout_and_rate_comes_back() {
    for channels in [1, 2, 3, 4, 5, 6, 8] {
        for rate in [48_000, 44_100, 8_000, 96_000, 22_050] {
            let input = sound(rate, channels, 30_000);
            let (out, bits) = there_and_back(rate, channels, 128_000 * channels as u32, &input);
            // The low-frequency channel has only the lowest tones.
            let kept = |v: &[f32]| -> Vec<f32> {
                v.iter().enumerate().filter(|(n, _)| channels < 6 || n % channels != 3).map(|(_, &v)| v).collect()
            };
            let quality = signal_to_noise(&kept(&input), &kept(&out));
            let kbps = bits as f32 / channels as f32 / 30_000.0 * rate as f32 / 1000.0;
            println!("{channels} {rate}: {quality:.1} dB, {kbps:.0} kbit/s");
            assert!(quality > 17.0, "{channels} channels, {rate} Hz: {quality}");
        }
    }
}

#[test]
fn silence_is_small_and_loud_noise_fits() {
    let (out, bits) = there_and_back(48_000, 2, 256_000, &vec![0.0; 96_000]);
    assert!(out.iter().all(|&v| v == 0.0) && bits < 48 * 8 * 12);
    let mut state = 7u32;
    let loud: Vec<f32> = (0..96_000)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if state >> 31 == 0 { f32::MAX } else { f32::MIN }
        })
        .collect();
    there_and_back(48_000, 2, 576_000, &loud);
    there_and_back(48_000, 1, 1, &vec![f32::NAN; 5000]);
}

#[test]
fn an_attack_is_not_heard_before_it_starts() {
    let mut input = sound(48_000, 1, 24_000);
    input.iter_mut().for_each(|v| *v *= 0.0);
    let burst = sound(48_000, 1, 4000);
    input[12_345..16_345].copy_from_slice(&burst.iter().map(|v| v * 2.0).collect::<Vec<_>>());
    let (out, _) = there_and_back(48_000, 1, 128_000, &input);
    // 5 ms is what an ear does not tell apart.
    assert!(out[..12_345 - 240].iter().all(|v| v.abs() < 1e-3));
}

struct Random(u32);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}

const RATES: [u32; 13] = oc_aac::SAMPLE_RATES;

/// Encodes spectra with one kind of window after another, and decodes them.
fn spectra(rate: u32, channels: usize, frames: usize, mut fill: impl FnMut(usize, usize, bool) -> f32) {
    for bitrate in [16_000, 128_000, 288_000] {
        let mut encoder = FrameEncoder::new(rate, channels, bitrate * channels as u32).unwrap();
        let mut decoder = Decoder::new(parse_audio_specific_config(&encoder.configuration()).unwrap()).unwrap();
        let mut out = Vec::new();
        for frame in 0..frames {
            let sequence = Sequence::new(frame as u8);
            let short = sequence == Sequence::Short;
            let values: Vec<[f32; 1024]> =
                (0..channels).map(|_| std::array::from_fn(|line| fill(frame, line, short))).collect();
            let windows = vec![Window { sequence, kaiser: [false; 2] }; channels];
            let packet = encoder.encode_values(&values, &windows).unwrap();
            assert!(packet.len() <= 768 * channels, "{rate} {channels} {frame}: {}", packet.len());
            decoder.decode_frame(&packet, &mut out).unwrap_or_else(|e| panic!("{rate} {channels} {frame}: {e}"));
        }
        assert_eq!(out.len(), frames * 1024 * channels);
    }
}

#[test]
fn quiet_and_loud_bands_side_by_side() {
    for rate in RATES {
        for channels in [1, 2] {
            // One loud part, in each place, with next to nothing around it.
            for quiet in [0.0, 1e-30, 0.02, 3.0, 40.0, 3e3] {
                for loud in [1e5, 1e9] {
                    let mut random = Random(9);
                    spectra(rate, channels, 32, |frame, line, short| {
                        let (at, width) = if short { (line % 128 * 8, 64) } else { (line, 24) };
                        let sign = random.next() - 0.5;
                        let inside = (frame * 32..frame * 32 + width).contains(&at);
                        sign * if inside { loud } else { quiet }
                    });
                }
            }
        }
    }
}

#[test]
fn bands_of_any_level_are_valid() {
    let mut random = Random(77);
    let mut levels = Random(3);
    for rate in RATES {
        for channels in [1, 2, 6] {
            let mut level = 0.0;
            spectra(rate, channels, 40, |frame, line, _| {
                if line % [4, 8, 16, 52][frame / 4 % 4] == 0 {
                    // 240 dB, and a third of the bands empty.
                    level = if levels.next() < 0.3 { 0.0 } else { 10f32.powf(levels.next() * 12.0 - 3.0) };
                }
                (random.next() - 0.5) * level
            });
        }
    }
}

#[test]
fn short_windows_in_every_grouping() {
    for rate in [48_000, 16_000, 8_000] {
        for ends in 0..256usize {
            let mut random = Random(ends as u32);
            let mut encoder = FrameEncoder::new(rate, 2, 256_000).unwrap();
            let mut decoder = Decoder::new(parse_audio_specific_config(&encoder.configuration()).unwrap()).unwrap();
            // Loudness changes where a group ends.
            let mut level = [1e8, 1.0][ends >> 7];
            let mut values = [[0f32; 1024]; 2];
            for (window, lines) in values[0].chunks_exact_mut(128).enumerate() {
                if ends >> window & 1 != 0 {
                    level = 1e8 / level;
                }
                lines.iter_mut().for_each(|v| *v = (random.next() - 0.5) * level);
            }
            values[1] = values[0].map(|v| v * 0.5);
            let windows = [Window { sequence: Sequence::Short, kaiser: [true; 2] }; 2];
            let packet = encoder.encode_values(&values, &windows).unwrap();
            assert!(packet.len() <= 1536);
            decoder.decode_frame(&packet, &mut Vec::new()).unwrap();
        }
    }
}

#[test]
fn sounds_that_are_hard_to_code() {
    let mut random = Random(5);
    let special = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE / 8.0, -1e-40, f32::MAX, 0.0, 1.0];
    let mut sound = |kind: usize, n: usize| match kind {
        0 => special[(random.next() * 8.0) as usize],
        // Silence next to full scale, and clicks.
        1 => if n / 3000 % 2 == 0 { 0.0 } else { (random.next() - 0.5).signum() },
        2 => if n % 2777 == 0 { 1.0 } else { 0.0 },
        // A very quiet deep tone with a loud one far above, and the reverse.
        3 => (n as f32 * 0.01).sin() * 1e-6 + (n as f32 * 2.2).sin(),
        4 => (n as f32 * 0.01).sin() + (n as f32 * 2.2).sin() * 1e-6,
        _ => 1e-40,
    };
    for rate in RATES {
        for channels in [1, 2] {
            for kind in 0..6 {
                let input: Vec<f32> = (0..20_000).map(|n| sound(kind, n / channels)).collect();
                there_and_back(rate, channels, 128_000 * channels as u32, &input);
            }
        }
    }
}
