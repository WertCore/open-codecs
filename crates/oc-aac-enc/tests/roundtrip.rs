//! What the encoder writes, read by `oc-aac`.

use oc_aac::{parse_audio_specific_config, Decoder};
use oc_aac_enc::{Encoder, DELAY};

/// A sound of each kind: tones, noise and clicks, by channel, interleaved.
fn sound(rate: u32, channels: usize, samples: usize) -> Vec<f32> {
    let mut state = 1u32;
    let mut low = vec![0f32; channels];
    let mut out = Vec::with_capacity(samples * channels);
    for n in 0..samples {
        let t = n as f32 / rate as f32;
        let click = (-((n % 9000) as f32) / 300.0).exp();
        for (c, low) in low.iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (state >> 16) as f32 / 32768.0 - 1.0;
            *low += (noise - *low) * 0.2;
            let tone = (t * 6.283 * (220.0 + 110.0 * c as f32)).sin() * 0.3 + (t * 6.283 * 1870.0).sin() * 0.1;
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
        encoder.push(part, |packet| packets.push(packet));
    }
    encoder.finish(|packet| packets.push(packet));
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
