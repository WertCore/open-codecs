//! Puts an associated programme, such as a description for the blind, into the main one
//! (clause E.2.10). Both say how loud each of them is to be.

use std::f64::consts::FRAC_PI_2;

use crate::header::Header;
use crate::layout::{self, Speaker};

/// Samples of a programme, channel by channel for each point in time, and the header of
/// its first frame.
pub struct Programme<'a> {
    pub samples: &'a [f32],
    pub speakers: &'a [Speaker],
    pub header: &'a Header,
}

/// Mixes `other` into `main`, whose channels are for `speakers`. `is_downmixed` says
/// that the stream had more.
pub fn mix(
    main: &mut [f32],
    speakers: &[Speaker],
    header: &Header,
    is_downmixed: bool,
    other: &Programme,
) {
    let (said, said_by_main) = (&other.header.programme, &header.programme);
    let mut further = said.channels[6..].iter();
    let gains = speakers.iter().enumerate().map(|(channel, speaker)| {
        let of_channel = match speaker {
            _ if is_downmixed => said.downmix,
            Speaker::Left => said.channels[0],
            Speaker::Center => said.channels[1],
            Speaker::Right => said.channels[2],
            Speaker::LeftSurround => said.channels[3],
            Speaker::BackCenter if !speakers.contains(&Speaker::LeftSurround) => said.channels[3],
            Speaker::RightSurround => said.channels[4],
            Speaker::Lfe => said.channels[5],
            _ => further.next().copied().unwrap_or(1.0),
        };
        own(header, channel) * said.other * of_channel
    });
    let gains: Vec<f32> = gains.collect();

    // How much of each channel of the other one each of these gets.
    let mut rows = match other.header.mode {
        0 | 1 => {
            let of_channel = |channel: usize| match other.speakers.get(channel) {
                Some(Speaker::Lfe) => vec![0.0; speakers.len()],
                _ => pan(said.pan[channel.min(1)], speakers),
            };
            let columns: Vec<_> = (0..other.speakers.len()).map(of_channel).collect();
            let row = |output: usize| columns.iter().map(|column| column[output]).collect();
            (0..speakers.len()).map(row).collect::<Vec<Vec<f32>>>()
        }
        _ => {
            let rows = layout::mix(other.speakers, speakers, &other.header.mix);
            let width = other.speakers.len();
            rows.iter().map(|row| row[..width].to_vec()).collect()
        }
    };
    for row in &mut rows {
        for (channel, gain) in row.iter_mut().enumerate() {
            *gain *= own(other.header, channel) * said_by_main.other;
        }
    }

    let others = other.samples.chunks_exact(other.speakers.len());
    for (frame, other) in main.chunks_exact_mut(speakers.len()).zip(others) {
        for ((sample, gain), row) in frame.iter_mut().zip(&gains).zip(&rows) {
            let sum: f32 = row
                .iter()
                .zip(other)
                .map(|(gain, other)| gain * other)
                .sum();
            *sample = *sample * gain + sum;
        }
    }
}

/// What a programme says of its own channel. Only 1+1 has two values.
fn own(header: &Header, channel: usize) -> f32 {
    let second = header.mode == 0 && channel == 1;
    header.programme.own[usize::from(second)]
}

/// How much of a mono programme each speaker gets (Tables E.2.13 to E.2.15). The
/// standard has this for stereo and for 5.1; what has less than 5.1 is like stereo.
fn pan(position: u8, speakers: &[Speaker]) -> Vec<f32> {
    use Speaker::*;
    let has = |speaker| speakers.contains(&speaker);
    // Values from 240 on are reserved.
    let at = if position < 240 { position } else { 0 };
    // The speakers on the way, and where the first of them is: what is between two
    // of them goes to both, with the same power.
    let around: &[(u8, Speaker)] = if !has(Left) {
        &[(0, Center)]
    } else if has(Center) && has(LeftSurround) {
        &[
            (0, Center),
            (20, Right),
            (73, RightSurround),
            (167, LeftSurround),
            (220, Left),
            (240, Center),
        ]
    } else {
        // Halfway from left to right in the middle, and only one of them at the sides.
        &[
            (0, Left),
            (20, Right),
            (100, Right),
            (140, Left),
            (220, Left),
            (255, Right),
        ]
    };
    let next = around.iter().position(|&(start, _)| start > at);
    let (from, to) = match next {
        Some(next) => (around[next - 1], around[next]),
        None => (around[around.len() - 1], around[around.len() - 1]),
    };
    let is_stereo = around.len() > 1 && around[0].1 == Left;
    let way = match (at, to.0) {
        _ if from.1 == to.1 => 0.0,
        // These two are 40 steps apart, with the middle at 0.
        (0..=19, _) if is_stereo => (f64::from(at) + 20.0) / 40.0,
        (220.., _) if is_stereo => (f64::from(at) - 220.0) / 40.0,
        (_, end) => f64::from(at - from.0) / f64::from(end - from.0),
    };
    let (sin, cos) = (FRAC_PI_2 * way).sin_cos();
    let gain = |speaker: &Speaker| match speaker {
        _ if *speaker == from.1 => cos as f32,
        _ if *speaker == to.1 => sin as f32,
        _ => 0.0,
    };
    speakers.iter().map(gain).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Speaker::*;

    #[test]
    fn a_mono_programme_is_where_it_says() {
        let stereo = |at| pan(at, &[Left, Right]);
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let close = |found: Vec<f32>, want: &[f32]| {
            let same = found.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6);
            assert!(same && found.len() == want.len(), "{found:?} {want:?}");
        };
        close(stereo(0), &[half, half]);
        close(stereo(20), &[0.0, 1.0]);
        close(stereo(99), &[0.0, 1.0]);
        close(stereo(120), &[half, half]);
        close(stereo(180), &[1.0, 0.0]);
        close(stereo(230), &[0.923_879_5, 0.382_683_4]);
        let all = [Left, Right, Center, Lfe, LeftSurround, RightSurround];
        close(pan(0, &all), &[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        close(pan(10, &all), &[0.0, half, half, 0.0, 0.0, 0.0]);
        close(pan(20, &all), &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        close(pan(73, &all), &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        close(pan(120, &all), &[0.0, 0.0, 0.0, 0.0, half, half]);
        close(pan(167, &all), &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        close(pan(230, &all), &[half, 0.0, half, 0.0, 0.0, 0.0]);
        close(pan(255, &all), &pan(0, &all));
        close(pan(99, &[Center]), &[1.0]);
        for speakers in [
            &all[..],
            &[Left, Right],
            &[Left, Right, Center],
            &[Center, Lfe],
        ] {
            for at in 0..=255 {
                let power: f32 = pan(at, speakers).iter().map(|gain| gain * gain).sum();
                assert!((power - 1.0).abs() < 1e-6, "{at} {speakers:?}");
            }
        }
    }
}
