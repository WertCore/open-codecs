# AC-3 and E-AC-3

`oc-ac3` is written from ETSI TS 102 366 V1.4.1 (the same text as ATSC A/52). This
page has what decodes, how that was checked, and what the decoder does where the text
is silent, wrong or contradicts the streams.

## What decodes

| | State |
|---|---|
| AC-3 | All sample rates, bit rates and channel arrangements with 1+1 and LFE, block switching, coupling with phase flags, rematrixing, delta bit allocation, dither, both check sums, the alternate syntax (version 6) |
| AC-3, versions 9 and 10 | Half and a quarter of the sample rate; not in the standard, see [below](#where-the-text-is-silent) |
| E-AC-3 | Frames of 1, 2, 3 and 6 blocks, all strategies for exponents and SNR offsets, adaptive hybrid transform with vector and gain adaptive quantisation, spectral extension with attenuation, enhanced coupling, transient pre-noise processing |
| More channels | Dependent substreams with every channel map, also behind an AC-3 core as on Blu-ray discs |
| Several programmes | One of up to eight, `ocaudio --programme`, or an associated one mixed into the main one as the stream says: levels for both and for single channels, and where a mono one comes from, `ocaudio --associated` |
| Dolby Atmos | The channel bed, and a note that there is more |
| Output | All channels in the order of WAVE files, or stereo with the levels of the stream: Lo/Ro, Lt/Rt, or the one it prefers |
| Loudness | `dynrng` by default; off, or `compr`; `dialnorm` only on request |

`ocaudio` and `ocprobe` read raw streams in both byte orders, WAVE (with the bursts of
IEC 61937, as S/PDIF has them, or without), MP4, QuickTime, Matroska, AVI, CAF, MPEG-TS and
M2TS, and MPEG program streams (`.vob`, `.evo`, `.mpg`). `oc-player` does not play it
yet.

Options of `ocaudio`:

```
--drc off|line|heavy          the full range, `dynrng` (default), or `compr`
--dialnorm                    speech at -31 dB in all streams
--downmix auto|stereo|matrix  two channels
--programme 0-7               which of several programmes
--associated 1-7              mixes another one into it
--no-dither                   nothing where the encoder asks for noise
--ignore-crc                  decode frames whose check sums are wrong
```

Rejected by name: versions above 16, and a packet with more than a second of sound.
Where the sample rate changes, as it can in a recording, the sound goes on in another file.
Units with other channels than most are mixed for the speakers of the track.

## How it was checked

FFmpeg 9.1 and Apple's CoreAudio (macOS 26) ran as black boxes. Encoders ask for noise
where they leave out mantissas, and each decoder has its own, so output with noise cannot
be equal. The streams were therefore rewritten so that they ask for none, without a change
of anything else, and then compared. No single decoder is enough: FFmpeg differs from
CoreAudio and from `oc-ac3` in some AC-3 blocks with short transforms, adds its own noise in
the hybrid transform and has no transient pre-noise processing. CoreAudio works
with about 16 bits in places, and decorrelates coupled channels of E-AC-3 with long
blocks, which the standard does not have.

Largest difference, full scale being 1:

| Public streams | Files | CoreAudio | FFmpeg |
|---|---|---|---|
| AC-3 | 14 | 2.5e-5 in all | 2e-7 in three; up to 0.1 in blocks with short transforms in the others |
| E-AC-3 without the hybrid transform and spectral extension | 11 | 3e-6 in nine, the others have coupling | 2e-7 in nine, short transforms in the other two |
| E-AC-3 with them, and no long coupled blocks | 4 | 83 to 92 dB below the sound | 30 to 43 dB, its noise |
| E-AC-3 with them and coupling | 10 | 25 to 50 dB, its decorrelation | 24 to 63 dB, its noise |

A fortieth file, from a Blu-ray disc with an AC-3 core and E-AC-3 behind it, was compared with
its noise. All of them decode without an error but for what follows the last frame of one.

So for the last ten files no other decoder confirms the output as a whole. Their tools are
confirmed one by one, by the other files and by the written streams below. The samples of
FFmpeg's FATE suite, which `tests/ac3.ps1` uses:

| | CoreAudio | FFmpeg |
|---|---|---|
| `monsters_inc_2.0_192_small.ac3` | 1.7e-6 | 6e-3 |
| `monsters_inc_5.1_448_small.ac3` | 1e-9 | 2e-11 |
| `millers_crossing_4.0.ac3` | 3e-6 | 0.1 |
| `csi_miami_stereo_128_spx.eac3` | 1.6e-5 | 7e-3 |
| `csi_miami_5.1_256_spx_small.eac3` | 1.7e-5 | 9e-3 |
| `matrix2_commentary1_stereo_192_small.eac3` | 1.5e-2 | 9e-8 |
| `serenity_english_5.1_1536_small.eac3` | 2e-10 | 2e-11 |
| `the_great_wall_7.1.eac3` | 1.6e-6 | 6e-8 |

347 streams from FFmpeg's encoder, with all rates, channel arrangements and bit rates, are
within 8.4e-7 of FFmpeg.

### Tools that no public stream here has

They are confirmed only by streams written for the purpose with a writer of our own, which
puts random values into every field that has any. Another decoder had to give the same
sound, so a wrong idea of a field shows, unless that decoder has the same one:

| Only in written streams | Equal to |
|---|---|
| Delta bit allocation, phase flags, 1+1 | FFmpeg and CoreAudio |
| Versions 9 and 10 | FFmpeg |
| Frames of 2 blocks | FFmpeg and CoreAudio |
| SNR offsets for each block or channel | CoreAudio |
| Enhanced coupling | CoreAudio |
| Channel maps other than 7.1, such as 5.1.4 with height channels | FFmpeg and CoreAudio, each but for channels that it leaves silent |
| Mixing metadata | FFmpeg and CoreAudio read over it at the right length; they do not mix, so the mix itself is only what clause E.2.10 says |
| Half the sample rate in E-AC-3 | nothing: **unverified** |

These also have public streams, and written ones besides:

| | Equal to |
|---|---|
| Coupling, rematrixing, short blocks, all exponent strategies, frames of 1 and 3 blocks | FFmpeg and CoreAudio |
| Hybrid transform for channels, coupling and LFE | CoreAudio, 86 dB below the sound |
| Spectral extension with attenuation | FFmpeg and CoreAudio |
| Transient pre-noise processing | CoreAudio, but for the 128 samples of the last fade (9e-4) |
| 7.1 from dependent substreams | FFmpeg and CoreAudio |

19 written streams are in `crates/oc-ac3/tests/data`. Their names say what they have; the
tests keep what they decoded to when they were compared.

`tests/ac3.ps1` repeats what can be repeated with FFmpeg alone. The output is the same bit for
bit on ARM64 and on x86_64, with AVX2 and without it (under Rosetta).

## Where the text is silent

The streams or the other decoders decided these:

* *Noise* is even between -0.707 and 0.707 of a mantissa, as the text proposes; CoreAudio
  has 3 dB less. In the hybrid transform it is put into the coefficients of the transform.
* *Delta bit allocation of the coupling channel* counts its bands from the first one of
  that channel. The pseudo code starts at 0. CoreAudio does the former.
* *`fgaincode`* of 0 brings back the default gain in every block, as the syntax says and
  CoreAudio does. FFmpeg goes on with the gains before.
* *The first bit of a band structure for coupling* does not count, also if the structure is
  the default or goes on.
* *Enhanced coupling* is decoded as V1.4.1 has it, with amplitudes only. Older editions have
  angles and chaos in the fields that are reserved now. CoreAudio ignores them, too. Where it
  starts at band 13, the compensation for low frequencies goes on into the coupling channel.
* *Transients* are placed in the time of the encoder, 256 samples before that of the output.
* *Versions 9 and 10* halve the decay of the masking curve once or twice, and take the
  hearing threshold of the band with half or a quarter of the number.
* *Half the sample rate in E-AC-3* is in V1.2.1 and gone later. Nothing says whether the bit
  allocation changes like that of version 9. The decoder tries it with and without, and
  keeps what gives a valid frame. No stream and no other decoder was found.
* *Levels for a stereo mix* are -3 dB where E-AC-3 sends none. FFmpeg has -4.5 dB for the
  center and -6 dB for the surround channels.

CoreAudio does some things that the text does not have: it decorrelates coupled channels of
E-AC-3 with long blocks, and leaves out a transient that comes less than a frame after another.
Some layouts lose a channel in it or in FFmpeg. In such cases the text was followed, and the
other decoder agreed.

## Damaged input

Check sums are verified. A frame that is damaged or breaks a rule is an error, and a unit of
silence in `ocaudio`, which counts them; the next one starts without what was before. Streams
are found again after anything that is no frame. Sizes are bounded by the fields they
are in; a packet has at most 49152 samples per channel, a unit at most nine substreams.
`cargo run --release -p oc-ac3 --example fuzz_ac3` decodes damaged streams, with and without the
check sums.

## Speed

One thread on an Apple M2, CPU seconds, lowest of 5 interleaved runs. FFmpeg ran as a whole
program with `-threads 1 -f null`, CoreAudio through `AudioConverter` and `oc-ac3` through a
program that only decodes, both from memory.

| | Audio | `oc-ac3` | FFmpeg | CoreAudio |
|---|---|---|---|---|
| AC-3 5.1, 448 kbit/s | 748 s | 1.07 | 1.43 | 3.65 |
| AC-3 5.1, 640 kbit/s | 512 s | 0.91 | 1.18 | 2.48 |
| AC-3 stereo, 192 kbit/s | 1668 s | 0.83 | 1.94 | 4.67 |
| E-AC-3 5.1, 640 kbit/s, 3 blocks | 525 s | 0.96 | 1.56 | 2.79 |
| E-AC-3 5.1, 256 kbit/s, spectral extension and hybrid transform | 1280 s | 1.22 | 2.10 | 6.74 |
| E-AC-3 mono, 64 kbit/s, hybrid transform | 5250 s | 1.08 | 5.03 | 5.46 |
| E-AC-3 7.1, 1.66 Mbit/s, 1 block | 202 s | 0.75 | 1.61 | 1.84 |

`ocaudio` from a raw file to a 16-bit WAVE file, against `ffmpeg -threads 1` and `afconvert`,
CPU seconds and after the slash elapsed ones. FFmpeg writes while it decodes, so it can be done
earlier with more work:

| | Audio | `ocaudio` | FFmpeg | `afconvert` |
|---|---|---|---|---|
| AC-3 5.1, 448 kbit/s | 374 s | 0.70 / 0.90 | 0.91 / 0.75 | 1.79 / 1.95 |
| AC-3 stereo, 192 kbit/s | 836 s | 0.55 / 0.67 | 0.97 / 0.61 | 2.14 / 2.26 |
| E-AC-3 5.1, 256 kbit/s | 640 s | 1.10 / 1.53 | 1.48 / 1.22 | 3.90 / 4.30 |
| E-AC-3 7.1, 1.66 Mbit/s | 101 s | 0.45 / 0.51 | 0.86 / 0.52 | does not read it |

There is no code for a certain processor: loops of fixed size vectorise on each, with AVX2 where
it is found. The speed on a real x86_64 processor is not known.
