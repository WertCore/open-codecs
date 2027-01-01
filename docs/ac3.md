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
| Several programmes | One of up to eight, `ocaudio --programme` |
| Dolby Atmos | The channel bed, and a note that there is more |
| Output | All channels in the order of WAVE files, or stereo with the levels of the stream: Lo/Ro, Lt/Rt, or the one it prefers |
| Loudness | `dynrng` by default; off, or `compr`; `dialnorm` only on request |

`ocaudio` and `ocprobe` read raw streams in both byte orders, WAVE (with the bursts of
IEC 61937, as S/PDIF has them, or without), MP4, QuickTime, Matroska, AVI, MPEG-TS and
M2TS, and MPEG program streams (`.vob`, `.evo`, `.mpg`). `oc-player` does not play it
yet.

Options of `ocaudio`:

```
--drc off|line|heavy          the full range, `dynrng` (default), or `compr`
--dialnorm                    speech at -31 dB in all streams
--downmix auto|stereo|matrix  two channels
--programme 0-7               which of several programmes
--no-dither                   nothing where the encoder asks for noise
--ignore-crc                  decode frames whose check sums are wrong
```

Rejected by name: versions above 16, and a packet with more than a second of sound.
A file whose sample rate changes goes on with silence, as a WAVE file has one rate. Units
with other channels than most are mixed for the speakers of the track.

## How it was checked

FFmpeg 9.1 and Apple's CoreAudio (macOS 26) ran as black boxes. Encoders ask for noise
where they leave out mantissas, and each decoder has its own, so output with noise cannot
be equal. The streams were therefore rewritten so that they ask for none, without a change
of anything else, and then compared:

| | Against | Largest difference |
|---|---|---|
| Public AC-3 streams, and E-AC-3 without the hybrid transform and spectral extension | FFmpeg | 2e-7 |
| The same | CoreAudio | 2.1e-5; it has 16 bits at some point |
| 347 streams from FFmpeg's encoder: all rates, channel arrangements, bit rates | FFmpeg | 8.4e-7 |
| Public streams with the hybrid transform | CoreAudio | 85 to 92 dB below the sound; FFmpeg puts noise there in any case |

38 public streams decode without an error but for what follows the last frame.

Streams that use what encoders do not were written for the purpose: random values for every
field that has any. 19 short ones are in `crates/oc-ac3/tests/data`. What confirms each tool:

| | Public streams | Written streams, equal to |
|---|---|---|
| Coupling, rematrixing, short blocks, all exponent strategies | yes | FFmpeg, CoreAudio |
| Delta bit allocation, phase flags, 1+1 | no | FFmpeg, CoreAudio |
| Versions 9 and 10 | no | FFmpeg |
| 1, 2 and 3 blocks | 1 and 3 | FFmpeg, CoreAudio |
| SNR offsets for each block or channel | no | CoreAudio |
| Hybrid transform for channels, coupling and LFE | yes | CoreAudio |
| Spectral extension with attenuation | yes | FFmpeg, CoreAudio |
| Enhanced coupling | no | CoreAudio |
| Transient pre-noise processing | yes | CoreAudio, but for the 128 samples of the last fade (9e-4) |
| Dependent substreams | 7.1 | FFmpeg, and CoreAudio for the channels it has |
| Half the sample rate in E-AC-3 | no | nothing: **unverified** |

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

There is no code for a certain processor: loops of fixed size vectorise on each, with AVX2 where
it is found. The speed on a real x86_64 processor is not known.
