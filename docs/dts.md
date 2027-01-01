# DTS and DTS-HD

`oc-dts` is written from ETSI TS 102 114 V1.6.1. This page has what that text does
not say: what decodes, where the numbers that the standard leaves out come from,
where the standard contradicts itself or the streams, and what is still open.

## What decodes

| | State |
|---|---|
| Core | All channel arrangements of the standard, up to eight channels, LFE with both rates, prediction, vector coded high bands, intensity and sum/difference coding. All four stored forms: 16 and 14 bits a word in both byte orders |
| XCH, XXCH, X96, XBR | DTS-ES, 6.1 and 7.1, 96/24, DTS-HD High Resolution Audio; channels mixed into the core are taken out again |
| XLL | DTS-HD Master Audio with or without a core, several channel sets, up to 32 bits and 256 channels, coded low bits, smoothing buffer, embedded downmixes, up to 192 kHz |
| Core only | `Options::core_only`, `ocaudio --core` |
| Several audio assets | Any one of them, or those of a presentation mixed |
| DTS:X | The channel bed. `Frame::beyond` says that there is more; the standard does not describe it |
| 352.8 and 384 kHz | The lower two of four bands, as audio of 176.4 or 192 kHz. `Frame::source_rate` has the real rate. No sample |

Lossy formats come out as `f32`. Lossless frames are integers of the depth of the
source, and `Frame::lossless` is true only where every step to them is settled. It is
false for something listed under [Open](#open), for a changed sampling frequency, for
output that the options below change, and for the first frame of a stream above 96 kHz
with a mix, see [Two frequency bands](#two-frequency-bands).

### Options of `ocaudio`

The same as for [AC-3](ac3.md), but without any of them the samples stay as they are.

```
--drc off|line|heavy          nothing (default), or the gains of the encoder;
                              DTS has one kind, so line and heavy are the same
--dialnorm                    the dialogue normalisation gain (5.4.2, 5.8.3, 7.5.3.3)
--downmix auto|stereo|matrix  two channels: as the stream has coefficients for,
                              Lo/Ro, or Lt/Rt
--programme 0-31              one of several audio assets
--presentation 0-31           the assets that the stream says belong together, mixed
--core                        the core alone
```

* *Dynamic range.* The codes of the core are one for each subframe, or one for 256
  samples in the second auxiliary chunk (5.8.3), which goes first. Those of an audio
  asset go before both. Gains are those of Table D.4, without a ramp between them.
* *Stereo.* If the encoder has put a stereo mix into a lossless stream, that is the
  output. Otherwise the mix for 5.1 that the core or the first channel sets contain is
  mixed with the coefficients of the stream, from the auxiliary data (5.8.2) or the
  header of the channel set (8.3.2). Without any, the centre and the surround channels
  get 3 dB less, LFE is left out, and all become quieter until nothing can be too loud,
  as for AC-3. The standard has no default of its own.
* *Presentations.* Gains, limits for the range control and the final gain are as in
  7.5.3.3, C.5 and C.6, if the stream has them for the loudspeakers of its first asset.
* New gains are reached over a frame (C.7).

`ocprobe` lists the assets and presentations if there is more than one.

### Rare forms

No sample of these is known. They are written from the standard and tested with
streams of our own writer, `crates/oc-dts/tests/writer`. FFmpeg gives the same samples for
the first form and for Lt/Rt sound without a mask; it refuses or leaves out the others.

* *Lossless sources narrower than their container*, such as 20 bits in 24, get zeros at
  the end (8.3.2, `nBitResolution`).
* *Channel sets of different widths* are brought to the widest before a mix is taken
  out, and all have that width in the output.
* *More than 24 bits.* Only the predictor has a limit of 24 bits (8.5.4), and it stays.
* *Channel sets of different sampling frequencies.* Each comes out at the highest. One
  with half of it is joined with an empty upper band by the filter of the format. How a
  player should do it is not in the standard, so this is never called lossless. Ratios
  other than powers of two, and a mix between such sets, are rejected by name.
* *Interpolated sets* (`nFsInterpolate`) hold samples at the frequency after the
  interpolation (Table 8-5), and come out like that.
* *No speaker mask.* The channels come out in their order without a place. A residual
  to a core cannot be assigned then and is rejected. Lt/Rt and headphone sound is stereo.
* *Channels that are no loudspeaker feeds* become feeds with the coefficients of the
  stream, for 5.1 if it has them for several layouts.
* *Core arrangements with six to eight channels* (Table 5-4). Of two surround channels at
  a side the first is taken for the one beside the listener.
* *Termination frames* get silence for the samples that they lack (5.4.2, `SHORT`). The
  standard does not say how a partial subsubframe is coded, so its up to 224 samples
  are silent as well, and `Frame::dropped` says so.

Rejected by name, as the standard asks for it: core revisions above 7, X96 revisions
above 8 (the rest of the stream plays) and lossless syntax versions above 1. Its user
defined core arrangements are for a later definition, and XCH is one channel by
definition.

## Constants that are not printed

Some numbers are needed and not in the standard. The three large sets are in
`crates/oc-dts/src/measured.bin`:

| | Size | What the standard has |
|---|---|---|
| D.10.1, predictor coefficients | 4096 x 4 | shape, scale and the first value, then "due to its extensive size, this table is not included here" |
| D.10.2, high frequency vectors | 1024 x 32 | shape and scale |
| LFE interpolation behind a lossless residual | 512, symmetric | nothing; it does not say that this filter differs from D.8 |

They are measured from what other decoders output, without reading any decoder's
source or tables. All public samples but one need D.10.1 and D.10.2, and the filter
is needed wherever a lossless stream builds its LFE channel on a core. All six
published editions of the standard were checked for them.

`tests/dts_measure.py` does it. It writes core frames that isolate one number:

* D.10.2: a frame holds 31 vectors at a large scale, a silent frame follows. The
  synthesis filter is a known linear map, so its inverse gives the 32 samples.
* D.10.1: a loud sample ends one subframe, the next has only zeros with
  prediction. The first four predicted samples give the four coefficients. The next
  four must follow from them, which checks each entry.
* LFE filter: single impulses at 900 levels. Each output sample bounds a tap from
  above and below.

What shows that they are right:

* D.10 was measured from FFmpeg 9.1 and from libdca, separately. All 49,152 values
  are the same. The values land on integers: the farthest is 0.077 away for D.10.1
  and 0.00026 for D.10.2 (libdca: 0.014 and 0.0000026). The first value is the
  printed 9928.
* The LFE filter was measured from FFmpeg alone; no other decoder here has it. For
  every tap exactly one integer fits, in an interval 0.032 wide. 819,200 samples of
  other random streams, 4,734 of them clipped, came out without a difference.
* Without any decoder: the public lossless streams hold sweeps. A sample of a sweep
  follows from its neighbours up to the rounding of the source, and an error of the
  core stays in the output as noise. `tests/dts_smooth.py` measures that. With the
  printed filter D.8 the LFE channel has a median error of 27 steps, with the
  measured one 0.2.

Lossless audio above 48 kHz needs a few more. They were measured from FFmpeg alone,
and the public streams confirm each without it:

* *64 band filter bank, integer system.* C.3.6 leaves its scale open. The transform
  has a factor of the root of 1/2 and the window a gain of 512, with 24 bits for the
  largest constant. Pulses in single subbands show it: only in this scale are the
  results of the transform whole numbers. The sweeps at 96 kHz come out clean, with
  a median error of 0.3 steps at most; with the scale of the 32 band filter bank it
  is up to 10.
* *LFE channel at 96 kHz.* The weights between neighbouring samples are 2097471 and
  6291137 of 2^23, a quarter and three quarters but for 2.5 / 2^16. No other whole
  numbers fit. The sweeps have a median error of 0.2, and of 0.4 to 0.5 with exact
  quarters.
* *Two frequency bands*, below.

### Two frequency bands

Above 96 kHz a lossless stream has two bands. The standard says so and does not say
how they become one signal. `crates/oc-dts/src/bands.rs` does it with a pair of
orthogonal filters of 16 taps: four lifting steps that change the level by the root of
two, then eight rotations of three lifting steps, and between them a delay of the low
band by one sample. Each step has a constant in Q23 and is rounded. The structure and
the 20 constants come from a linear fit to FFmpeg's output, its factorisation, and the
pattern that each rounding leaves. 81,920 samples have no difference.

The proof needs no decoder. Every frame carries seven history values for each channel
(8.5.2.4), the state of the encoder's filter. The state that this decoder has reached
at that point is the same in 50 of 50 cases on the public streams. The test
`the_band_filter_has_the_state_of_the_encoder` repeats this:
`OC_DTS_SAMPLES=<directory> cargo test -p oc-dts --lib -- --ignored`.

The first frame of a stream takes its state from those values. For a channel that
contains a mix of others they belong to the mix, so there the state starts from zero,
and the frame does not count as lossless.

DTS Express (clause 9) is not written yet, so it is rejected. Most of its tables are
printed in 9.9. Not printed are the values behind the four-bit prediction coefficients
(9.6.3.5), the filter that interpolates its LFE channel (9.6.5.2) and the one for streams
with limited bandwidth (Table 9-7); these would have to be measured. Some of the printed
syntax contradicts itself.

## Where the text and the streams disagree

The streams decided each of these, by checksum, by exact segment lengths, by the
sweep test or, for XBR, by the reference output beside them:

* *Frequency bands (8.2.5).* The prose has two bands for one value of the flag above
  96 kHz and four for the other, the wrong way round. The syntax table is right: the
  checksums of the headers only fit then.
* *Rice parameters of 16-bit audio (Table 8-4)* have five bits in real streams, not
  four. The decoder takes the size with which every segment ends where it should.
* *Scale of the filter bank (C.3.6)* is not given. Only values from 0.5 to 1.8 parts
  in 10^8 below 128 times the root of 2 rebuild the lossless streams without noise;
  the single precision value is one of them.
* *Integer arithmetic of the core.* Not described, but lossless decoding needs it to
  the last bit. The transform is split as C.3.6 does, down to eight points, with
  rounding after each step; loud blocks are scaled by a quarter first.
* *Mixes inside lossless channels.* The inverse scale belongs to the core, not to the
  residual, and its sign does not count. A scaled core is limited to 24 bits only if
  no mix is taken out afterwards. Where a mix is itself inside a later mix, its gains
  carry the later scales as well: the inverse for the target, the scale for the source.
  For who listens to the mix the sign does count, and a frequency band only gets the
  scale if the mix is in that band, too.
* *Intensity factors (D.3)* are printed with six digits, too few for exact residuals.
  Those below 1 are multiples of 0.000064, and all of them are 10^((n - 64) / 40)
  rounded to that unit, which gives the missing digits. Nothing was measured for this.
* *LFE at 96 kHz.* Table 6-11 has a filter of five taps that lies half a sample off.
  Encoders double the rate along straight lines, about a quarter from each neighbour.
* *96 kHz lossless streams with an X96 core.* The residual is one to the core
  without X96.
* *XBR.* The sum of core and residual is not limited to 24 bits.

## How exact

The streams are the DTS samples of FFmpeg's FATE suite; `tests/dts.ps1` repeats the
comparison. Differences are in steps of 24 bits. The lossy streams are compared with
FFmpeg and, where there is one, with the reference output beside them; the lossless
ones with FFmpeg in its bit exact mode.

| Streams | Largest difference |
|---|---|
| Core, DTS-ES, 96/24, High Resolution | 4 |
| All nine `xll_*` files: 48, 96 and 192 kHz, 16 and 24 bits, 5.1 to 7.1, with and without a core | 0 |
| `master_audio_7.1_24bit`, 1172 frames | 0 in all but the first, where FFmpeg is silent |
| `dtsx_7.1.4_24bit`, channel bed | 0 in the second of its two frames; FFmpeg's first is not usable |

FFmpeg leaves out the first frames of the `xll_*` files, which are not compared.

Of the options, stereo has been compared:

| | Compared with | Largest difference |
|---|---|---|
| Coefficients of a core stream | the reference output of the suite, FFmpeg | 1.3, 1.5 |
| Coefficients of a lossless stream | FFmpeg | 1 |
| Stereo inside `xll_71_24_48_768_1` | FFmpeg | 0 |
| The same at 192 kHz, `xll_51_16_192_768_1` | FFmpeg | 3 steps of 16 bits, in the first ten samples of each frame: the state of the filter goes on from frame to frame here |
| The mix for 5.1 of twelve other files, then mixed by the usual gains | FFmpeg or the reference, mixed alike | 2.3, and half a step of the output for lossless ones |

No other decoder here applies dynamic range codes, dialogue levels or presentations:
FFmpeg has no option for them, and libdca 0.0.7 left the samples of a stream with codes
as they were. The tests check the gains against the tables of the standard.

## Open

* LFE at 128 times its rate in lossless streams. It decodes with the printed filter. The
  one for 64 times turned out to differ from the printed one, so this may, too. FFmpeg
  refuses such streams in the integer mode, and libdca has no lossless decoder, so there
  is nothing to measure.
* The upper two of four frequency bands, at 352.8 and 384 kHz. The standard does not say how
  four bands are joined, and frames have the filter state (8.5.2.4) for two filters, not
  for the three that pairs of pairs would need. FFmpeg refuses these streams.
* DTS Express, and the height channels and objects of DTS:X.

Lossless frames that depend on the first two have `Frame::lossless` false.

## Damaged input

A frame that breaks a rule is an error with a name; a damaged extension is left out
and reported in `Frame::dropped`. `ocaudio` writes silence for a unit that does not
decode and reports it. Eight units in a row with another sample rate, other channels or
another depth are a change of the format, and go to a file of their own; fewer are damage.
All sizes are bounded by the width of their fields or by the data, and the smoothing buffer by the size a stream may declare (240 kB).
The tests damage their own streams, and with `OC_DTS_SAMPLES` the public ones.

## Speed

One thread on an Apple M2, CPU seconds, lowest of 7 interleaved runs, whole
programs with their start. FFmpeg 9.1 ran with `-threads 1 -f null`. The streams are
the public ones repeated:

| | Audio | `oc-dts` | FFmpeg |
|---|---|---|---|
| Core 5.1, 755 kbit/s | 162 s | 0.29 | 0.63 |
| DTS-ES 6.1, 1.5 Mbit/s | 107 s | 0.25 | 0.50 |
| High Resolution 5.1 (XBR) | 38 s | 0.10 | 0.20 |
| 96/24 5.1 | 38 s | 0.15 | 0.32 |
| Master Audio 7.1, 24 bit | 125 s | 1.07 | 1.66 |
| Master Audio 7.1, 24 bit, 96 kHz | 32 s | 0.37 | 0.52 |
| Master Audio 5.1, 16 bit, 192 kHz | 32 s | 0.60 | 0.90 |

The decoder holds about 2 MB. `ocaudio` needs 3 to 5 MB for a Master Audio file of 63 MB,
raw, in WAVE, Matroska or MP4, where FFmpeg takes 16 MB. From MPEG-TS it has the whole file
in memory, about three times over (205 MB for 66 MB). There is no code for a certain processor:
loops of fixed size vectorise on each, with AVX2 where it is found. The output is the
same bit for bit on ARM64 and on x86_64 (under Rosetta); the speed on a real x86_64
processor is not known.
