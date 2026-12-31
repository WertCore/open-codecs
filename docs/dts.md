# DTS and DTS-HD

`oc-dts` is written from ETSI TS 102 114 V1.6.1. This page has what that text does
not say: what decodes, where the numbers that the standard leaves out come from,
where the standard contradicts itself or the streams, and what is still open.

## What decodes

| | State |
|---|---|
| Core | All channel arrangements of the standard up to five channels, LFE with both rates, prediction, vector coded high bands, intensity and sum/difference coding. All four stored forms: 16 and 14 bits a word in both byte orders |
| XCH, XXCH, X96, XBR | DTS-ES, 6.1 and 7.1, 96/24, DTS-HD High Resolution Audio; channels mixed into the core are taken out again |
| XLL | DTS-HD Master Audio with or without a core, several channel sets, 16 to 24 bits, coded low bits, smoothing buffer, embedded downmixes. Not exact for every stream, see [How exact](#how-exact) |
| Core only | `Options::core_only`, `ocaudio --core` |
| DTS:X | The channel bed. `Frame::beyond` says that there is more; the standard does not describe it |
| 176.4 and 192 kHz | Only the lower band, as audio of 88.2 or 96 kHz. `Frame::source_rate` has the real rate |

Dynamic range and downmix values are read; they are not applied.

Rejected by name: DTS Express (LBR), partial subsubframes, user defined core
arrangements and those above five channels, core revisions above 7, X96 revisions
above 8, XCH with more than one channel, and lossless streams with more than 24 bits
or 32 channels, with sets of different rates or widths, or without a speaker mask.
Of several audio assets or presentations the first one is decoded.

Lossy formats come out as `f32`. Lossless frames are integers of the depth of the
source, and `Frame::lossless` is true only where every step to them is settled (see
[Open](#open)).

## Constants that are not printed

Three sets of numbers are needed and not in the standard. All are in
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

DTS Express needs tables that are not printed either. They were not measured, so it
is rejected.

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
  no mix is taken out afterwards.
* *LFE at 96 kHz.* Table 6-11 has a filter of five taps that lies half a sample off.
  Encoders double the rate along straight lines, a quarter from each neighbour.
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
| Core, `dts_es`, 96/24, High Resolution | 4 |
| `xch_61_24_48_768` | 20.5 |
| `xll_51_24_48_768`, `xll_51_24_48_none`, `xll_71_24_48_768_0` | 0 |
| `master_audio_7.1_24bit`, 1172 frames | 0 in all but the first, where FFmpeg is silent |
| `dtsx_7.1.4_24bit`, channel bed | 0 in the second of its two frames; FFmpeg's first is not usable |
| `xll_71_24_48_768_1` | **1236** on L and R, 0 on the other six |
| `xll_xch_61_24_48_768` | **89** on the three surrounds, 0 on the others |
| `xll_71_24_96_768` | **60**; 0 on two channels |
| `xll_x96_51_24_96_1509` | **37** |
| `xll_51_16_192_768_0` and `_1` | not compared: only the lower band is decoded |

## Open

* L and R of `xll_71_24_48_768_1`, the one stream with a mix inside a mix. The sweep
  test says that our output is wrong there: the order in which the two gains round
  is not known.
* Intensity coding (D.3) prints its factors with six digits at most, too few for
  exact residuals. This is the likely reason for the differences in the XCH files.
* The core interpolated to 96 kHz differs in the last bits: the rounding inside the
  64 band filter bank is not known.
* The filter that joins frequency bands above 48 kHz is not in the standard.
* LFE at 128 times its rate in lossless streams: no sample.

Frames that depend on any of these have `Frame::lossless` false.

## Damaged input

A frame that breaks a rule is an error with a name; a damaged extension is left out
and reported in `Frame::dropped`. All sizes are bounded by the width of their fields
or by the data, and the smoothing buffer by the size a stream may declare (240 kB).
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

Our program reads the whole input first; its peak memory is the size of that and
about 2 MB. FFmpeg takes 16 MB in all. There is no code for a certain processor:
loops of fixed size vectorise on each, with AVX2 where it is found. The output is the
same bit for bit on ARM64 and on x86_64 (under Rosetta); the speed on a real x86_64
processor is not known.
