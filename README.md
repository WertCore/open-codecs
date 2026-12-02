# open-codecs

Media codecs implemented from scratch in Rust. No FFmpeg, no libde265, no
libavcodec — those appear only in `tests/` and `.tools/` as reference oracles
to prove our output is bit-exact.

## Status

| Area | State |
|---|---|
| HEVC / H.265 decoder | Working: Main and Main 10, 4:2:0, bit exact vs FFmpeg |
| MP4 / ISOBMFF demuxer | Working: progressive files, `hvcC` configuration |
| HEVC encoder | Not started |
| Other codecs (AV1, VP9, AAC) | Not started |

Decoded bit-exactness is verified against FFmpeg on a 7K Main 10 clip
(1,581,228,000 samples over 40 frames, zero differences) and across a
58-clip regression suite covering B-pyramids, wavefront processing, tiles
off, CTU sizes 16/32/64, weighted prediction, AMP, intra-only, lossless and
10-bit streams.

## Layout

```
crates/oc-hevc   HEVC decoder: CABAC, prediction, transforms, deblock, SAO
crates/oc-mp4    MP4/ISOBMFF demuxer
crates/oc-cli    ocodecode, ocprobe, ocpsdump, ocbitdump, ocyuvdiff
tests/           regression suite and clip generators (PowerShell)
```

## Building

```
cargo build --release
```

No dependencies. Safe Rust is the default; the only `unsafe` code is the
AVX2 pixel kernels in `oc-hevc`, each gated behind a runtime
`is_x86_feature_detected!` check and verified against its scalar reference by
a unit test. Non-x86_64 targets forbid `unsafe` outright.

## Using the decoder

```
ocdecode input.mp4 output.yuv --frames 120 --stats
ocprobe input.mp4                 # container and stream properties
ocpsdump input.mp4                # PPS syntax with bit positions
```

`--stats` reports per-picture stage timings and the entropy statistics:

```
bins 0.4 M per picture, 476 ns/bin, 2.1 M bins/s
per picture: parse 187 ms, deblock 61 ms, sao 35 ms, total 283 ms
```

`bins` is decoded CABAC bins (context-coded plus bypass). It is the honest
measure of entropy work: `parse` covers entropy decoding *and* all of
reconstruction, so `ns/bin` is only meaningful alongside the other stages.

## Testing

The suite needs two reference tools, which are not vendored:

* FFmpeg — used to decode the ground truth and to generate clips.
* libde265's `dec265` — a second oracle, useful when FFmpeg and we disagree.

Populate `.tools/` and generate the clips first, then run the suite:

```
powershell -ExecutionPolicy Bypass -File tests/bgen.ps1   # generate clips
powershell -ExecutionPolicy Bypass -File tests/regress.ps1
```

`regress.ps1` compares our output against `dec265` with `ocyuvdiff` and
requires zero differing samples. Clips are generated, not committed, so a
fresh clone must run `bgen.ps1` once.

## Design notes

**Performance is gated on bit-exactness.** Every optimization lands only
after `ocyuvdiff` reports zero differences, because a 1 LSB error compounds
through motion compensation and deblocking into visible drift.

Measured on the 7K Main 10 clip, per picture:

| stage | before | after |
|---|---|---|
| parse (entropy + reconstruction) | 478 ms | 187 ms |
| deblock | 84 ms | 61 ms |
| SAO | 58 ms | 35 ms |
| total | 621 ms | 283 ms |

The reconstruction stages, not CABAC, were the bottleneck: the clip codes
only ~0.4 M bins per picture, so entropy decoding costs about 2 ms. The
largest single win was the 32-point inverse transform (128 ms to 10 ms),
which was running 65,536 `i64` multiply-accumulates per block when an `i32`
accumulator provably suffices.

## Known gaps

Features that currently return `Unsupported` rather than decoding wrongly:

* tiles
* PCM sample coding
* scaling lists
* chroma formats other than 4:2:0 (4:2:2, 4:4:4)
* separate colour planes

Also missing: an encoder, threaded decoding, and a GPU backend. Parallelism
is the most valuable next step — deblocking and SAO are independent per
8-sample edge and per CTB respectively, so they parallelize well once the
entropy decode (inherently serial) produces a picture.

## Licence

MIT OR Apache-2.0
