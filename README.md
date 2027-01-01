<div align="center">

<img src="assets/banner.png" alt="Open-Codecs — Build. Encode. Decode. Openly." width="100%">

### Build. Encode. Decode. Openly.

Media codecs written from scratch in Rust — from the normative
specifications, with **zero runtime dependencies** and **bit-exact**
output proven against reference-oracle decoders.

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/Rust-1.75%2B-orange.svg)](https://www.rust-lang.org)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen.svg)
![Platform](https://img.shields.io/badge/platform-Windows-informational.svg)

[Codecs](#codecs-at-a-glance) · [Quick start](#quick-start) ·
[Full project details](docs/details.md) · [Roadmap](NEXT-STEPS.md) ·
[Brand & assets](assets/README.md)

</div>

---

## Why Open-Codecs?

- **From the spec, not from a port.** Every codec is implemented from its
  normative specification. FFmpeg, libde265, dav1d, libvpx and friends are
  used only as black-box oracles in `tests/` and `.tools/` — never linked,
  never translated.
- **Bit-exact is the gate.** A decoder ships when its output matches the
  oracle sample-for-sample across the corpus. Performance is measured only
  after correctness passes.
- **No silent wrong answers.** Unsupported features are rejected by name
  (see [known gaps](docs/details.md#known-gaps)) rather than decoded
  incorrectly.
- **Fast where it counts.** SIMD (AVX2, runtime-detected, scalar fallback)
  and parallel tile decoding are included where measurements beat the
  oracle — e.g. VP9 2×2-tile 720p decodes at 0.56 s vs FFmpeg's 0.66 s
  (30 frames, minimum wall time). Numbers with methodology live in the
  [design notes](docs/details.md#design-notes).

## Codecs at a glance

| Area | What | Crates |
|---|---|---|
| Video decode | **AV1** (profiles 0–2, intra/inter, tiles, film grain, 8/10/12-bit — bit-exact vs dav1d) | `oc-av1` |
| | **VP9** (profiles 0–3, intra/inter, tiles, segmentation, 8/10/12-bit — bit-exact vs FFmpeg/libvpx) | `oc-vp9` |
| | **VP8** (RFC 6386: keyframes/interframes, intra/inter, segmentation, altref/golden/last references, 1/2/4/8 token partitions, NEON, SSE2 and AVX2 kernels and frame threading — bit-exact vs FFmpeg/libvpx; faster than FFmpeg 9.1 and with less memory on three generated clips on an Apple M2, not yet compared on x86_64) | `oc-vp8` |
| | **HEVC / H.265** (intra/inter, tiles/WPP, PCM, separate planes, monochrome — bit-exact vs FFmpeg/libde265; tiled 1080p decodes in real time with parallel tiles) | `oc-hevc` |
| | **H.264 / AVC** (Baseline/Main/High, CAVLC + CABAC, I/P/B, intra 4x4/8x8/16x16, I_PCM, 8x8 transform, direct, weighted prediction, long-term refs, scaling matrices, 4:2:0 + monochrome 8-bit, NEON, SSE2 and AVX2 kernels and frame threading — bit-exact vs FFmpeg on all 101 decodable ITU-T conformance bitstreams (95 also vs the JM reference YUV); fewer cycles and less memory than FFmpeg 9.1 on an Apple M2, not yet compared on x86_64; interlaced fields/MBAFF, 4:2:2/4:4:4, high bit depth and lossless rejected by name, see `tests/avc.ps1` and `tests/avc_conformance.ps1`) | `oc-avc` |
| | **MJPEG / JPEG** (ITU-T T.81 baseline + extended sequential Huffman, 8-bit, every sampling factor 1–4, restart markers, shared and typical tables, interlaced frames; stills, `.mjpeg` streams, AVI, Matroska and MP4/MOV through `ocmjpegdecode`. Samples are the rounded T.81 A.3.3 sum: within one of FFmpeg and libjpeg-turbo on about 1% of samples, where their integer transforms differ from the sum — the specification fixes no finite inverse DCT, see the design notes. Faster than FFmpeg on 1080p on a Windows PC; on an Apple M2 faster with eight threads and slower with one) | `oc-mjpeg` |
| | **Apple ProRes** (frame/slice header parsing plus DC/AC coefficient reconstruction for 4:2:2/4:4:4 without alpha; bit-exact on solid content per profile, dense-content gaps remain — see `tests/prores.ps1` and `docs/details.md`) | `oc-prores` |
| | **VVC / H.266** (header-only so far: NAL framing, VPS/SPS/PPS + picture/slice header prefixes validated on JVET conformance streams incl. DMVR_B_4, 8b420_A_2, ALF_B_3, RAP_A_1 and IBC_E_1 (`max_sub_layers_minus1=0`); CABAC slice decoding not yet implemented — slices rejected by name, see `tests/vvc.ps1`) | `oc-vvc` |
| Video encode | **HEVC intra encoder** + MP4 (`hvc1`) muxer, bit-exact round-trip vs FFmpeg | `oc-hevc-enc`, `oc-mp4` |
| Surround audio decode | **DTS and DTS-HD** (core, DTS-ES, 96/24 and High Resolution within 4 steps of 24 bits of the reference; Master Audio exact on all public streams, up to 192 kHz; DTS:X as its channel bed; Express rejected by name — see [docs/dts.md](docs/dts.md), also for the constants the standard does not print; faster than FFmpeg on an Apple M2) | `oc-dts` |
| | **AC-3 and E-AC-3** (Dolby Digital and Dolby Digital Plus: all tools of the standard, up to eight programmes and 7.1 and height channels from dependent substreams, stereo mixes, dynamic range; Atmos as its channel bed; equal to CoreAudio or FFmpeg to f32 or 16-bit rounding where no noise is asked for, with the exceptions, and the tools that only our own test streams have, in [docs/ac3.md](docs/ac3.md); faster than FFmpeg and CoreAudio on an Apple M2) | `oc-ac3` |
| Still images | **HEIF/HEIC + AVIF**: `hvc1`, `av01`, `unci` (incl. `uncC` block packing and Brotli/zlib/deflate generic compression), `grid`, `iden`, auxiliary alpha, ICC colour management, `mini` (incl. HDR/gain-map), `msf1` image sequences | `oc-heif` |
| Audio decode | **AAC-LC** (ADTS/MPEG-4, bit-exact to f32 rounding) · **MPEG audio** (MPEG-1/2/2.5 Layer III bit-exact; Layer II bit-exact to f32 rounding; Layer I matches mp1float to f32 rounding; joint stereo decodes for both layers) · **Apple Lossless / ALAC** (16/20/24/32-bit, 1–8 channels, bit-exact to the original PCM and to CoreAudio; faster than CoreAudio and FFmpeg on an Apple M2) · **Vorbis I** (Ogg and Matroska `A_VORBIS`, correlation 1.0 to f32 rounding vs FFmpeg on 1–8 channels; also files from before Vorbis 1.0, with floor 0) · **WAVE** reader/writer, PCM from CAF | `oc-aac`, `oc-mp3`, `oc-alac`, `oc-vorbis`, `oc-wav` |
| | **Opus** (RFC 6716 and RFC 8251: SILK, CELT and hybrid, all frame sizes, concealment and in-band FEC, multistream with mapping families 0–3 and 255; all official test vectors pass; CELT equal to libopus and CoreAudio to f32 rounding, SILK with our own filter to 48 kHz; Ogg, MP4, Matroska/WebM, MPEG-TS and CAF; faster than FFmpeg, libopus and CoreAudio on an Apple M2, not yet compared on x86_64) | `oc-opus`, `oc-ogg` |
| | **FLAC** (all of RFC 9639: 4–32 bits, 1–8 channels; bit-exact to the original PCM and to FFmpeg, and MD5 of the samples checked; raw, Ogg, MP4, Matroska, CAF, WAVE and AVI; seeking; faster than CoreAudio and FFmpeg on an Apple M2, not yet compared on x86_64) | `oc-flac`, `oc-ogg` |
| Platform | Shared bitstream code, shared frame threading, shared media types, MP4 (also fragmented) + Matroska/WebM + AVI + MPEG-TS + CAF containers, codec registry (Media Foundation / DirectShow on Windows) | `oc-bitstream`, `oc-threads`, `oc-media`, `oc-mp4`, `oc-mkv`, `oc-avi`, `oc-ts`, `oc-caf`, `oc-inflate`, `oc-codecs`, `oc-mft`, `oc-dshow` |

Full status matrix, corpus description and per-codec notes:
[docs/details.md](docs/details.md#status).

## Quick start

```sh
# Build everything (Rust 1.75+; no external codec libraries required)
cargo build --release

# HEIF/HEIC/AVIF stills → PNG (RGBA when an alpha image is present)
./target/release/ocheic photo.heic photo.png

# HEIF image sequence (msf1) → numbered PNGs
./target/release/ocheic --sequence burst.heic frame.png

# AV1 stream → raw planar YUV
./target/release/ocav1decode stream.obu out.yuv

# HEVC still encoder (Annex B, or .mp4 by output suffix)
./target/release/ochevcenc frame.yuv out.265 --qp 32
```

Testing needs the reference tools and generated clips described in
[Testing](docs/details.md#testing) — populate `.tools/` first, then
`cargo test`.

## Documentation

- **[Project details](docs/details.md)** — hard rules, status, architecture,
  Windows integration (Media Foundation / DirectShow), testing procedure,
  design notes, known gaps and measured performance.
- **[Roadmap](NEXT-STEPS.md)** — what's done, what's next.
- **[Brand & assets](assets/README.md)** — logo, palette, banners and how to
  use them; also where to upload the GitHub social-preview image.

## License

Code is dual-licensed under **MIT OR Apache-2.0** — see
[LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

Brand assets under [`assets/`](assets/README.md) are licensed under
**CC BY 4.0** (see the assets README for attribution).
