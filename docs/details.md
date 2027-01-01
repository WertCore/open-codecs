# Open-Codecs — project details

← [Back to the README](../README.md)

This document holds the full project notes: hard rules, status matrix,
architecture, Windows integration, testing procedure, design notes, known
gaps and measured performance. The [README](../README.md) is the short tour;
everything here is the reference. Paths below are relative to the repository
root.

Media codecs implemented from scratch in Rust. No FFmpeg, no libde265, no
libavcodec — those appear only in `tests/` and `.tools/` as reference oracles
to prove our output is bit-exact.

## Hard rules (apply to every codec, no exceptions)

1. **Write our own implementation.** Never translate, port or copy FFmpeg,
   libavcodec, VLC/dav1d, libde265, x265 or any other codec's source into
   Rust. Do not transliterate their algorithms line by line. Read the
   normative specification (ISO/IEC, ITU-T, AOMedia, IETF RFC) and implement
   from it.
2. **Competitors are black boxes.** FFmpeg, VLC/dav1d, libde265, x265 and the
   corpus are oracles only: use them to generate ground truth, to compare
   output, and to measure performance. Never as a source to copy from, and
   never as a runtime dependency.
3. **Be more correct than the oracles.** Bit-exactness is the gate where a
   reference exists. If FFmpeg/libaom rejects or mis-decodes a file, ours must
   still decode it correctly rather than reproduce the failure.
4. **Be more performant than the oracles.** Every implementation must be
   measured against the relevant competitor (e.g. dav1d for AV1) and must be
   faster, with real numbers reported — not assumed. Optimize only after
   bit-exactness is established.
5. **No external codec libraries at runtime.** `.tools/`, `.scratch/oracles/`
   and `tests/` are oracles only; the shipped crates have no codec-library
   dependencies.

These rules are non-negotiable for all current and future codecs.

## Status

| Area | State |
|---|---|
| HEVC / H.265 decoder | Working: Main and Main 10, 4:2:0, 4:2:2 and 4:4:4, slices and dependent slice segments, WPP, tiles, SPS and PPS scaling lists, PCM, and the range extension tools except extended precision, up to 12 bits; bit exact vs FFmpeg on all 186 JCT-VC conformance streams of the FATE suite that FFmpeg decodes |
| H.264 / AVC decoder (`oc-avc`) | Baseline, Main and High profiles, progressive 4:2:0 and 4:0:0 at 8 bits: CAVLC and CABAC; I, P and B slices with every partition and sub-partition; intra 4x4/8x8/16x16 and I_PCM; 4x4 and 8x8 transforms with scaling matrices; spatial and temporal direct; explicit, implicit and default weighted prediction; multiple slices, constrained intra, list modification, MMCO, long-term references and gaps in `frame_num`; POC types 0, 1 and 2; frame pictures of field-capable sequences; cropping; deblocking. Bit-exact on every accepted stream: all 101 decodable ITU-T H.264.1 conformance bitstreams match FFmpeg (`tests/avc_conformance.ps1`), 95 of them also the JM reference YUV shipped with them (93 through the script's `-jm` option, two monochrome streams compared in luma by hand); `tests/avc.ps1` adds 40 libx264 and hand-built clips (including two SPS switches), a damaged stream that must be reported and 5 named rejections; eight VideoToolbox-encoded streams match too; `cargo test -p oc-avc` pins 13 committed clips by hash, single- and frame-threaded. Field pictures, MBAFF, 4:2:2/4:4:4, bit depth != 8, lossless transform bypass, FMO/ASO, SP/SI, data partitioning, redundant pictures and SVC/MVC are rejected by name (the other 94 conformance bitstreams). NEON/SSE2 kernels and frame threading; needs fewer cycles and less memory than FFmpeg 9.1 on an Apple M2, x86_64 not compared: see Design notes and Known gaps. Wired into the codec registry (`occodecs`) and `ocavcdecode` (Annex B and MP4 `avc1`) |
| MP4 / ISOBMFF demuxer | Working: progressive and fragmented files (`moof`), compressed movie headers of QuickTime (`cmov`), files that were cut off, `hvcC` configuration, and audio tracks (`mp4a`/`.mp3`, `esds` → `AudioSpecificConfig`, `stsc`/`stsz`/`stco`, AAC priming offset, `alac` with QuickTime's sound entries, edit lists); `oc_mp4::read` leaves the samples in the file; single-track `hvc1` muxer (`oc_mp4::mux`) used by the encoder |
| Matroska/WebM demuxer (`oc-mkv`) | Working: EBML header/Info (TimestampScale)/Tracks anywhere in the segment, multiple Segments, clusters with SimpleBlock/BlockGroup and Xiph/fixed-size/EBML lacing (per-lace timestamps, Discardable flag), BlockGroup DiscardPadding (signed), CRC-32 verification of info and tracks, Cues index, frames and `CodecPrivate` that were packed with zlib or had their first bytes stripped (`ContentEncodings`), elements of unknown size, files that were cut off or damaged (up to the last whole block, and on at the next cluster), path-based `OwnedMovie::open_file`, `IndexedMovie` that leaves the samples in the file, and a minimal muxer (`oc_mkv::mux`); wired into `ocdecode` (HEVC), `ocvp9decode`, `ocvp8decode` (V_VP8), `ocav1decode`, `ocaudio` (AAC/MP3/Vorbis/ALAC) and `ocprobe` — decodes bit-identically to FFmpeg on generated MKVs (`tests/mkv.ps1`); mutation-tested against corrupted inputs |
| MPEG-TS demuxer (`oc-ts`) | Working: dependency-free 188-byte transport packets, also in the 192-byte form of M2TS, PAT/PMT (including PMT before PAT), PES reassembly, adaptation fields (discontinuity, random access, PCR/OPCR, splicing, private data, extension), 33-bit PTS/DTS and 27 MHz PCR unwrapping, multiple programs, registration descriptors and bitstream classification for private-data AVC/HEVC/VP9/AV1, named errors for scrambling, continuity loss and truncation; wired into `ocdecode` (HEVC), `ocavcdecode`, `ocvp9decode`, `ocav1decode`, `ocaudio` (AAC/MP3/DTS/AC-3) and `ocprobe`, and `oc_codecs::for_mpegts` for the video registry; bit-exact video against FFmpeg and aligned audio matching within 1e-4 on generated TS files (`tests/ts.ps1`); 204-byte Reed-Solomon framing rejected by name |
| AVI demuxer (`oc-avi`) | Working: dependency-free RIFF/AVI `hdrl` (`avih`, `strl`/`strh`/`strf`, optional `strn`, OpenDML `dmlh`), `movi` chunks including `LIST 'rec '` groups and odd-byte padding, `idx1` offset and keyframe resolution (checking the `movi` fourcc, data and list bases with a sequential fallback), video FOURCC and audio WAVEFORMATEX/extensible codec mapping, video/audio extradata, and per-stream nanosecond timestamps from `dwScale`/`dwRate` (fixed-size audio accumulates sample bytes). Wired into `ocdecode` (HEVC), `ocavcdecode`, `ocvp8decode`, `ocvp9decode`, `ocav1decode`, `ocaudio` (AAC/MP3/MPEG audio/PCM/float) and `ocprobe`, and into `oc_codecs::for_avi_codec`/`for_avi_track`; bit-exact video and sample-identical audio against FFmpeg on generated AVIs (`tests/avi.ps1`). RF64, OpenDML `AVIX` segments and `indx`/`ix##` extended indexes are rejected by name |
| Native player (`ocplay`) | Working: Windows, decodes and displays without FFmpeg or Media Foundation |
| Codec registry (`oc-media`, `oc-codecs`) | Working: platform-neutral `Codec`/`Decoder` traits and the list of shipped codecs; integrations and installers iterate it |
| Media Foundation transform (`oc_mft.dll`) | Working: codec-agnostic `IMFTransform`, registered machine-wide by an elevated `install.ps1 -MediaFoundation`; verified bit exact through the transform and the MF source reader |
| DirectShow filter (`oc_dshow.dll`) | Working: codec-agnostic, one class id per registry entry, bit exact on the 63 clip suite; per-user registration, no admin |
| HEVC encoder | In progress: `oc-hevc-enc` (`ochevcenc`) — parameter sets, CABAC, MPM mode decision and coded residuals with TU splitting (32→16→8); **inter prediction** (`SequenceEncoder` I-B-B-P GOP: fractional-pel ME with QPEL/EPEL interpolation, merge/skip, AMVP/MVD with POC-scaled B-slice candidates, bi-predictive B slices, per-CU SAD mode decision) with Annex B or MP4 output (single-track `hvc1` muxer in `oc-mp4` with signed ctts for reordering); streams decode bit-identically in FFmpeg, libde265 and our decoder (47 dB PSNR at QP20 all-intra; `tests/enc.ps1` 15/15 incl. the 7-frame GOP, 20-frame POC wrap, QP0/QP51, a weighted fade sequence, and a libx265 weightp/weightb stream (flagged luma+chroma weights) decoded differing-0). **Weighted prediction** (per-slice luma gain/offset LSQ fit, denom 0..=7, P single-list and B symmetric both-lists tables, chroma defaults; identity fallback) is implemented; CU partitioning beyond 2Nx2N is next |
| DTS decoder (`oc-dts`) | Core, DTS-ES, XXCH, 96/24 and DTS-HD High Resolution to `f32`, within 4 steps of 24 bits of the reference output on the public samples. DTS-HD Master Audio to integers: 0 differing samples on all public streams, at 48, 96 and 192 kHz. DTS:X decodes as its channel bed. DTS Express is rejected by name. On request with the dynamic range control and dialogue level of the stream, as stereo, as one of several audio assets, or as a mix of them; stereo agrees with the reference output and FFmpeg, and the others follow the standard with no other decoder to compare. From raw streams, `.dtshd`, WAVE, Matroska, MP4, AVI, MPEG-TS, M2TS and MPEG program streams. Some constants are measured because the standard does not print them; see [DTS and DTS-HD](dts.md) |
| AC-3 decoder (`oc-ac3`) | AC-3 and E-AC-3 to `f32` with all tools: coupling, hybrid transform, spectral extension, enhanced coupling, transient pre-noise, dependent substreams. Without noise all public AC-3 streams are within 2.5e-5 of CoreAudio. Delta bit allocation, phase flags, enhanced coupling, height channels and a few more are confirmed only by streams written for it, and half sample rates of E-AC-3 by nothing. Dolby Atmos decodes as its channel bed. From raw streams, WAVE (IEC 61937), MP4, QuickTime, Matroska, AVI, MPEG-TS, M2TS and MPEG program streams; see [AC-3 and E-AC-3](ac3.md) |
| AAC-LC decoder (`oc-aac`) | Working: AAC-LC, ADTS and `AudioSpecificConfig`, 1024/128-sample frames, PNS/TNS/M-S/intensity stereo, short windows, 5.1/7.1 channel ordering; matches FFmpeg to f32 rounding |
| Vorbis I decoder (`oc-vorbis`) | Working: dependency-free Vorbis I from the specification: Ogg framing (RFC 3533) with page CRC-32 and `continued`-flag validation, packet reassembly across pages and chained streams, identification/comment/setup headers, Huffman codebooks (VQ lattice and explicit vectors), floor 0 and floor 1 curve synthesis, residue formats 0/1/2 (interleaved and partitioned), channel coupling and inverse coupling, FFT-factored inverse MDCT with Vorbis windows and mixed-block overlap-add (faster than FFmpeg's decoder on a 30 s stereo file: 0.20 s vs 0.72 s), granule-position tail trimming, and Matroska `A_VORBIS` packed headers (`parse_packed_headers`). Bit-exact to f32 rounding vs FFmpeg's libvorbis oracle (correlation 1.000000, max diff ≤ 3.6e-7) on mono, stereo and 3.0/quad/5.0/5.1/6.1/7.1, 8-48 kHz, quality 0-9, silence, clicks, sweeps and noise (`tests/vorbis.ps1`, plus `ocvorbisdecode`, `ocaudio` and `ocprobe`). `oc_vorbis::decode_ogg` and `ocvorbisdecode` reject multiplexed Ogg streams and chained streams with different parameters by name; `ocaudio` plays them. Channel order is converted from Vorbis stream order to WAVE order (§4.3.9) on output |
| MJPEG / JPEG decoder (`oc-mjpeg`) | Working: dependency-free ITU-T T.81 baseline (SOF0) and extended sequential (SOF1) DCT with Huffman coding at 8 bits: every sampling factor 1 to 4 for one to three components (4:2:0, 4:2:2, 4:4:4, 4:4:0, 4:1:1 and the rest), interleaved and non-interleaved scans, restart markers (D.2), tables stated once per stream or, as in AVI files, not at all (T.81 K.3), JFIF/AVI1/Adobe segments; the two fields of an interlaced sample woven into one picture; damaged frames as far as they can be decoded, with resynchronisation at restart markers (D.2); planar output in the coded sampling with no upsampling. The inverse DCT is the rounded sum of A.3.3 with exact ties (see the design notes), so no sample is further than one from FFmpeg or libjpeg-turbo on 4:2:0, 4:2:2, 4:4:4, even and odd sizes, Annex K and optimal Huffman tables, q2 to q31 (`tests/mjpeg.ps1`), and `examples/mjpeg_exact` proves every sample is the written sum. Wired into `oc-codecs` (`mjpeg` feature, Media Foundation and DirectShow forward it), `ocmjpegdecode` (stills, `.mjpeg` streams, AVI `MJPG`, Matroska `V_MJPEG`, MP4/MOV `jpeg`, `mjpa` or `mp4v` with object type 0x6C) and `ocprobe`. Progressive, lossless, differential and arithmetic processes, 12-bit samples, four-component and RGB frames, DNL height and JPEG-LS are rejected by name |
| MP3 decoder (`oc-mp3`) | Working: MPEG-1/2/2.5 Layer III, bit exact vs FFmpeg. Header, side info, scalefactors, Huffman with the bit reservoir, requantisation, M/S and intensity stereo, reordering, alias reduction, long/short IMDCT, polyphase synthesis, and LAME gapless trimming. Also decodes Layer I (384 samples/frame, 4-bit allocation, 6-bit scalefactors) and Layer II (1152 samples/frame at all rates, allocation tables B.2a-d and MPEG-2, scfsi scalefactors, grouped 3/5/9-level codes, 36 slots): Layer II is bit-exact to f32 rounding on the corpus MP2 stream (correlation 1.000000, max diff 7.45e-7 vs FFmpeg's float decoder); Layer I plain stereo decodes and matches FFmpeg's mp1float on the ISO Layer I test vector (mp1-sample.mp1, 32 kHz stereo): correlation 1.000000, max diff 3.27e-5 (float32 rounding); Joint stereo (intensity stereo above bound) is decoded for both layers: Layer I matches mp1float on the ISO test vector (correlation 1.000000, 48 frames); Layer II matches mp2float on a synthetic joint-stereo stream (correlation 1.000000, max diff 2.3e-5). |
| Apple Lossless decoder (`oc-alac`) | Working: 16, 20, 24 and 32 bits, 1 to 8 channels, up to 4096 samples in a packet, every header that CoreAudio plays, to exact integers. Equal to the PCM that went into the encoders of CoreAudio and FFmpeg, and to CoreAudio's decoder; NEON and AVX2 for predictors of up to 8 coefficients. From MP4, QuickTime, Matroska and CAF files. See [Apple Lossless](#apple-lossless) |
| FLAC decoder (`oc-flac`) | Working: everything in RFC 9639: 4 to 32 bits, 1 to 8 channels, blocks of any size, all subframes, stereo modes and residual codings, all metadata blocks, both checksums and the MD5 of the samples; and what older files have: sample numbers without the bit that says so, predictors that shift to the left, Ogg without a mapping. Resynchronisation after damage, seeking with a seek table or by search; NEON and AVX2. From FLAC files and Ogg, MP4, Matroska, CAF, WAVE and AVI. See [FLAC](#flac) |
| Opus decoder (`oc-opus`) | Working: everything in RFC 6716 with RFC 8251, in our own structure: SILK, CELT and hybrid, 2.5 to 120 ms, changes of mode with and without redundancy, DTX, concealment, in-band FEC, one or two output channels. Identification headers of RFC 7845 and RFC 8486 with up to 255 channels, pre-skip, output gain and end trimming. The 12 official vectors pass with both reference outputs, and with the right final range for every packet. See [Opus](#opus) |
| Ogg reader (`oc-ogg`) | Working: RFC 3533 packet by packet from any source: pages with CRC-32, packets over pages, several logical streams after or between each other, the next good page after damage. It holds one page and the packets that are not complete, with a limit. `seek` finds the page before a position. FLAC, Opus and Vorbis use it |
| CAF reader (`oc-caf`) | Working: `desc`, `kuki`, `chan` (every layout tag of Core Audio, bitmaps and descriptions), `pakt` (with priming and remainder frames) and `data`, also of unknown size or cut off; other chunks are skipped. `ocaudio` decodes Apple Lossless and PCM from it |
| WAVE reader/writer (`oc-wav`) | Working: PCM 8/16/24/32-bit, IEEE float 32/64-bit, `WAVE_FORMAT_EXTENSIBLE`; canonical 16-bit writer, and integer PCM of 1 to 32 bits without a detour through floats |
| HEIF/HEIC still images and sequences (`oc-heif`) | Working: `hvc1`/`hev1`, `av01` (AVIF) and `unci` (uncompressed, incl. `uncC` block packing and Brotli/zlib/deflate generic compression) items, `grid`, `iden` derived images, auxiliary alpha images, compact `mini` (Annex O, incl. HDR metadata and gain-map signalling), `msf1` image sequences, ICC matrix/TRC colour management, `clap`/`irot`/`imir`; RGB/RGBA output to PNG/PPM/raw, built on `oc-hevc`/`oc-av1`; no external codec libraries |
| Android HEIC viewer (`android/`) | Scaffold: framework-Activity app (`org.opencodecs.heicviewer`) that opens `.heic`/`.heif` via VIEW/SEND/SAF and displays `oc-heif` pixels from a hand-rolled zero-dependency JNI bridge (`oc-heic-jni`, workspace-excluded); Rust core host-tested and Android-target type-checked, APK build requires the Android SDK/NDK (see `android/README.md`) and is not yet done |
| AV1 decoder (`oc-av1`) | Working: profiles 0–2, 4:2:0/4:2:2/4:4:4/mono, 8/10/12-bit, intra and inter (compound, wedge, interintra, intra block copy, global/warped motion, OBMC), tiles, loop filter/CDEF/loop restoration/film grain, superres, scaled references and segmentation; frame headers with separate tile groups; for scalable streams, the highest spatial layer of operating point 0. Bit exact vs FFmpeg (dav1d) on 54/54 libaom test vectors, which also match libaom's own checksums, and on 124 clips from libaom and SVT-AV1 covering the above (`tests/av1_conformance.ps1` for the vectors, `crates/oc-av1/tests/decode.rs` for committed clips). No panic in 148,000 mutated streams with overflow checks on, each with the same pictures and errors at one thread and at three. Not supported: large scale tile decoding, choosing another operating point, and frames over 2^26 samples. Slower than dav1d on one thread, level with it or faster on some clips with eight; see [Speed of the AV1 decoder](#speed-of-the-av1-decoder). Wired into the codec registry (`occodecs`, DirectShow/MFT) and `ocav1decode` (`.obu`, MP4 `av01` and MKV) |
| VP9 decoder (`oc-vp9`) | Working: profiles 0–3, 4:2:0/4:2:2/4:4:4/4:4:0, 8/10/12-bit, intra and inter (single/compound reference, NEWMV/NEARESTMV/ZEROMV modes, switchable interpolation filters), tiles, segmentation (validated on libvpx cyclic-refresh streams and spliced conforming streams), loop filter, superframes; bit exact vs FFmpeg/libvpx across the corpus including 720p, panic-free on 300 mutation trials. Wired into the codec registry (`occodecs`, DirectShow/MFT) and `ocvp9decode` (IVF and MP4 `vp09`). With AVX2 MC/loop-filter/output packing and parallel tile decoding over shared frame buffers it decodes the 2x2-tile 720p test stream faster than FFmpeg (0.56 s vs 0.66 s minimum wall time, 30 frames); the single-tile 720p stream remains ~2.4x slower than FFmpeg |
| VP8 decoder (`oc-vp8`) | Working: RFC 6386 8-bit 4:2:0 keyframes and interframes, intra/inter prediction, segmentation, altref/golden/last reference refresh and copy, 1/2/4/8 token partitions, loop filter; bit exact vs FFmpeg/libvpx in `tests/vp8.ps1` (solid keyframe, inter motion, odd and larger sizes, 2-pass libvpx altref with hidden packets compared on shown frames, segmentation with 2/4/8 partitions, golden-refresh-heavy stream, and a hand-built `vp08` MP4 via `tests/vp8_mp4_gen.py`) and through MKV `V_VP8` in `tests/mkv.ps1`. Wired into the codec registry (`occodecs`, DirectShow/MFT) and `ocvp8decode` (IVF, MP4 `vp08`, MKV `V_VP8`). Reserved bitstream versions 4–7, experimental bitstreams and frames over 2^26 samples are rejected by name; damaged keyframes/interframes with missing references report errors rather than concealing. NEON, SSE2 and AVX2 kernels, and several frames at a time with threads; see [its speed](#speed-of-the-vp8-decoder) |
| Apple ProRes decoder (`oc-prores`) | Working for 4:2:2/4:4:4 without alpha: frame header (dimensions, 4:2:2/4:4:4 chroma — 10-bit by definition for those codes, no depth byte exists — aspect ratio, colour description, alpha channel type, embedded quantisation matrices, version word and matrix-selection byte resolved by oracle mutation probing) and slice-size table parsing/validation (including the slice-resolution byte), plus DC/AC coefficient reconstruction (signed Exp-Golomb DC prediction with magnitude-categorised diff orders, prev-coefficient-indexed AC level tables with previous-run-length-selected Exp-Golomb run orders, empirical scan-order table, greedy power-of-two slice tiling, dequantisation by slice quantiser and embedded matrices, exact integer inverse DCT (fused dequant input with quantiser mapping, per-format constants and rounding stages) with profile-dependent output saturation). Bit-exact (zero differing samples) on solid-colour oracle streams for Proxy/LT/Standard/HQ 4:2:2 and 4444/4444XQ 4:4:4 at all tested sizes including odd geometries, on all 63 single-coefficient 4:2:2 basis patterns, and on dense clips (`tests/prores.ps1` 24/24, including named rejections for alpha and no-matrix headers and colour-byte regressions). Remaining gaps: alpha planes, profile-default matrices (`headerSize=20` / byte 27 selecting defaults), slice resolutions beyond height 1, interlaced frames and frame versions > 1 are rejected by name; dense encoder streams are bit-exact (differing-0 on dense probe subsets, 27264/27264 and 31808/31808 samples). Not in the codec registry (`oc-media` frames have no alpha plane); `ocproresdecode` (MOV via `oc-mp4`, or raw concatenated frames) drives the crate directly and writes raw planar little-endian `u16` YUV (FFmpeg `yuv422p10le`/`yuv444p10le` layout) |

The HEVC decoder is checked against the JCT-VC conformance streams mirrored in
FFmpeg's FATE suite (`tests/hevc_conformance.ps1`): 186 of 188 decode to the
same bytes as FFmpeg, and FFmpeg gives no pictures for the other two. Ours
decodes both: `EXT_A_ericsson_3`, and `TSUNEQBD_A_MAIN10_Technicolor_2`, whose
luma has 10 bits and chroma 9. Their pictures match the MD5s in the streams,
which the script checks with `ocdecode --verify`. 124 of the 188 carry an MD5
of every picture, which allows a second check that does not involve another
decoder: all of those pictures match. It does not check their order, which
only the comparison with FFmpeg does. The MD5s cover whole coded pictures, not
only what is to be displayed; `RAP_B_Bossen_1` has pictures where the two
differ.
That run was made with an equivalent script at one thread and at several, on an
aarch64 build and on an x86_64 one under Rosetta; the PowerShell script has not
been run yet. The x86_64 build gives the same bytes with and without AVX2, which
Rosetta offers to programs started with `ROSETTA_ADVERTISE_AVX=1`. On a Windows
machine with AVX2, 63 MP4 clips, of 8 and 10 bits and of all chroma formats, match FFmpeg
with 1 and 8 threads.

Speed of the HEVC decoder next to FFmpeg 9.1 on an Apple M2. Lower is better.
FFmpeg writes to its null output, and ours hands over its frames without
converting them (`decode_frame`):

| Clip | Frames, size | CPU cycles, 1 thread | Time, 1 thread | CPU cycles, 8 threads | Time, 8 threads |
|---|---|---|---|---|---|
| 1080p, x265 CRF 25 | 360, 8.9 MB | 5.17 G / 5.46 G | 1.52 s / 1.60 s | 7.37 G / 7.44 G | 0.47 s / 0.52 s |
| 1080p, x265 CRF 36 | 720, 2.0 MB | 5.18 G / 5.88 G | 1.65 s / 1.76 s | 8.27 G / 8.74 G | 0.62 s / 0.70 s |
| 1080p, x265 at 30 Mbit/s | 240, 30.3 MB | 4.64 G / 6.29 G | 1.45 s / 1.88 s | 5.51 G / 7.22 G | 0.34 s / 0.50 s |
| 1080p, intra only | 240, 14.5 MB | 6.05 G / 6.45 G | 1.89 s / 1.97 s | 7.45 G / 7.84 G | 0.46 s / 0.55 s |
| 1080p, Main 10 | 360, 5.3 MB | 5.37 G / 17.18 G | 1.58 s / 5.05 s | 8.29 G / 21.61 G | 0.60 s / 1.53 s |
| 720p, x265 CRF 28 | 1080, 3.2 MB | 4.23 G / 4.47 G | 1.27 s / 1.34 s | 6.43 G / 6.28 G | 0.59 s / 0.64 s |
| `AMP_D_Hisilicon`, 1080p | 400, 2.9 MB | 4.84 G / 5.27 G | 1.52 s / 1.70 s | 7.08 G / 7.08 G | 0.46 s / 0.55 s |
| `PICSIZE_A_Bossen_1`, 1056x8440 | 40, 1.7 MB | 2.69 G / 2.74 G | 0.79 s / 0.80 s | 3.02 G / 3.00 G | 0.48 s / 0.54 s |

Each cell has ours first and FFmpeg second. Peak memory:

| Clip | 1 thread, ours / FFmpeg | 8 threads, ours / FFmpeg |
|---|---|---|
| 1080p, 8 bits | 23 MB / 38 to 42 MB | 50 to 56 MB / 81 to 92 MB |
| 1080p, intra only | 6 MB / 17 MB | 43 MB / 63 MB |
| 1080p, Main 10 | 42 MB / 61 MB | 99 MB / 135 MB |
| 720p | 12 MB / 19 MB | 28 MB / 44 MB |
| `PICSIZE_A_Bossen_1` | 98 MB / 152 MB | 261 MB / 352 MB |

The numbers are the lowest of 5 runs with one thread and of 12 with eight,
taking turns with FFmpeg. Each clip is a shorter one repeated, so that starting
the program counts for little. Other programs were running, most of all during
the runs with eight threads, so differences of 2 % either way mean nothing
there. With eight threads the 720p clip takes 2 % more cycles than FFmpeg, and
two others are even.

`decode_nal` returns pictures with 16 bits per sample whatever the depth of the
stream. With one thread that costs 2 to 10 % more cycles and up to 26 MB more
memory. Three of the clips are then level with FFmpeg and the others still ahead.

All this was measured on aarch64. On x86_64 with AVX2 there is only one
measurement, on Windows: 60 frames of a 1080p clip through `ocdecode` took
1.34 s with one thread and 0.71 s with eight, and FFmpeg took 1.65 s and 1.33 s.

Decoded bit-exactness is also verified against FFmpeg on a 7K Main 10 clip
(1,581,228,000 samples over 40 frames, zero differences), against libde265 on
a 2x2 tiled 1280x720 stream (2,763,531 samples over 4 frames, zero
differences), and across a 63-clip regression suite covering B-pyramids, 4:2:2
and 4:4:4 chroma, wavefront processing, tiles off, CTU sizes 16/32/64,
weighted-flag streams (corpus tables are default-only; flagged
luma/chroma weight derivation is verified against libx265 streams in
`tests/enc.ps1`), AMP, intra-only, lossless, and 8- and 10-bit streams.

MP3 is bit exact against FFmpeg on a synthetic matrix covering mono and stereo
at 32/64/128/192 kbps (zero differing samples over 1,156 frames) and on the
real-world corpus streams, which decode to 120-125 dB SNR, i.e. float32
rounding only.  Two corpus files are damaged on purpose and are decoded with
the same resynchronisation a player would use.  One long stream is bit exact in
16,829 of its 16,835 frames; the other six each carry four `part2_3_length`
values claiming roughly 12,000 bits from a frame that holds about 7,100, which
FFmpeg repairs with its own `overread` rewind.  The standard does not define
that repair, so those six frames are decoded from the bits that are actually
present.  The file still correlates at 1.000000 and 0.01% of its 38.8M samples
move, so it is held to a bounded error rather than bit exactness.

The decoder writes the LAME delay and padding when a stream records them, so
`ocmp3decode` can emit exactly the samples the encoder was given, matching what
FFmpeg and a player do by default.  The 529-sample synthesis filterbank delay
is added on top of the encoder delay on the way in and subtracted from the
padding on the way out, which is why both halves of the tag are carried
through.

## Media corpus

`tests/fetch_corpus.ps1` downloads a public corpus from FFmpeg's FATE sample
archive and libheif's test data into the gitignored `.scratch/corpus`, and
writes `MANIFEST.tsv` with the source URL and SHA-256 of every file.  Current
contents: 93 HEIC/HEIF, 5 AAC/MP4, 2 WAV and 13 real MP3 streams.

`tests/corpus.ps1` runs every decoder over that corpus with FFmpeg as a
blackbox oracle.  Latest run: **pass=38 reject=90 fail=0** — AAC 14/14 bit
exact, MP4 audio 2/2 sample-identical to FFmpeg's own decode of the same
container (3 files, 1 rejected as HE-AAC), WAV 6/6 bit exact, and of the 13 MP3
streams, 10 are bit exact, 1 is MPEG Layer II and now decodes (bit-exact to f32
rounding), 1 corrupt-bitstream stream meets the bounded-error check above, and
2 are damaged on purpose and decode only up to the point where their frame
chain breaks.  Most of the HEIC
files are intentionally malformed conformance samples and are cleanly
rejected.

## Speed of the VP8 decoder

Time from the start of the program to its end, on an Apple M2, of 180 generated
frames (a test pattern that turns, with noise) encoded with libvpx. Before is the
decoder that worked on one sample at a time.

| Clip | 1 thread: seconds, before / now / FFmpeg / libvpx | Peak memory | 8 threads: seconds, now / FFmpeg | Peak memory |
|---|---|---|---|---|
| 640x360, 0.8 Mbit/s | 0.76 / 0.063 / 0.095 / 0.109 | 9 / 4 / 18 / 19 MB | 0.023 / 0.049 | 7 / 21 MB |
| 1280x720, 2 Mbit/s | 2.39 / 0.174 / 0.219 / 0.248 | 23 / 8 / 22 / 25 MB | 0.051 / 0.078 | 20 / 33 MB |
| 1920x1080, 4 Mbit/s | 4.73 / 0.342 / 0.408 / 0.467 | 51 / 14 / 29 / 38 MB | 0.092 / 0.123 | 41 / 52 MB |

FFmpeg is 9.1 with its own decoder and with libvpx, without output. Each figure is
the lowest of 9 runs with one thread and 15 with eight, taken in turns. FFmpeg
takes longer to start. Without that, as measured by decoding one frame, it needs
about 5 % more cycles than we do on one thread. Nothing was compared on an
x86_64 processor: there the kernels were only checked for their output, under
Rosetta.

* A frame is decoded in one pass. Each macroblock is predicted in place, its
  residual added, and the loop filter follows once its row is complete. Intra
  prediction needs the row above as it was before the filter, so its last line
  is kept.
* The kernels (`inter`, `intra`, `transform`, `loopfilter`) are written once over
  the vector operations in `simd`, which has them for NEON, SSE2, AVX2 and plain
  arrays. The unit tests compare them with the formulas of RFC 6386.
* Coefficients whose inverse DCT could leave 16 bits, which no 8-bit picture
  has, take a slower way in 32 bits.
* Reading tokens takes 35 to 50 % of the time, the loop filter about 25 %.
* A frame depends on earlier ones only through its header, the samples and the
  segment map. All errors show in the headers, which are read in order, so
  they are the same with any number of threads.

### Rules that VP8 streams seldom need

These are in RFC 6386:

* A key frame may say that its samples need no clamping (9.2). They are clamped
  anyway, which then changes nothing. Colour space 1 is reserved and rejected.
* A segment changes the quantiser index of the frame to another index, which is
  kept in 0 to 127 (9.6, 14.1). The deltas for the six factors come after that,
  and their results are kept in the range, too.
* A loop filter delta that is not updated stays as it is (9.4).
* Dequantised coefficients and the results of each transform pass are stored in
  16 bits (14.1, 14.3, 14.4), sums within a pass are not.

The RFC does not settle these. We do what libvpx does, as the decoder of the
format's owner, going by what it makes of small streams written for the purpose:

* If golden and altref are both copied in a frame, altref is first. So if each is
  to be copied from the other, golden keeps its frame.
* The segment map stays until the next key frame, also over interframes without
  segments. A key frame that does not update it sets it to zero.
* The context for the first token of a block counts the blocks above and to the
  left that have any token. The RFC asks for a coefficient that is not zero, and
  takes it that every block with tokens has one.

Of 4,000 random streams libvpx 1.17 decodes 26 differently,
all in ways that we do not follow. In 19 (version 3, where chroma has whole-sample
vectors) a macroblock is predicted from 18 or 19 luma samples before the frame, and
libvpx gives chroma samples that are not in the reference picture, mostly 0. In the
other 7 something in a transform leaves 16 bits: on this processor libvpx also
adds up within a pass in 16 bits, and we follow the RFC.

## Layout

```
crates/oc-bitstream shared by the codecs: NAL framing, emulation prevention, bit I/O
crates/oc-threads shared by the codecs: worker threads, progress of a picture
crates/oc-hevc   HEVC decoder: CABAC, prediction, transforms, deblock, SAO
crates/oc-mp4    MP4/ISOBMFF demuxer
crates/oc-avi    RIFF/AVI demuxer: hdrl/movi, stream headers, idx1 index
crates/oc-ts     MPEG-TS demuxer: PAT/PMT, PES, adaptation fields, PCR/PTS
crates/oc-dts    DTS and DTS-HD decoder: core, extensions, lossless
crates/oc-ac3    AC-3 and E-AC-3 decoder: bit allocation, hybrid transform, extension
crates/oc-aac    AAC-LC decoder: Huffman, scalefactors, TNS, PNS, stereo tools
crates/oc-mp3    MPEG audio (MPEG-1/2/2.5 Layers I, II, III) decoder
crates/oc-alac   Apple Lossless decoder: cookie, adaptive Rice code, predictor
crates/oc-caf    Core Audio Format reader
crates/oc-flac   FLAC decoder: frames, metadata, resynchronisation and seeking
crates/oc-vorbis Vorbis I decoder: codebooks, floor 1, residue, MDCT
crates/oc-opus   Opus decoder: range decoder, SILK, CELT, headers of containers
crates/oc-ogg    Ogg reader: packets of any codec, one by one, and seeking
crates/oc-mjpeg  Motion JPEG decoder: T.81 baseline and extended sequential, 8-bit
crates/oc-wav    RIFF/WAVE reader and PCM writer
crates/oc-heif   HEIF/HEIC still-image reader (hvc1/grid) with PNG/PPM output
crates/oc-media platform-neutral types: Frame/Plane, CodecInfo, Config, Codec, Decoder
crates/oc-codecs codec registry: adapters implementing oc-media::Codec, and ALL
crates/oc-mft Media Foundation decoder transform (oc_mft.dll)
crates/oc-dshow DirectShow decoder filter (oc_dshow.dll)
crates/oc-fuzz   what the fuzz examples of the codecs share
crates/oc-cli    ocdecode, ocprobe, ocpsdump, ocbitdump, ocyuvdiff, ocplay,
                 ocannexb (MP4 to Annex-B), ocslpatch (scaling lists),
                 ocaudio (AAC/MP3/Vorbis/Opus/ALAC/DTS/AC-3/FLAC/MP4/MKV/AVI/TS/VOB/WAV to WAV/raw),
                 ocheic (HEIC to PNG/PPM), ocmp3decode, ocvorbisdecode (Ogg Vorbis),
                 ocmjpegdecode (JPEG stills, MJPEG streams, AVI/MKV/MP4)
tests/           regression suite and clip generators (PowerShell)
install.ps1 per-user install; registers every codec the registry reports
uninstall.ps1    removes every registry key and file the install created
```

## Speed of the AV1 decoder

`oc-av1` next to dav1d 1.5.5 on an Apple M2, with the lowest of nine runs each,
taken in turns. Other programs were busy at the time (load 4 to 5 on eight
cores), so the CPU cycles are more telling than seconds would be; lower is
better. Clips are from SVT-AV1, 60 or 90 frames.

| Clip | 1 thread: cycles, ours / dav1d | Peak memory | 8 threads: seconds, ours / dav1d | Cycles | Peak memory |
|---|---|---|---|---|---|
| 1080p, 4.5 MB | 1.89 G / 1.75 G | 35 / 34 MB | 0.17 / 0.20 | 2.04 G / 2.01 G | 68 / 74 MB |
| 1080p, 5.4 MB | 1.56 G / 1.46 G | 35 / 34 MB | 0.12 / 0.18 | 1.76 G / 1.59 G | 74 / 72 MB |
| 1080p, 0.26 MB | 0.54 G / 0.45 G | 35 / 33 MB | 0.05 / 0.05 | 0.67 G / 0.60 G | 67 / 73 MB |
| 1080p, 10-bit | 1.30 G / 1.23 G | 63 / 62 MB | 0.11 / 0.12 | 1.47 G / 1.46 G | 108 / 129 MB |
| 1080p, film grain | 1.45 G / 1.25 G | 38 / 37 MB | 0.12 / 0.13 | 1.58 G / 1.53 G | 78 / 76 MB |
| 1080p, 8 tiles | 1.11 G / 0.99 G | 35 / 33 MB | 0.07 / 0.06 | 1.38 G / 1.36 G | 68 / 76 MB |
| 1080p, screen content | 0.90 G / 0.79 G | 34 / 33 MB | 0.07 / 0.10 | 1.04 G / 0.95 G | 69 / 77 MB |
| 720p, 0.43 MB | 0.51 G / 0.43 G | 18 / 17 MB | 0.05 / 0.05 | 0.58 G / 0.57 G | 35 / 38 MB |

So on one thread it takes 1.06 to 1.20 times the cycles of dav1d, most at low
bitrates. With eight threads it takes 1.01 to 1.12 times the cycles, no longer
on any clip but the one with eight tiles, and less memory on six of the eight.
`Decoder::with_threads` decodes several frames at a time, and so does the codec
registry.
The AVX2 builds of the kernels are compiled from the same source as the others.
On a Windows machine with AVX2, all 54 libaom test vectors match FFmpeg with 1,
3 and 8 threads. The only measurement there is of 60 frames at 1080p, through
`ocav1decode` when it still used one thread: 0.79 s, and dav1d 1.68 s with one
thread and 1.39 s with eight. Its cycles have not been compared.

At high bitrates, 39% of the time goes to coefficients. Each symbol needs the
range that the one before it left. On this CPU that takes about 20 cycles per
symbol in the decoder and 14 in the best hand-written sequence that was tried,
and none of these made real streams faster: selecting without branches in
assembly, refilling the window without a branch, keeping the last CDF in a
register, and a loop that takes 7% off all instructions of the decoder.

What makes the difference to a direct reading of the specification:

* A frame is parsed into compact records first, and reconstructed from those.
  Frames that wait for its CDFs can start as soon as it is parsed. Pictures
  are filtered in place a few rows behind, and other threads predict from the
  finished rows, as in overlapped wavefronts
  ([Chi et al.](https://www.academia.edu/89147079/Improving_the_parallelization_efficiency_of_HEVC_decoding)).
* Kernels check the bounds of a whole block once. Checks for each vector took
  as long as some of the filters, and kept the compiler from inlining them.
* A compound block is averaged straight into the picture. If both references
  are at whole samples, that is one instruction for sixteen samples.
* Pictures get their memory once they are parsed, which with eight threads
  saves that of several pictures.
* 8-bit samples are stored as bytes, and filters, transforms and predictions
  compute in 16 bits wherever the ranges allow it. CDEF was designed for that
  ([Midtskogen and Valin](https://arxiv.org/abs/1602.05975)).
* The symbol decoder keeps a 64-bit window
  ([Giesen](https://fgiesen.wordpress.com/2018/02/19/reading-bits-in-far-too-many-ways-part-1/)),
  and reads and writes small CDFs as one word, because a load that overlaps
  two recent stores stalls
  ([Ertl](https://www.complang.tuwien.ac.at/anton/stwlf/)).

## Building

```
cargo build --release
```

No dependencies. Safe Rust is the default. In `oc-hevc`, `unsafe` code is
limited to three places. Vector instructions (NEON and SSE2, and the same
kernels compiled again for AVX2 behind a runtime check) are compared with the
definitions in the standard by unit tests. Motion compensation checks the
bounds of a block once instead of at every load. `frame.rs` lets one thread
read the rows of a picture that another has finished.
In `oc-av1`, it is limited to vector instructions (NEON and SSE2, and AVX2
behind a runtime check), whose kernels unit tests compare with the definitions
in the specification, to the views of `view.rs`, whose accesses are unchecked
after one check of the whole rectangle and are all verified in builds with
debug assertions, and to `picture.rs` and `grid.rs`, through which threads share
the parts of a frame that are finished.
In `oc-avc`, it is limited to vector instructions (NEON, SSE2 and AVX2 behind a
runtime check), whose kernels unit tests compare with the equations of the
standard and whose callers check the memory they touch, to calls of functions
compiled for AVX2, to the few conditional moves of a CABAC bin on x86_64, and
to `shared.rs`, which splits a frame between its writer and its readers.

## Architecture

The codec engines are pure Rust and know nothing about Windows:

```
crates/oc-bitstream bit-level mechanism used by more than one codec
crates/oc-threads frame threading used by more than one codec
crates/oc-hevc, crates/oc-mp4, crates/oc-ts pure decoders/demuxers, no platform code
crates/oc-media the contract: Frame, Plane, Config, Codec, Decoder
                and CodecInfo (stable uid, FOURCCs, extensions)
crates/oc-codecs adapters implementing oc-media::Codec, and ALL
crates/oc-mft Media Foundation transform: same registry, IMFTransform
crates/oc-dshow DirectShow integration: walks oc_codecs::all()
install.ps1 shell registration: walks `occodecs --json`
```

Dependencies point one way: shared crates, then codecs, then containers and
the registry. A codec crate never depends on another codec. Code moves into a
shared crate when two codecs need exactly the same behaviour, and only the
mechanism moves: NAL unit types, contexts, code tables and filters stay with
the codec whose specification defines them. HEVC, VVC, the HEVC encoder and
the MP4 demuxer use `oc-bitstream`, and so does `oc-alac` for its headers; `oc-avc`,
`oc-av1`, `oc-vp8`, `oc-vp9` and the other audio codecs still carry their own bit
readers.

HEVC, H.264, AV1 and VP8 decode several pictures at once with `oc-threads`, which has
the two parts of that which do not depend on the codec. `Workers` are threads
that take pictures in decoding order and keep their buffers; one is started only
when a picture has no free thread, so a still image does not pay for eight.
`Progress` counts the final rows of a picture and lets other pictures wait for
them; a picture that fails releases them with an error. It has no `unsafe` code.
How a picture is stored, and which of its rows are final, stays with the codec.
`oc-vp9` and `oc-vvc` still decode on one thread. To use these parts, a
decoder has to parse headers apart from the rest of a picture, and to publish
rows as its filters finish them.

An application gets the threads through the registry: `Codec::create` uses one
per core up to eight, `Codec::create_with_threads` as many as it is told. With
more than one, the same pictures come a few units later, and so do the errors.
With one, `decode` does all the work before it returns. A `Frame` does not copy
the samples; it refers to those of the decoder, which are bytes for eight bits.

NV12 from 8-bit 4:2:0, and P010 from 10-bit 4:2:0, have the same bytes as from
FFmpeg. Where samples have to be converted the two can differ by 1 or 2: NV12
from 10 bits is rounded here and cut off there, and 8-bit 4:2:2 and 4:4:4 are
averaged and scaled to P010 in another way.

Time from a file to frames that a renderer takes (NV12, or P010 for 10 bits), on
an Apple M2 with 8 threads. Before is one thread for HEVC and AV1, and for all
three a copy in 16 bits that was packed sample by sample:

| Clip | Before | Now | FFmpeg 9.1 | Peak memory, now / FFmpeg |
|---|---|---|---|---|
| HEVC 1080p, 90 frames | 0.68 s | 0.13 s | 0.18 s | 60 / 97 MB |
| AV1 1080p, 60 frames | 0.94 s | 0.19 s | 0.36 s | 86 / 86 MB |
| AV1 1080p, 10-bit, 60 frames | 0.92 s | 0.18 s | 0.26 s | 137 / 151 MB |
| H.264 1080p, 18 MB | 2.27 s | 0.76 s | 0.87 s | 82 / 95 MB |
| H.264 1080p, 4.3 MB | 3.54 s | 0.76 s | 0.82 s | 67 / 96 MB |

Each is the lowest of 5 runs, taken in turns on a machine that was busy with
other work, so small differences mean nothing. FFmpeg decodes AV1 with dav1d
here. The time includes starting the program, which counts for more in the
short clips and takes FFmpeg longer.

To link only what a program needs, there are two routes. Name the codec
(`oc_codecs::hevc::HEVC`, or `oc-hevc` itself), as the single-codec tools do.
Or, for anything that walks the registry, choose its contents with features,
one per codec and all on by default:

```
oc-codecs = { path = "...", default-features = false, features = ["hevc"] }
cargo build --release -p oc-mft --no-default-features --features hevc
```

`oc-heif` has an `av1` feature for AVIF items; without it, it links only
`oc-hevc`. `crates/oc-codecs/tests/isolation.rs` asks cargo for the dependency
tree of each such build and fails if another codec appears in it.

Adding a codec is one adapter plus one line: write the decoder crate, add a
module under `crates/oc-codecs/src` that implements `oc_media::Codec` (choose a
stable uid, the FOURCCs it accepts and the extensions it claims), give it a
feature, append it to `ALL`, and run the tests. The DirectShow filter derives its class id from the
uid and its input subtypes from the FOURCC list, and `install.ps1` creates the
shell associations from the extension list, so neither the filter nor the
installer needs editing for a new codec.

## Native playback, no conversion

`ocplay` is a real player: it parses the MP4, hands the HEVC samples to our
own decoder and blits the frames to a Win32 window with GDI. Nothing is
transcoded, remuxed or handed to another codec implementation — the pixels
on screen come from `oc-hevc`.

```
ocplay video.mp4                  # play in a window
ocplay video.mp4 --frames 300     # stop after 300 frames
```

### Making Windows open the files directly

`install.ps1` builds the workspace, copies the binaries to
`%LOCALAPPDATA%\open-codecs\bin` and asks the codec registry what to register:
`occodecs --json` lists every codec with its id, name, extensions and
DirectShow class id. For each codec the script creates a per-user ProgID
(`open-codecs.<id>`), an *Open with* entry for each extension and a
`Capabilities\FileAssociations` entry, so the codecs appear in **Settings >
Default apps** and in the Explorer *Open with* menu. It then runs
`regsvr32 /s oc_dshow.dll`, whose `DllRegisterServer` walks the same registry
and writes the DirectShow class ids.

```
powershell -ExecutionPolicy Bypass -File install.ps1
powershell -ExecutionPolicy Bypass -File install.ps1 -MediaFoundation # also install the MF transform
powershell -ExecutionPolicy Bypass -File install.ps1 -OpenDefaultApps   # jump to Settings
powershell -ExecutionPolicy Bypass -File uninstall.ps1
```

One honest caveat: since Windows 10, a file's default handler lives in
`HKCU\...\FileExts\<ext>\UserChoice`, which is protected by a per-user hash.
No installer can take that association silently, on purpose. What the script
does is register the application properly so Windows offers it; picking it
for `.mp4` is one click in **Default apps**. Opening a single file via
Explorer's *Open with ▸ open-codecs* works immediately.

### HEVC inside other players (DirectShow)

`crates/oc-dshow` builds `oc_dshow.dll`, a DirectShow decoder filter, so Windows
Media Player, MPC-HC, Zoom Player, PotPlayer and any other graph based player
can render HEVC through our decoder instead of Microsoft's. It is a real
filter: compressed samples arrive on its input pin, `oc-hevc` decodes them, and
NV12 or P010 frames leave its output pin.

```
cargo build --release -p oc-dshow
regsvr32 /s target\release\oc_dshow.dll      # register for the current user
regsvr32 /s /u target\release\oc_dshow.dll   # and to remove it
```

The class is written under `HKCU\Software\Classes`, so no elevation is needed
and the filter is visible to every player that asks COM for it. The filter
mapper database lives under `HKLM` and does need an administrator; an elevated
`regsvr32` additionally lists the filter in each player's *Insert filters*
dialog and lets Intelligent Connect pick it automatically.

`crates/oc-dshow/tests/pipeline.rs` drives the filter the way a player does: a
stub upstream pin delivers MP4 samples to the input pin, a sink pin implements
`IPin` and `IMemInputPin`, and every delivered frame is compared with a direct
`oc-hevc` decode. All 63 regression clips pass bit exact, for both Annex B and
`hvcC` style extradata and for 8 bit NV12 and 10 bit P010 output.

The filter synthesises its timestamps from `AvgTimePerFrame`, which matches
constant frame rate files; variable frame rate timestamps are a known gap.

### HEVC inside Media Foundation applications

`crates/oc-mft` builds `oc_mft.dll`, a Media Foundation decoder transform
(`IMFTransform`) around the same decoder core. Like the DirectShow filter it
never names a codec: `DllGetClassObject` and `DllRegisterServer` walk
`oc_codecs::all()`, derive each class id from the codec uid and take the input
subtypes from the FOURCC list (`MFVideoFormat_HEVC`, `MFVideoFormat_HEVC_ES`
and any custom FOURCC). It accepts length-prefixed (`hvcC`) and Annex B
samples, emits NV12 or P010, and synthesises timestamps from the frame rate
when the samples carry none.

Media Foundation enumerates video decoders from
`HKLM\Software\Classes\MediaFoundation\Transforms`; the same keys under
`HKCU` are not enumerated, so registration needs an administrator:

```
powershell -ExecutionPolicy Bypass -File install.ps1 -MediaFoundation # self-elevates
regsvr32 /s "%ProgramFiles%\open-codecs\bin\oc_mft.dll" # or manually, elevated
regsvr32 /s /u "%ProgramFiles%\open-codecs\bin\oc_mft.dll"
```

The elevated install copies `oc_mft.dll` into
`%ProgramFiles%\open-codecs\bin` and registers that copy. The DLL must not
stay under `%LOCALAPPDATA%`: the modern Media Player runs in an AppContainer,
which cannot traverse a user profile, so the registered path was unloadable
even though the registry entry was correct. Program Files grants
`ALL APPLICATION PACKAGES` read/traverse, and the installer adds explicit
ACEs for both `S-1-15-2-1` and `S-1-15-2-2`. It also unregisters an older
user-profile copy before registering the machine-wide one, so the player
never sees two entries for the same transform.

The transform is registered with `MFTRegister` in the
`MFT_CATEGORY_VIDEO_DECODER` category, so Media Player, Films & TV, Photos
and any application that enumerates Media Foundation decoders can use it.
`crates/oc-mft/tests/transform.rs` drives the transform through COM and
compares every frame with a direct decode;
`crates/oc-mft/tests/source_reader.rs` registers it for the current process
with `MFTRegisterLocal`, then lets the real Media Foundation source reader
demux and decode an MP4 through it. Both pass bit exact on all 63 clips.

Known gaps: the transform is a synchronous software decoder (no D3D11 manager
or DXVA), it advertises NV12 and P010 only, and its timestamps are
constant-rate. Applications that require a hardware decoder will still
reject it.

Windows 11's packaged Media Player needs two registrations to accept a
stream. WinRT `CodecQuery` classifies a stream by the exact compressed
subtype of the container's sample entry; MP4 sample entries are lowercase
(`hvc1`/`hev1`), so `oc-codecs` lists both cases for every codec (HEVC
registers `HEVC`, `H265`, `HVC1`, `HEV1`, `hevc`, `h265`, `hvc1`, `hev1`).
Decoding then goes through `MFTEnumEx` with
`MFT_ENUM_FLAG_SORTANDFILTER` from the AppContainer, which only sees Store
decoders and transforms listed under
`HKLM\Software\Classes\MediaFoundation\Transforms\Preferred`. A custom
`MFTRegister` entry alone is invisible there: the failing player query
returned `count=0` for HEVC and offered the Store HEVC pack even though the
transform was registered and trusted; adding `Preferred` values for the HEVC
subtypes made the player load `oc_mft.dll` and play the file.

`DllRegisterServer` therefore adds a `Preferred` entry for every subtype of
a codec marked `preferred` in its `CodecInfo` when the subtype has no entry
yet (existing system choices such as the inbox H.264 decoder are kept), and
`DllUnregisterServer` removes only values that point at our class id.
The AVC decoder (no interlaced support) and
the VVC intra preview are not marked preferred so they never displace a working system or Store decoder.


## Using the decoder

```
ocdecode input.mp4 output.yuv --frames 120 --stats
ocdecode input.265 output.yuv --verify      # compare with the MD5s in the stream
ocprobe input.mp4                 # container and stream properties
ocpsdump input.mp4                # PPS syntax with bit positions
```

`--stats` reports per-picture stage timings and the entropy statistics:

```
bins 0.5 M per picture, 368 ns/bin, 2.7 M bins/s
per picture: parse 201 ms, deblock 21 ms, sao 36 ms, total 259 ms
```

`bins` is decoded CABAC bins (context-coded plus bypass). It is the honest
measure of entropy work: `parse` covers entropy decoding *and* all of
reconstruction, so `ns/bin` is only meaningful alongside the other stages.

## Audio and still images

`ocaudio` decodes AAC and MPEG audio of Layers I to III (raw, MP4, Matroska, AVI,
MPEG-TS), Vorbis (Ogg, Matroska), Opus (Ogg, MP4, Matroska, MPEG-TS, CAF), FLAC and
DTS (see below), Apple Lossless (MP4, QuickTime, Matroska, CAF)
and PCM in WAVE, AVI and CAF files, and `ocheic` decodes HEIF/HEIC stills. All are
dependency-free and use the same decoder crates the registry and the native player use.

Every codec is read, decoded and written packet by packet, so the memory does not grow
with the audio but for the list of packets, and no container is loaded whole. AVI files
can have several parts (OpenDML), and a transport stream may be cut off, or have lost
packets or its tables: what is there is played, and the rest is reported.

MPEG audio has no list and no length, so `ocaudio` looks through it once before it
decodes. Then it knows how long the sound is without the delay and padding of the encoder,
and that the file is MPEG audio at all: any two bytes can look like the start of a frame.
A frame whose data was in frames that are missing is silence of its length. MP4 files play
from where their edit list says.

Streams that follow each other in an Ogg file are one output, other streams between their
pages are left out. A WAVE file has one format, so if a later stream has other channels or
another rate, its sound goes to `name.part2.wav` and so on, up to 100 files. So does what
comes after a change in the middle of a stream, as recordings have it: of FLAC, MPEG audio,
AAC with ADTS headers and DTS, and of AC-3 if the sample rate changes (other channels are
mixed for those of the track). Where packets have no check sum, eight in a row have to say
the same, and fewer are damage. These names were not asked for, so a file that has one already is never overwritten: that is an error
which says to remove or rename it. Where pages of an Ogg file are missing, up to two
seconds of sound (Opus) or silence (Vorbis) take their place, so that what follows stays
where it was.

A packet that cannot be decoded becomes silence of its length, and of a file that was cut
off the packets that are there are decoded. Both are reported. The exit code is 0 if
everything was there and decoded, 3 if there is a file but something was missing or
damaged, 1 after an error, and 2 for wrong arguments. If a track has packets and no
sound comes out of them, that is an error, and so it is for pictures in the video tools.

All tools open the output for the first thing that was decoded, so a run that decodes
nothing makes no file and leaves an older one as it was. If an error comes later, what
was decoded before remains, as a WAVE or AVI file with the right length; the message says
so and the exit code is 1. An output that is the input is refused.

```
ocaudio input.aac output.wav          # 16-bit PCM WAVE
ocaudio input.aac output.f32 --raw    # interleaved little-endian f32
ocaudio input.dts output.wav          # DTS: 16 bits, or the depth of a Master Audio stream
ocaudio input.dts output.wav --core   # only the core
ocaudio input.dts output.wav --downmix stereo --drc line
ocaudio input.dts output.wav --programme 1      # another audio asset, as ocprobe lists them
ocaudio input.dts output.wav --presentation 1   # assets that belong together, mixed
ocaudio input.ac3 output.wav          # AC-3 and E-AC-3, all channels
ocaudio input.ac3 output.wav --downmix stereo --drc heavy
ocaudio input.m4a output.f32 --raw    # MP4 audio, our own demuxer
ocaudio input.ogg output.f32 --raw    # Ogg/Vorbis (or Matroska A_VORBIS)
ocaudio input.opus output.wav         # Opus, always at 48 kHz
ocaudio input.opus output.wav --r128 track   # as loud as its R128 tag says (or album)
ocaudio input.wav output.wav          # container/transcode check
ocaudio lossless.m4a output.wav       # ALAC: WAVE of the same bit depth, every sample exact
ocaudio input.flac output.wav         # FLAC, the same; says whether the MD5 of the file is right
ocaudio input.flac output.wav --start 90 --length 2.5   # a part, in seconds
ocvorbisdecode input.ogg output.f32 --raw   # Ogg/Vorbis only, raw f32
ocheic  input.heic output.png         # PNG (default), or .ppm / .rgb
```

Reading audio out of MP4 means parsing the container rather than being handed
an ADTS header, so `ocaudio` takes the `AudioSpecificConfig` from the track's
`esds` descriptor and feeds the samples `stsc`/`stsz`/`stco` describe. It cuts the
track to its edit list, or if there is none
subtracts the composition offset an encoder declares on its first sample,
which is the AAC priming run; without that the output carries a silent
1024-sample lead-in and runs one frame longer than a player's.

`oc-dts` has a page of its own, [DTS and DTS-HD](dts.md): formats, the options of
`ocaudio` for it, exactness, speed and the constants that the standard does not print. `ocaudio` takes DTS from raw
streams, `.dtshd`, WAVE (also when the header calls it PCM), Matroska, MP4 and
MPEG-TS files, and names what a stream has beyond the output: a higher sampling
frequency, or DTS:X. An access unit that loses its lossless part to damage is silence
as well, not the sound of the core.

`oc-ac3` has one as well, [AC-3 and E-AC-3](ac3.md), with the options of `ocaudio` for
it. It takes AC-3 and DTS also from AVI files, from transport streams that were cut off
or have lost their tables, and from the program streams of DVDs.

`oc-vorbis` is a from-scratch Vorbis I decoder. It reads Ogg pages
(RFC 3533) and verifies each page's CRC-32 and `continued` flag, reassembles
packets across pages, decodes chained streams (`oc_vorbis::decode_ogg` and
`ocvorbisdecode` reject those with different stream parameters by name; `ocaudio` writes
another file for them), and parses the Matroska `A_VORBIS` packed
headers. Huffman codebooks (scalar and VQ), floor 1 curve synthesis, residue
formats 0/1/2, channel coupling, inverse MDCT with the Vorbis window and
mixed-block overlap-add follow the Vorbis I specification; the trailing
samples past the final granule position are trimmed as a player does. The
inverse MDCT evaluates the specification's cosine kernel through a cached
radix-2 FFT (one O(n log n) transform per channel per block, twiddle tables
and scratch buffers reused), and measures faster than FFmpeg's decoder on a
30 s stereo 44.1 kHz file (0.20 s vs 0.72 s, release build). Output channels
are permuted from Vorbis stream order to WAVE order (`§4.3.9`) for 1–8
channels (3.0, quad, 5.0, 5.1, 6.1 and 7.1 all checked against FFmpeg).
Floor 0 (line spectral pairs) and codebooks with explicit vectors (lookup
type 2), which encoders wrote before Vorbis 1.0, decode as well, and a codebook
without used entries is an error only if a packet reads from it. The files of
FATE and the official test files of Xiph were compared with FFmpeg, whole or up to
where they are cut. The largest difference is 6e-5 with floor 0, which is the rounding
of `f32` in the others, and 4e-7 without. Three of the files have lookup type 2, which
FFmpeg does not know, and CoreAudio does not open them either.

For what no file here has, streams were made with any valid setup (1 to 8 channels, all
block sizes, both floors, all residues, up to 4 coupling steps and submaps) and random
bits in the packets. Each was made twice, with lookup type 1 and with the same vectors
as type 2: ours has the same output for both, and CoreAudio has it for the first. It
differs in three cases that no encoder writes, where we follow the text: partitions of
residue 2 that do not start at the first channel, a residue 0 that ends within a
partition, and a residue without any books.

FFmpeg's own Vorbis encoder writes coupled channels whose magnitude is zero with the
angle for a positive one. By section 4.3.5 zero is not positive, and that is how
we, CoreAudio and FFmpeg's decoder in C read it. FFmpeg's code for ARM takes zero as
positive, so there the same file sounds closer to its source: 22 dB against 14 dB in the
second channel of a test with a sine beside noise. Compare with `-cpuflags 0` on ARM.

Multiplexed Ogg serials play in `ocaudio` and are rejected by name in
`ocvorbisdecode`; `tests/vorbis.ps1` checks
mono, stereo and every defined channel layout, 8–48 kHz, quality 0–9,
silence, clicks, sweeps and noise against FFmpeg (correlation 1.000000, max
diff ≤ 3.6e-7), plus `ocvorbisdecode` WAVE output (16-bit PCM and
`--float`), Matroska `A_VORBIS` (discarding `DiscardPadding`, keeping
`CodecDelay` as the Vorbis seek pre-roll) and `ocprobe` parsing.

`oc-aac` covers AAC-LC only. It rejects SBR/parametric stereo, coupling
channels, 960-frame AAC and the Main/LTP/SSR object types by name rather than
decoding them incorrectly. Output channel order follows the WAVE mask
(`FL, FR, FC, LFE, BL, BR, ...`) for the standard 1.0–7.1 layouts.

### Opus

`oc-opus` is written from the text of RFC 6716, RFC 8251, RFC 7845 and RFC 8486, and the
mapping to MPEG-TS from the draft TS 0.1.3 of Xiph and ETSI. RFC 6716 is unusual: where its
text and the C source in its appendix differ, the source counts, and some tables and
rules are only there. Those were looked up in the appendix as it is in the RFC (SHA-1
`86a92722…`), and written down here; no later source of libopus was used.

| Looked up in the appendix | Why |
|---|---|
| `celt/quant_bands.c`: the models of the coarse energy, the three prediction coefficients that are not in the text, the means of the bands, what is read when less than 15 bits are left, the limit of -9 before predicting | 4.3.2.1 names the tables and does not print them |
| `celt/laplace.c`: the smallest chance of a value and how the decay is rounded | 4.3.2.1 only names the distribution |
| `celt/rate.c`, `rate.h`: when a band is skipped, how the bits are shared between fine energy and shape, what goes on to the next band | 4.3.3 stops before these steps |
| `celt/static_modes_float.h`: `cache_caps50` | 4.3.3 says to use this table |
| `celt/cwrs.c`, `rate.h`: the cost of a codebook is rounded up from 16 bits, and which numbers of pulses a band can have | 4.3.4.1 only says that some are allowed |
| `celt/bands.c`: how many steps the angle of a split has and its three distributions, the integer cosine and logarithm, how bits are shared between the halves, two channels with two bins, where a band without pulses takes its sound from and when, the noise, the amount for anti-collapse, how mid and side are joined | 4.3.4.3 to 4.3.5 describe what this is for |
| `celt/vq.c`: when the rotation is left out | 4.3.4.3 |
| `celt/celt.c`: the conditions under which each flag is there, the last steps of the energies, the time at which the post-filter changes, what a frame in silence leaves behind | table 56 has only the order |
| `silk/decode_core.c`, `Inlines.h`, `LPC_analysis_filter.c`: the integer formats and the rounding of the synthesis | 4.2.7.9 gives it in floating point and says it need not be exact; exact output was the aim |
| `silk/stereo_MS_to_LR.c`: the rounding of the weights and sums | 4.2.8, the same |
| `silk/dec_API.c`, `decoder_set_fs.c`: what is reset when the rate or the channels change | 4.5.2 names only the change of mode |
| `src/opus_decoder.c`: which layer is reset when, and the silent frame after hybrid | 4.5 has it in figures |
| `src/opus_compare.c`: the criterion for the test vectors | section 6 names the tool only |

The text and RFC 8251 decide where they give a rule. The filter from the rate of SILK to
48 kHz was not looked up, as 4.2.9 leaves it to the decoder and gives the delay: ours is
an elliptic half-band filter and a short interpolation with just that delay. Concealment
is our own too: sound with a period goes on with it, other sound becomes noise with the
last energies, and both fade out.

What it was checked against, all with the same packets:

| | Result |
|---|---|
| Official vectors (RFC 8251), both reference outputs, stereo and mono | 48 of 48 pass, all final ranges right; quality 95.7 to 97.4 with SILK or hybrid, 96.5 to 99.9 with CELT alone (0 passes, 100 is the same) |
| CELT against libopus (float) and CoreAudio | largest difference 3.0e-7, RMS 1.1e-8: equal but for the rounding of `f32` |
| CELT against FFmpeg's own decoder | up to 3.9e-3 at 64 kbit/s, where FFmpeg differs from libopus by as much; 2.3e-5 at 256 kbit/s |
| SILK before the filter against libopus | The output of libopus for the vectors with SILK is, over 425,820 samples of wideband, our integers through one linear filter but for an RMS of 0.38 steps of 16 bits, which is its own rounding. A sample that is wrong would stand out |
| SILK and hybrid at 48 kHz against libopus | largest difference 1.7e-3, error 48 dB below the sound, from the other filter. CoreAudio and libopus are as far apart on these files |
| ARM with NEON, x86_64 with AVX2 and without | the same bits |

Encoders were libopus at 10 to 510 kbit/s with frames of 2.5 to 120 ms, FFmpeg's own, and
CoreAudio's; 1 to 8 channels, mapping families 0, 1, 2 and 255. No encoder or other
decoder here knows family 3, so a file was made of two stereo and one mono stream of
libopus and a matrix of random numbers: the output is that matrix times what libopus
decodes of each stream, to 1.2e-7. FFmpeg's wrapper of libopus puts
the channels of family 255 in the order of Vorbis; ours stay in the order of the file, as
in FFmpeg's own decoder.

One thread on an Apple M2, 619.6 s of music and speech, CPU seconds of whole programs, lowest
of 7 interleaved runs, without writing a file except for CoreAudio (`afconvert`):

| | `ocaudio` | FFmpeg's decoder | libopus in FFmpeg | CoreAudio |
|---|---|---|---|---|
| CELT, stereo, 64 kbit/s | 1.07 | 1.71 | 1.79 | 2.11 |
| CELT, stereo, 128 kbit/s | 1.20 | 1.98 | 2.11 | 1.89 |
| CELT, stereo, 256 kbit/s | 1.50 | 2.16 | 2.28 | 2.12 |
| Hybrid, 32 kbit/s | 1.09 | 2.52 | 2.29 | 2.58 |
| SILK, 16 kbit/s | 0.85 | 2.40 | 2.14 | 1.77 |

Other programs ran at the same time, so the relations say more than the seconds.

`ocaudio` needs 2.5 MB of memory for it (`afconvert` 11 MB, `ffmpeg` 17 MB). The speed on a
real x86_64 CPU is not known.

### FLAC

`oc-flac` is written from RFC 9639. Everything that it describes is decoded, and the samples
are those that went into the encoder. What the RFC forbids or reserves (subframe types,
residual codings, block size 0, sample rate 15 and the like) is an error that names it. Two
things are decoded although they are forbidden, as there is no doubt what they mean: blocks
of 65536 samples, and predictors with a negative shift, which files from before 2007 can
have (B.4). FFmpeg and CoreAudio refuse both.

`Decoder` takes one frame. `Reader` takes a file: a FLAC file, with ID3v2 tags before it or
not, or a stream that somebody joined in the middle. A frame does not say how long it is, so
the next one is found by decoding it. After damage the reader looks for the next frame
whose header and both checksums are right, and the numbers in the frames say how many
samples were lost. It passes over the bytes once, and gives up if a file makes it work more than
in proportion to its size. If the metadata is damaged or its lengths are wrong, the sound is still
found. Files one after the other are played one after the other. `Reader::seek` uses
the seek table if what it says is right, searches by halves otherwise, and reads
from the start if the numbers in the frames do not go up.

`ocaudio` puts silence where frames are missing, as long as that stays in proportion to
the good ones, and then says so and ends with exit code 3. It does so as well if the samples do not have the
MD5 sum of the file. A track that was cut out of a file has the sum of the
whole, so that is compared only if all samples are there. `--start` and `--length` take a
part of any file that is read packet by packet. For FLAC it goes straight there.

A FLAC stream can change its channels, rate and depth, which a WAVE file cannot. The sound
then goes on in `output.part2.wav` and so on, each with exactly the samples of the
stream. These files never replace one that is there.

| Container | How FLAC is in it |
|---|---|
| Ogg | The mapping of RFC 9639, 10.1, also chained and among other streams. Files from before it have a FLAC file cut into packets; no text describes these, so three ways to cut it were tried, and FFmpeg reads them alike |
| Matroska | `A_FLAC` (10.2), with other formats in later segments, or in later documents of an EBML stream |
| MP4 | `fLaC` entries with a `dfLa` box, after "Encapsulation of FLAC in ISO Base Media File Format", also fragmented and with several entries |
| CAF | `flac`, with a `dfLa` box as the cookie (`afconvert`), or without any (FFmpeg) |
| WAVE, AVI | Format 0xF1AC with STREAMINFO behind it, also in `WAVE_FORMAT_EXTENSIBLE`. There is no text about it, so this is what FFmpeg writes |

Checked against the PCM that went in, FFmpeg 9.1, CoreAudio and the MD5 sums in the files:

* The 86 official test files (`flac-test-files` of the IETF working group). All 64 of the
  subset, all 11 uncommon and all 11 faulty ones decode, and where there is an MD5 sum, it is
  right. FFmpeg gives the same for all of the subset; it refuses seven of the faulty
  ones, all or in part, and resamples or stops at streams that change their format, which
  were compared part by part. CoreAudio gives the same for the ones it opens, but ends one
  where STREAMINFO wrongly says.
* PCM of 16 kinds and 3 depths through FFmpeg's encoder with 16 settings and
  into 7 containers, and through `afconvert` into 3: 1340 files give back the
  PCM. `afconvert` writes files without sound for less than one block. One file of FFmpeg's
  experimental encoder for 32 bits is wrong: its samples do not have its own MD5 sum, in
  either decoder.
* Frames with any syntax, written by `tests/support` (`tests/crafted.rs`): every depth from 4
  to 32 with every stereo mode, order, coding and escape, up to the ends of the range. The
  vector code and the scalar one agree, every frame that is cut asks for more, and no changed
  bit goes unnoticed.

One thread on an Apple M2, CPU seconds, lowest of 7 interleaved runs, of 165 s of music at 16
bits and 44.1 kHz, and 41 s at 24 bits and 96 kHz. FFmpeg 9.1 ran with `-threads 1 -f null`,
CoreAudio through `ExtAudioFile`:

| | `oc-flac` | CoreAudio | FFmpeg | `ocaudio` | `afconvert` | `ffmpeg` |
|---|---|---|---|---|---|---|
| 16 bit, Apple's encoder | 0.053 | 0.150 | 0.19 | 0.12 | 0.19 | 0.21 |
| 16 bit, FFmpeg's | 0.053 | 0.145 | 0.19 | 0.11 | 0.17 | 0.21 |
| 16 bit, FFmpeg's at level 12 | 0.072 | 0.266 | 0.26 | 0.13 | 0.30 | 0.29 |
| 24 bit, Apple's encoder | 0.033 | 0.130 | 0.11 | 0.08 | 0.15 | 0.13 |
| 24 bit, FFmpeg's | 0.033 | 0.129 | 0.11 | 0.08 | 0.15 | 0.12 |
| 24 bit, FFmpeg's at level 12 | 0.046 | 0.221 | 0.16 | 0.09 | 0.24 | 0.17 |

The first column is the decoder alone with both checksums of the frames, without reading the
file and without MD5; CoreAudio's reads the file, and FFmpeg's is the whole program with its
start of about 0.03 s. The last three are programs that write a WAVE file. `ocaudio` also
computes the MD5 sum, which takes about as long as all the rest. It needs 2.4 MB of memory,
`afconvert` 10 MB and `ffmpeg` 18 MB. The AVX2 code ran only
under Rosetta: its output is right, its speed on a real CPU is not known.

The code of a residual and the prediction of a sample both wait for the one before, but not for
each other. So the decoder reads 24 residuals, restores these samples and goes on, and a CPU
that looks ahead does both at once. The predictor computes what older samples add for four
new ones together, in 32 bits if the sizes prove that this is enough, and leaves only
the products with the last samples to scalar code.

### Apple Lossless

`oc-alac` turns the magic cookie and the packets into integers of the stream's
bit depth, in the channel order of WAVE files. `ocaudio` writes them as they are:
20 bits as the top ones of 24, with the depth in the header.
A track is cut to what its container presents: the packet table of CAF, the time
table and edit list of MP4. A CAF file whose recording ended before the packet table was
written is decoded without it, as every packet says where it ends.

The format has no standard, and no decoder's source was read for this. What is
known about it comes from three places:

* *Descriptions.* The "Audio Formats Reference" of Python Audio Tools has the
  packet layout, the adaptive Rice code with its runs of zeros, the predictor with
  worked examples (one of them is a unit test) and the stereo formula. Apple's text
  about the magic cookie has the cookie, its older `frma` form and the channel
  layouts.
* *Experiments.* `tests/support` writes packets with any header, and CoreAudio, as
  the decoder of the format's owner, said what they mean: the Rice modifier in
  quarters, predictor order 31 (the sample before) and 0 (none), any prediction type
  but 0 as a second first-order pass, a signed stereo weight and a shift modulo 32,
  32-bit wrap-around in the prediction, the history after a run, packets of no samples,
  data and fill elements as in AAC, low bytes of any count at any depth, channels in
  elements of any kind and order, and an end after the last channel whatever follows.
  `tests/crafted.rs` has 229 such streams with the hashes of CoreAudio's output. The
  entries of QuickTime files come from files QuickTime wrote.
* *The description alone*, where the output of CoreAudio is not a function of the stream
  or has overflowed: a Rice limit of 0, three low bytes, and pairs of 32 bits with a
  difference of 33. A test encoder writes these, and the samples come back.
* *The PCM.* Everything an encoder writes is checked against what went into it.

Where the two decoders differ, ours follows Apple's. FFmpeg 9.1 loses the last samples
of some files here and all of several 32-bit ones, and refuses some of the crafted
streams. For 6.1 and 7.1 the surround channels are side speakers in the WAVE header
(masks 0x70F and 0x6CF), as CoreAudio maps them.

One thread on an Apple M2, 192.8 s of music, CPU seconds, lowest of 7 interleaved
runs. FFmpeg 9.1 ran with `-threads 1 -f null`, CoreAudio through `ExtAudioFile`:

| | `oc-alac` | CoreAudio | FFmpeg |
|---|---|---|---|
| 16 bit 44.1 kHz stereo, Apple's encoder | 0.19 | 0.25 | 0.44 |
| the same, FFmpeg's encoder | 0.19 | 0.34 | 0.51 |
| 24 bit 96 kHz stereo, Apple's encoder | 0.41 | 0.58 | 1.05 |
| the same, FFmpeg's encoder | 0.43 | 0.75 | 1.16 |

The first column is the decoder alone, without reading the file; the others are
whole programs with their start. As programs that write a
WAVE file, `ocaudio` takes 0.19 and 0.43 s, `afconvert` 0.24 and 0.57 s and `ffmpeg`
0.45 and 1.07 s. `ocaudio` needs 2.4 MB of memory for either (`afconvert` 10 MB, `ffmpeg` 17 MB),
and 7 MB for AAC of the same length.
Without vector code, as on x86_64 without AVX2, decoding takes 1.5 to 1.7 times
as long. The AVX2 code ran only under Rosetta: its output is right, its speed on a real
CPU is not known.

A sample waits for the one before it, so the time is spent on latency. The predictor
does all coefficients of a sample at once instead of stopping at the first that need
not move, advances two channels in turns, and leaves only one product between a
sample and the next.

`oc-heif` reads `hvc1`/`hev1`, `av01` and `unci` items, `grid` collections,
`msf1` image sequences, and compact `mini` boxes (including HDR static
metadata and gain-map signalling). It applies `irot`, `imir` and `clap`,
decodes `uncC` block packing and RFC 7932 Brotli generic-compressed entities,
and applies ICC matrix/TRC colour profiles to RGB images. YUV-to-RGB follows
the ISO/IEC 23008-12 colour conversion pipeline (3:1/9:3:3:1 integer bilinear
chroma upsampling and nearest-chroma full-range integer coefficients for
8-bit subsampled content); colour comes from the `colr` nclx property when
present, then the HEVC SPS VUI (matrix and range) for `hvc1`/`hev1` items,
and otherwise the default nclx (BT.601, full range). ICC matrix/TRC
conversion is bit-exact against lcms2 on `rainbow-451x461.heic` and
`with-alpha-512x512.heic`; on an embedded linear Display P3 profile a small
fraction of pixels (~0.03%) differ from lcms2 by 1 LSB due to fixed-point
rounding. The PNG encoder uses stored deflate blocks, so no compression
library is needed.

## Android HEIC viewer

`android/` holds a Phase-1 Android app so Android users can open
iPhone `.heic` photos in the system *Open with* / share flow without a
separate viewer download and regardless of device HEIF/MediaCodec
support. A standalone Rust crate (`android/oc-heic-jni`,
workspace-excluded) wraps `oc_heif::decode_rgba` behind a
hand-rolled, zero-external-crate JNI boundary (packed RGBA + header,
named `HEIC_UNSUPPORTED[kind]` errors); the Kotlin app is a plain
framework `Activity` (no AndroidX) with pinch-zoom/pan, SAF picker,
and PNG share via a minimal cache `ContentProvider`. Orientation is
applied by the decoder, not again by the app. The Rust core is
host-tested (`cargo test --manifest-path android/oc-heic-jni/Cargo.toml`)
and type-checks for `aarch64-linux-android`; the APK build needs the
Android SDK/NDK and has not been run yet — `android/README.md` has the
exact steps and the verified/unverified split.

## Testing

The suite needs two reference tools, which are not vendored:

* FFmpeg — used to decode the ground truth and to generate clips.
* libde265's `dec265` — a second oracle, useful when FFmpeg and we disagree.

Populate `.tools/` and generate the clips first, then run the suite:

```
powershell -ExecutionPolicy Bypass -File tests/bgen.ps1   # generate clips
powershell -ExecutionPolicy Bypass -File tests/regress.ps1
```

`regress.ps1` converts each MP4 with our own `ocannexb`, compares our output
against `dec265` with `ocyuvdiff` and requires zero differing samples. Clips
are generated, not committed, so a fresh clone must run `bgen.ps1` once.
FFmpeg is therefore only needed to regenerate the clips, not to run the
comparison.

`tests\scaling.ps1` covers the scaling lists, which no encoder here emits: it
splices real `scaling_list_data()` into the SPS or the PPS of four clips with
`ocslpatch` (four list styles: spec defaults, all-flat, constant factors and
prediction chains) and requires zero differing samples against `dec265` for
all 32 combinations. The patched streams decode to visibly different pictures
than the originals, so a decoder that silently ignored the lists would fail.

`tests\dts.ps1` compares the DTS samples of the FATE suite, which `fetch_corpus.ps1`
downloads, with FFmpeg: steps of 24 bits for the lossy formats, 0 differing samples for
the lossless streams. It also requires the same output from every container. `tests/dts_measure.py` repeats the
measurement of the constants that the standard does not print, and
`tests/dts_smooth.py` judges lossless output without another decoder.

`tests\ac3.ps1` compares AC-3 and E-AC-3 that FFmpeg encodes, and the samples of the FATE
suite, with FFmpeg, and requires the same output from every container.

`tests\vp8.ps1` generates VP8 streams with libvpx-vp8 (single-frame, motion,
odd sizes, two-pass altref with hidden packets, segmentation/2-4-8 token
partitions, golden-refresh-heavy) plus a hand-built `vp08` MP4 from
`tests\vp8_mp4_gen.py` (FFmpeg's MP4 muxer does not write the `vp08` tag), and
requires zero differing samples against FFmpeg's VP8 decode; `tests\mkv.ps1`
adds the Matroska `V_VP8` container path.

`cargo test -p oc-vp8` also decodes random streams, which reach what encoders do
not use, with and without vector instructions and with several threads, and
compares 280 of them, and a small stream for each rule below, with sums of what
libvpx gives. `crates/oc-cli/tests/vp8_vectors.rs` decodes the test vectors of the
WebM project, which have to be downloaded: all 61 files, 1,572 frames, have the
right MD5 sums with 1, 2 and 8 threads.

`tests\avc.ps1` encodes 40 H.264 clips with libx264 and requires zero
differing samples against FFmpeg, plus named rejections of the
unsupported formats.

`tests\alac.ps1` encodes PCM of 11 kinds at 16 and 24 bits with FFmpeg into MP4,
fragmented MP4, QuickTime, Matroska and CAF, and on a Mac at 16 to 32 bits with
`afconvert`, and requires that `ocaudio` gives back exactly the PCM. Files that are
damaged or cut in half have to give the samples that are left, and exit code 3. The unit
tests of `oc-alac` need no other tool.

`tests\flac.ps1` does the same for FLAC, in seven containers and with the settings of FFmpeg's
encoder that change the syntax, and takes parts of files. It decodes the official test files
if they are in `.tools/flac-test-files`. `cargo run --release -p oc-flac --example fuzz_flac`
damages FLAC files with right checksums, decodes them and seeks in them.

`cargo run --release -p oc-cli --example fuzz_sound -- [seconds] [seed] [file...]` damages
files of any kind that `ocaudio` reads packet by packet, and checks the length of the
output and that neither it nor the memory is out of proportion to the file.

`tests\opus.ps1` encodes sound with libopus and FFmpeg's own encoder in all frame sizes,
modes, channel layouts and containers, and compares `ocaudio --raw` with libopus. With
`OC_OPUS_VECTORS` set it checks the official vectors too, as
`cargo run --release -p oc-opus --example opus_vectors -- <directory>` does on its own.
`--example fuzz_opus` damages packets and headers, and the tests of `oc-opus` and `ocaudio`
need no other tool.

`tests\ts.ps1` generates 188-byte MPEG-TS files with FFmpeg (HEVC, H.264,
VP9, AV1, AAC, MP3 and a HEVC+AAC two-track program) and checks that our
CLIs decode the video through `oc-ts` bit-exactly (zero differing samples),
and the audio aligned past encoder delay and matching FFmpeg within 1e-4 as
in `tests/mkv.ps1`. FFmpeg's TS demuxer cannot identify private-data VP9/AV1 tracks, so
those scripts remux the streams bit-for-bit from MKV and use FFmpeg's MKV
decode as the oracle. It also checks 192-byte M2TS packets, `ocprobe` and named
rejections for 204-byte Reed-Solomon framing, truncation and unsupported
audio.

`tests\vorbis.ps1` generates Ogg/Vorbis fixtures with FFmpeg's libvorbis
encoder (mono, stereo, 3.0, quad, 5.0, 5.1, 6.1 and 7.1, 8–48 kHz, quality
0–9, silence, clicks, sweeps and noise) and compares `ocvorbisdecode`'s raw
f32 output with FFmpeg's Vorbis decode over the common span (correlation
1.000000, max diff ≤ 3.6e-7); it also checks `ocvorbisdecode`'s 16-bit PCM
and `--float` WAVE output through `oc-wav`, `ocaudio` on Ogg and Matroska
`A_VORBIS` (Matroska `DiscardPadding` tail trim, no `CodecDelay` trim for
Vorbis) and `ocprobe`'s Ogg/Vorbis report.

`tests\avi.ps1` generates RIFF/AVI files with FFmpeg (HEVC, AVC, VP8, VP9,
AV1, AAC, MP3, PCM and a HEVC+MP3 two-track file) and checks that the CLIs
demux them through `oc-avi`: video is byte-identical to FFmpeg's decode,
PCM audio is bit-identical and AAC/MP3 audio matches sample-for-sample to
f32 rounding without a lag search. It also checks `ocprobe` and named
rejections for MJPEG in `ocdecode` (it decodes through `ocmjpegdecode`, see
`tests\mjpeg.ps1`) and ADPCM, OpenDML `AVIX` segments, RF64 and
truncated files. `tests\avc_conformance.ps1` runs the ITU-T H.264.1
conformance bitstreams, as mirrored at
https://fate-suite.ffmpeg.org/h264-conformance/ and downloaded to
`tests\clips\h264-conformance`. Each must match FFmpeg exactly or fail
naming the feature listed for it. With `-jm <directory>` pointing at the
extracted ITU packages, each decode is also compared with the JM reference
YUV next to its bitstream; without it the summary says that this second
oracle was not checked.

`cargo run --release -p oc-avc --example fuzz_avc -- 60 1` damages the H.264
test streams for 60 seconds from seed 1, mostly in parameter sets and slice
headers. It fails if the decoder panics or hangs, or gives other pictures or
errors with several threads than with one. `fuzz_hevc` in `oc-hevc` and
`fuzz_av1` in `oc-av1` do the same for these two, and `fuzz_vp8` in `oc-vp8` for
VP8, there also without vector instructions; what they share is in
`crates/oc-fuzz`. For HEVC they only compare whether there were errors: one
thread reports every damaged slice, and several the first one of a picture.

`cargo test --release` runs the unit tests, including the inverse
quantisation with scaling factors, the scaling list tables and derivation
rules from clause 7.4.5, and a round trip of the list writer against the
parser.
The integration tests drive the real COM objects:
`crates/oc-mft/tests/transform.rs` compares every frame the transform emits
with a direct decode, and `crates/oc-mft/tests/source_reader.rs` registers
the transform locally with `MFTRegisterLocal` and proves the Media Foundation
source reader demuxes and decodes a real MP4 through it.

`tests\mjpeg.ps1` has FFmpeg's MJPEG encoder code streams (4:2:0, 4:2:2 and
4:4:4 at even and odd sizes, optimal and Annex K Huffman tables, q2 to q31,
720p) and compares `ocmjpegdecode` with FFmpeg's decode of them: every
sample within one, never more (why not sample for sample: the design notes).
The same stream muxed into AVI, Matroska, MP4 and MOV must decode to the
bytes the raw stream gives, one and four threads must agree, `ocprobe` must
list the stream, every refused feature must be refused by name through the
tool, and `examples/mjpeg_exact` must find no sample off the written sum on
83 frames. With Pillow installed, libjpeg-turbo codes and decodes a few
frames as a second oracle (`tests/mjpeg_pil.py`): odd 4:2:0, greyscale, and
a progressive frame. The frames `examples/mjpeg_gen` writes (greyscale,
4:4:0, 4:1:1, restart markers with and without them, three scans, shared
tables, AVI1, Adobe, one per refused feature) are committed under
`crates/oc-mjpeg/tests` with golden and FFmpeg outputs, and `cargo test -p
oc-mjpeg` holds the decoder to them and to a test encoder of its own.
`tests/streams.rs` there covers what a still does not have: samples of two
fields, tables that later frames use, lost and repeated restart intervals,
and thousands of mutated frames. Public capture files were compared by hand
with FFmpeg (QuickTime Motion JPEG A, xawtv, lavrec, Pegasus, cameras): no
sample is off by more than one, but for the order of fields in AVI files,
below.

## Design notes

**Performance is gated on bit-exactness.** Every optimization lands only
after `ocyuvdiff` reports zero differences, because a 1 LSB error compounds
through motion compensation and deblocking into visible drift.

Measured on the 7K Main 10 clip, per picture:

| stage | before | after |
|---|---|---|
| parse (entropy + reconstruction) | 478 ms | 201 ms |
| deblock | 84 ms | 21 ms |
| SAO | 58 ms | 36 ms |
| total | 621 ms | 259 ms |

The reconstruction stages, not CABAC, were the bottleneck: the clip codes
only ~0.5 M bins per picture, so entropy decoding costs about 2 ms. The
largest single win was the 32-point inverse transform (128 ms to 10 ms),
which was running 65,536 `i64` multiply-accumulates per block when an `i32`
accumulator provably suffices.

The AVX2 motion-compensation and intra-prediction kernels landed after
that table. Measured on the 4K Main 10 clip in `.scratch/apptest`
(first 10 pictures, `ocdecode --stats`, release build): parse
119.2 ms → 105.3 ms per picture, total 130.2 ms → 116.8 ms, with
byte-identical output between the two builds. On the 720p mixed clip
used for the MC work the effect is larger because it is inter-heavy:
parse 28.7 ms → 13.8 ms per picture, total 33.5 ms → 18.9 ms.

**Tiles are decoded in parallel.** A 1920x1080 Main-profile file with three
tile columns (24/24/12 CTBs of 32) and one slice used to decode at 41.0 ms
per picture (34.5 ms in the parse stage), well past the 33.3 ms budget at
30 fps. With tiles on separate worker threads, a branchless CABAC kernel,
size-specialised intra prediction and AVX2 residual/4x4 transform paths, the
same file decodes at 25.5 ms per picture (19.1 ms parse) on the same box,
minimum of interleaved runs over the first 120 pictures. The full 477-frame
decode is byte-identical to the reference output. The entropy streams of
different tiles are independent (H.265 9.3.1) and prediction never crosses a
tile boundary (6.4.1 / 8.4.2), so the first tile is decoded into the picture
and each worker decodes its tiles into a buffer of its own, from which they are
copied after the join. Pictures without tiles, with wavefronts or with several
slice segments still decode on the calling thread. This applies to
`Decoder::new`. `Decoder::with_threads` decodes several pictures at once
instead.

**HEVC pictures are decoded where they stay.** Prediction reads finished rows
of other frames and writes to the frame itself, and the inverse transform adds
to it. Deblocking and SAO follow a few rows behind, in place; SAO keeps copies
of the few rows and columns it still needs from before. Rows that no filter
will change any more are published for other threads. The thread that decodes a
picture owns its unpublished rows and has to give them up to publish them, so
no row is written while another thread can read it. Samples take one byte each
when both depths are 8, through the same generic code that handles 16 bits.
What the decoder remembers of a block takes 16 bytes for each 4x4 cell, and
only for the rows of coding tree blocks that are still needed.

**H.264: one frame, touched once.** Before → after / FFmpeg 9.1
(`-threads N -f null -`) on an Apple M2 with 4 performance and 4 efficiency
cores. The clips are eight libx264 encodes of 40 to 90 frames, each repeated
until it runs for a second or more so that start-up does not count. Runs were
interleaved, and each figure is the minimum of 5 (1 thread) or 7 (8 threads).
Other work was running on the machine, so cycles say more than time:

| 1 thread | cycles (G) | time (s) | peak memory (MB) |
|---|---|---|---|
| 1080p B-pyramid, CABAC | 16.3 → **6.7** / 8.1 | 4.82 → **1.98** / 2.37 | 42 → **28** / 32 |
| 1080p baseline, CAVLC, P only | 10.5 → **4.5** / 5.3 | 3.08 → **1.33** / 1.56 | 29 → **15** / 20 |
| 1080p main, CAVLC, B | 14.3 → **4.5** / 5.1 | 4.23 → **1.31** / 1.48 | 42 → **28** / 32 |
| 1080p high bitrate, CABAC | 11.7 → **7.4** / 9.3 | 3.48 → **2.20** / 2.75 | 42 → **31** / 42 |
| 1080p intra only | 8.3 → **4.4** / 5.2 | 2.45 → **1.29** / 1.53 | 13 → **11** / 19 |
| 1080p low bitrate | 18.8 → **5.3** / 6.2 | 6.69 → **1.97** / 2.01 | 42 → **28** / 31 |
| 720p B-pyramid | 11.9 → **4.2** / 5.0 | 5.06 → **1.81** / 2.02 | 37 → **16** / 19 |
| 1080p synthetic | 17.4 → **5.6** / 6.5 | 6.75 → **2.16** / 2.68 | 51 → **28** / 32 |

| 8 threads | cycles (G) | time (s) | peak memory (MB) |
|---|---|---|---|
| 1080p B-pyramid, CABAC | 22.8 → **9.2** / 10.7 | 1.59 → **0.75** / 0.88 | 214 → **62** / 85 |
| 1080p baseline, CAVLC, P only | 17.3 → **7.2** / 8.2 | 1.29 → **0.65** / 0.76 | 191 → **53** / 71 |
| 1080p main, CAVLC, B | 21.2 → **7.2** / 7.7 | 1.68 → **0.65** / 0.68 | 218 → **62** / 85 |
| 1080p high bitrate, CABAC | 13.5 → **8.5** / 9.9 | 1.06 → **0.68** / 1.13 | 196 → **76** / 106 |
| 1080p intra only | 10.5 → **5.2** / 5.9 | 0.80 → **0.41** / 0.60 | 174 → **45** / 71 |
| 1080p low bitrate | 28.6 → **8.3** / 9.4 | 2.12 → **0.66** / 0.72 | 214 → **60** / 82 |
| 720p B-pyramid | 17.3 → **6.6** / 7.6 | 1.47 → **0.70** / 0.88 | 141 → **31** / 44 |
| 1080p synthetic | 25.4 → **7.9** / 8.9 | 2.13 → **0.80** / 0.93 | 198 → **56** / 88 |

What the decoder does to get there:

* There is one copy of a picture. It is reconstructed and deblocked in
  place, in storage that is recycled. `shared.rs` splits it between the
  thread that writes it and those that predict from its final rows. This
  replaced a private copy, a copy for the other threads and about 400
  bytes of state per macroblock.
* A macroblock's neighbours are looked up once. Prediction of modes,
  vectors and contexts then works in small grids with the neighbours
  around the edge, so no block has to ask where its neighbour is.
* Levels are scaled when they are parsed and written straight to their
  place in the transform's input. Blocks with only a DC coefficient, and
  macroblocks with one motion, take short cuts.
* CABAC keeps codIRange and codIOffset at the top of 64-bit registers. The
  four `rangeTabLPS` values of a state are loaded as one word, so the
  choice between them is a shift instead of a load in the chain from bin
  to bin. The decision has no branch, which on the M2 beat a version with
  one by 4 %. A unit test runs the engine next to a literal 9-bit model.
* CAVLC codes are looked up by their number of leading zeros and the two
  or three bits after them.
* Deblocking finds the strengths of a macroblock as bit masks, four
  segments at a time, and visits only the edges that have any. Edges
  inside a partition are skipped without a test, an idea described for
  H.264 on the Cortex-A9 by
  [PathPartner](https://design-reuse.com/articles/40202/efficient-simd-and-algorithmic-optimization-techniques-for-h264-decoder-on-cortex-a9.html).
  The filters load, filter and store in registers.
* Motion compensation is 16 samples wide on NEON, chooses its loop once
  per block, and averages a second prediction directly into the frame.
* Decoding threads and their buffers live as long as the decoder.

What suits the M2 was measured, with
[Dougall Johnson's Firestorm notes](https://dougallj.github.io/applecpu/firestorm.html)
as a guide to latencies.

Frame threading (`Decoder::with_threads`, used by the registry adapter
with one thread per core up to 8) keeps parameter sets, slice headers, POC,
reference marking and output order on the calling thread. Each picture is
decoded by one thread, and its rows are deblocked once the row below
exists. Rows are published as they become final: everything except the
bottom 4 luma and 2 chroma lines of the last deblocked row, which filtering
the next row's top edge reads and may change. A picture predicts from a
reference as soon as the rows its interpolation window touches are
published. Direct prediction waits only for the co-located macroblock
row. Readers only see published rows, which are never written again.

An error in the slice data costs the picture it is in. Rows that were
final before it stay valid, and nothing else of that picture is ever
published: a picture that needs a missing row fails too instead of
predicting from samples nobody decoded. The same holds for frames inferred
for a `frame_num` gap and for pictures with macroblocks missing. Each lost
picture is reported in its place in output order, from `decode_nal` or
from `flush`, and `ocavcdecode` then exits with a failure. The pictures
and errors are the same at every thread count, which the tests check on
damaged, dropped and repeated slices.

Memory follows Annex A: a frame may be as large as level 6.2 allows
(139,264 macroblocks), and the reference frames, reordering depth and
pictures in flight are bounded by the decoded picture buffer of that
level. The signalled level is not enforced, because mislabelled streams
are common and a crafted one can claim any level. A 176-byte stream that
made the decoder commit 5 GB is now refused.

The x86_64 kernels used SSE2 then and were tested under Rosetta. There, on one
thread, this work took 31 to 68 % of the cycles off, depending on the clip.

**H.264 on x86_64: AVX2 where there is AVX2.** With SSE2 alone a reviewer's
machine took 1.69 s for a 60 frame 1080p clip that FFmpeg decodes in 1.05 s.
Two things were behind that:

* `ocavcdecode` kept every frame, made a second copy of all of them and wrote
  that to a file, where `ffmpeg -f null -` drops them. With 90 frames of
  1080p on the M2, eight threads decode for 0.09 s, but the program ran for at
  least 0.28 s and took 680 MB. It now writes frames as they come, with 67 MB
  at the peak, and without an output file it only decodes.
* There were only the kernels for SSE2, which make 8 columns of a row at a
  time. With AVX2 they now make 16 columns of two rows, for luma and for both
  chroma planes. Weighted prediction and the deblocking filter have AVX2
  kernels as well. CABAC and CAVLC residuals, intra prediction and the search
  for edges are compiled a second time for AVX2, BMI2 and LZCNT.

The CPU is asked once and the answer kept, so choosing costs a load and a
comparison per block, or per macroblock for what is compiled twice.
`ocavcdecode --no-avx2` turns it off.

For every x86_64 CPU, renormalisation no longer waits for the CABAC bin: both
outcomes are shifted while it is worked out. On the M2, which counts zeros in
one cycle instead of three, that was slower, so aarch64 keeps the other form.
The centre half sample is made with 16-bit sums on all targets.

How much faster this is on a CPU with AVX2 has not been measured. Rosetta can
run AVX2 (`ROSETTA_ADVERTISE_AVX=1`), which is how the kernels were tested, but
it is slower with it than without: it has only the 16 byte registers of the
M2 to run it on. What can be said is what a model of the CPU makes of the
inner loops, with all data in the first cache and no branch predicted wrong.
Cycles for one block by `llvm-mca` 21, SSE2 → AVX2:

| Block | Alder Lake | Skylake |
|---|---|---|
| luma 16x16, half sample between columns | 269 → 69 | 387 → 80 |
| luma 16x16, half sample between rows | 230 → 58 | 262 → 67 |
| luma 16x16, centre sample | 1033 → 140 | 1429 → 138 |
| chroma 8x8 in both planes | 82 → 28 | 86 → 36 |

In a profile of the SSE2 build under Rosetta, interpolation is 8 % of the
samples at a high bitrate and 39 % at a low one.

**Chroma block order is taken literally from 7.3.8.9.** In a 4:2:2 stream
both halves of Cb are coded before the first half of Cr, and prediction and
residual decoding follow the same order. Interleaving the halves keeps the
arithmetic decoder in step for a few blocks and then desynchronises the whole
slice, which looks like a filter bug rather than a syntax one: the first
mismatching transform block is exact and the next one is garbage.

**The DPB is pruned by the reference picture set, not by size.** A picture can
be decoded long after it was displayed, so evicting the oldest entry whenever
the buffer fills drops references a later B picture still needs. The decoder
marks a picture unused exactly when the current RPS stops naming it (C.5.3),
and keeps RPS entries that only later pictures use.

**MJPEG: the inverse DCT is the specification's sum, rounded.** T.81
A.3.3 fixes the inverse DCT as a real-valued sum and nothing about a
finite-precision realisation of it or a rule for ties, so no two JPEG
decoders are bit-exact. Measured over about a million samples of
FFmpeg-coded stills: ours against FFmpeg's `simple` IDCT (its default)
0.96% of samples differ, against `xvid` 0.75%, against `int` 0.91%, against
libjpeg-turbo 0.92%; FFmpeg's `simple` against its own `int` about 2%. Every
difference is exactly one. oc-mjpeg evaluates the sum in double precision
(separable, sixteen products per sample instead of sixty-four, error below
2^-42 of the largest coefficient), rounds to nearest with halves up, and
decides a sample that lies that close to a half exactly: 64 times the sum
is a polynomial with integer coefficients in 2 cos(pi/16), so its being
rational, and its side of the half otherwise, is settled in integer and
double-double arithmetic. A block with only the four rational coefficients
is done in integers throughout. FFmpeg's `simple` rounds an exact tie down
where this rounds up (libjpeg-turbo rounds up too), which is a convention,
not an error; the other differences are its integer approximation of the
sum. The gate for this codec is therefore max |difference| <= 1 against
every oracle plus `mjpeg_exact` at zero mismatches; a layout or entropy
error would not pass it. Speed, 1080p x 100 frames coded by FFmpeg at q3,
paired runs, minimum wall time of 5, Windows: 1 thread 0.65 s vs FFmpeg
1.13 s; 4 threads 0.21 s vs 1.02 s; 8 threads 0.15 s vs 1.08 s (FFmpeg's
MJPEG decoder does not spread one frame over threads). About 92% of the
blocks of that stream carry a DC coefficient alone. On an Apple M2 FFmpeg
9.1 is faster with one thread: 0.40 s vs 0.21 s for that stream, 0.54 s vs
0.20 s for 60 frames with fine noise everywhere, and 0.56 s vs 0.18 s for 60
of a photo (minimum wall time of 7, interleaved). Eight threads take 0.09 s,
0.11 s and 0.12 s, and FFmpeg the same as with one. This decoder has no vector
code yet.

**MJPEG: which field has the first line.** The OpenDML AVI extensions
(chapter 7) number the two images of an interlaced chunk 1 and 2, and their
table of a 525-line signal starts the first field at line 20 and the second
at 283, half a line lower. So the image with polarity 1 has the lines 0, 2
and so on. FFmpeg ignores the polarity, and puts the first image on the
lines 1, 3 and so on if the format block of the AVI file ends after 40
bytes. In five public files, how well neighbouring lines fit says which is
right: three have a longer block, and there both agree; one has the short
block and the order of the specification (lavrec); one has the short block
and the other order (`mjpeg_field_order.avi` of FATE). Nothing in the file
tells these two apart, so the specification decides, and
`ocmjpegdecode --swap-fields` is for the rest. QuickTime files say it in
their `fiel` box, which is used.

## Known gaps
**MJPEG decodes baseline and extended sequential only, and to 8 bits.**
Progressive JPEG, lossless and differential processes, arithmetic coding,
12-bit samples, four-component (CMYK/YCCK) and RGB frames, a height that
only a DNL marker gives and JPEG-LS are refused by name. Sampling the frame
layout of `oc-media` cannot name (4:1:1, 4x4, a component finer than the
MCU grid) and two-component frames are decoded by `oc-mjpeg` and refused at
the registry's frame. Motion JPEG B of QuickTime (`mjpb`), which has no
markers, is not read. Whether an AVI file has the lower field first is not
known from the file (design notes). The samples are the rounded sum of
the specification, within one of every other decoder's; see the design
notes for why bit-exactness with an oracle is not available here.



**H.264 may still be slower than FFmpeg on x86_64 with AVX2.** With kernels
for SSE2 only it was: on one 1080p clip of 60 frames, on Windows, FFmpeg took
1.05 s with one thread and `ocavcdecode` 1.69 s, part of which was writing the
output. The AVX2 kernels that came after that have not been measured on such a
machine. The speeds given for H.264 are those on an Apple M2. To compare:

```
cargo build --release -p oc-cli --bin ocavcdecode
target/release/ocavcdecode clip.264 --threads 1 --stats
target/release/ocavcdecode clip.264 --threads 1 --stats --no-avx2
ffmpeg -benchmark -threads 1 -i clip.264 -f null -
```

**H.264 has no error concealment.** A damaged picture, and those predicted
from its damaged area, are reported as errors and not output, where FFmpeg
shows an approximation.

Features that currently return `Unsupported` rather than decoding wrongly:

* HEVC: extended precision processing, more than 12 bits per sample, and
  inter prediction in monochrome and separate-plane pictures. Layers above the base layer (multilayer and 3D
  streams) are skipped
* the screen content PPS extension (the range
  extension's cross-component residual prediction and chroma QP offset
  list are implemented; `tests/ccp.ps1` covers them against libde265 —
  FFmpeg 9.1 hevcdec does not consume the chroma QP offset syntax)
* H.264 (`oc-avc`): field pictures and MBAFF (`field_pic_flag`,
  `mb_adaptive_frame_field_flag`), 4:2:2 and 4:4:4 chroma, bit depth other
  than 8, lossless transform bypass, FMO/ASO slice groups, SP/SI slices,
  data partitioning (Extended profile), redundant pictures and SVC/MVC NAL
  units. Together these are the 94 ITU-T conformance bitstreams that
  `tests/avc_conformance.ps1` expects to be rejected by name. Frame
  pictures in sequences that allow fields (`frame_mbs_only_flag=0`)
  decode
* Vorbis (`oc-vorbis`): `ocvorbisdecode` rejects multiplexed Ogg streams and chained streams
  with differing parameters by name, `ocaudio` plays both; a Matroska `A_VORBIS` track with anything
  other than the three packed headers is rejected. The encoder side is out
  of scope
* Opus: SILK is not equal to libopus sample by sample at 48 kHz, as RFC 6716 leaves the
  filter open and ours is another one (the error is 48 dB below the sound); the integers
  before it are equal. Of MPEG-TS the draft for Opus is followed, which has no final
  version. Opus in CAF has one or two channels, as CoreAudio writes no more and there is no
  description, and FFmpeg refuses them by name. The R128 tags of Ogg files count only with `--r128`
* AAC: SBR/parametric stereo, coupling channels, 960-frame AAC, and the
  Main/LTP/SSR object types; channel layouts above 7.1 and PCE-defined layouts
* HEIF: Brotli/zlib/deflate generic compression, `uncC` block packing,
  `msf1` image sequences, ICC matrix/TRC profiles and `mini` HDR/gain-map
  signalling are supported. Gain-map *application* (tone-mapping the SDR
  output from the gain map) is not implemented: `mini_metadata()` exposes
  the gain-map and tone-mapped metadata, and the main image is decoded
  (matching `heif-dec`'s default). Multi-Y block packing (interleave 5)
  and LUT-based ICC profiles (A2B0/A2B1/A2B2) are rejected by name. The
  corpus `example.heic` still differs from `heif-dec`'s primary output
  (2,607,675 differing bytes, max 51) due to a pre-existing colour
  conversion gap; `tests/heif_tails.py` reports this explicitly as a
  known gap rather than skipping the file
* Apple Lossless: rejected by name are program config and coupling elements before the
  last channel and packets of over 4096 samples. CoreAudio refuses both, no description
  says what they would mean, and no encoder is known to write them. Verbatim samples of
  no bits are an error; CoreAudio plays zeros. Where 32-bit samples overflow in a
  predictor of an order other than 4 and 8, CoreAudio has other samples; that takes a
  stream no encoder writes
* MP4: of an edit list only a single edit, after pauses, is applied, and only to sound.
  `cmov` is read with zlib, the only method there is a description of. Encrypted
  fragments are not decrypted. A file that was cut off before its `moov` cannot be
  played, as nothing else says where its samples are
* Damaged files: an MP4 file has at most 1,000 tracks, 64 MB in a `moof`
  or an unpacked `cmov`, and 10,000,000 samples of constant size in its tables (raw audio
  has more, and is not played from MP4). A Matroska file has at most 1,000 tracks and
  1,000,000 cues, and the reader gives up after four times the length of the file. A CAF
  file has at most 10,000,000 packets. None of the files tried here comes near
* Matroska: tracks that are encrypted or packed with bzlib or lzo1x are an error by name;
  the other tracks of such a file play. RFC 9559 advises against the latter two. A
  frame can unpack to 64 MB, and those of a file to 1 GB and 16 times its length
* MPEG audio (`oc-mp3`): frames in free format, whose header does not say a bit rate, are
  not found
* VP8 (`oc-vp8`): reserved bitstream versions 4–7, experimental bitstreams
  (`experimental` flag set) and coded frames over 2^26 samples are rejected by
  name; frames that refer to a missing or damaged reference are reported as
  errors instead of concealed
* WAVE: only the sample encodings listed above; compressed WAVE formats are
  rejected
* DTS (`oc-dts`): of DTS:X only the channel bed is decoded, and of lossless streams
  at 352.8 and 384 kHz only the lower two of four bands. DTS Express, and what the
  standard leaves for later versions, are rejected by name; see
  [DTS and DTS-HD](dts.md)
* AC-3 (`oc-ac3`): of Dolby Atmos only the channel bed is decoded; half sample rates of
  E-AC-3 are decoded but nothing confirms them
* MPEG-TS (`oc-ts`), but for `ocaudio`, which plays what it finds: 204-byte
  Reed-Solomon framing is rejected by name. Scrambled transport or PES streams, continuity-counter gaps without
  the adaptation discontinuity indicator, and truncated packets return named
  errors rather than concealed output. Private-data (`0x06`) tracks are
  classified only for AVC, HEVC, VP9, AV1, DTS and AC-3 (by registration descriptor or
  elementary-stream bitstream sniffing); other private-data, subtitle and
  teletext streams remain `Other` and are not decoded
* AVI (`oc-avi`): `hdrl`/`movi`, `LIST 'rec '` groups and `idx1` are
  supported; RF64, OpenDML `AVIX` segments and `indx`/`ix##` extended
  indexes are rejected by name. Video CLIs decode HEVC, AVC, VP8, VP9 and
  AV1 tracks and `ocaudio` decodes AAC, MP3/MPEG audio, AC-3, DTS, FLAC and PCM/float,
  for which several parts are no limit; other codecs (for example ADPCM audio) are
  rejected by name, MJPEG video is decoded by `ocmjpegdecode`, and
  uncompressed AVI video is parsed but not decoded by the CLIs. Without an
  `idx1` entry a sample is reported as a keyframe because AVI carries no
  other per-chunk keyframe signal
* Apple ProRes (`oc-prores`): DC/AC
  reconstruction is implemented for
  4:2:2/4:4:4 without alpha and is bit-exact on solid content,
  single-coefficient patterns and dense encoder streams alike
  (verified differing-0 on crafted discriminators, the DC grid
  and dense probe subsets: 27264/27264 4:4:4 and 31808/31808
  4:2:2 samples, max delta 0).
  Alpha planes,
  profile-default quantisation matrices (`headerSize=20`, or byte 27
  low bits selecting defaults), slice resolutions beyond height 1,
  ProRes RAW chroma layouts, interlaced fields, unknown alpha
  channel types, header sizes between 21 and 147, frame versions
  above 1 and headers without embedded quantisation matrices are
  rejected by name. Bytes 10–11 are the frame version (0/1 valid,
  above 1 rejected) and byte 27's low two bits select embedded
  (2/3) vs profile-default (0/1) matrices, both resolved by oracle
  mutation probing

Also missing: a GPU backend. Intra angular prediction is AVX2-vectorised
from 8x8 blocks up, and 8-tap motion compensation is AVX2-vectorised; on
4:2:0 8-bit 1080p content with tiles, entropy decoding and reconstruction
now fit the 30 fps budget. Pictures without tiles decode on one thread, and
the heaviest picture in a tiled stream (an intra-heavy cut) can still exceed
the budget under load; a GPU backend or finer-grained parallelism would be
needed to guarantee every frame. On the 4K Main 10 clip below, parsing and
reconstruction still dominate the profile (~90 % of the time, mostly CABAC
entropy work), so gains there come from the entropy loop rather than the
filters.

## Licence

MIT OR Apache-2.0
