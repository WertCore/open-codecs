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
| H.264 / AVC decoder (`oc-avc`) | In progress: SPS/PPS/slice headers (ref-list modification, weighted-prediction tables, MMCO), POC types 0/2, DPB with sliding-window/MMCO marking, CAVLC Intra16 prediction-only and P-skip reconstruction (MVP + fractional-pel MC), deblocking; bit-exact vs FFmpeg on accepted streams (`tests/avc.ps1` 10/10). CABAC, B slices, intra NxN, Intra16/chroma DC residuals and non-skip P residuals are rejected by name pending tz/run/DC table calibration. Wired into the codec registry (`occodecs`) and `ocavcdecode` (Annex B and MP4 `avc1`) |
| MP4 / ISOBMFF demuxer | Working: progressive files, `hvcC` configuration, and audio tracks (`mp4a`/`.mp3`, `esds` → `AudioSpecificConfig`, `stsc`/`stsz`/`stco`, AAC priming offset); single-track `hvc1` muxer (`oc_mp4::mux`) used by the encoder |
| Matroska/WebM demuxer (`oc-mkv`) | Working: EBML header/Info (TimestampScale)/Tracks anywhere in the segment, multiple Segments, clusters with SimpleBlock/BlockGroup and Xiph/fixed-size/EBML lacing (per-lace timestamps, Discardable flag), CRC-32 verification, Cues index, path-based `OwnedMovie::open_file`, and a minimal muxer (`oc_mkv::mux`); wired into `ocdecode` (HEVC), `ocvp9decode`, `ocav1decode`, `ocaudio` (AAC/MP3) and `ocprobe` — decodes bit-identically to FFmpeg on generated MKVs (`tests/mkv.ps1`); mutation-tested against corrupted inputs |
| Native player (`ocplay`) | Working: Windows, decodes and displays without FFmpeg or Media Foundation |
| Codec registry (`oc-media`, `oc-codecs`) | Working: platform-neutral `Codec`/`Decoder` traits and the list of shipped codecs; integrations and installers iterate it |
| Media Foundation transform (`oc_mft.dll`) | Working: codec-agnostic `IMFTransform`, registered machine-wide by an elevated `install.ps1 -MediaFoundation`; verified bit exact through the transform and the MF source reader |
| DirectShow filter (`oc_dshow.dll`) | Working: codec-agnostic, one class id per registry entry, bit exact on the 63 clip suite; per-user registration, no admin |
| HEVC encoder | In progress: `oc-hevc-enc` (`ochevcenc`) — parameter sets, CABAC, MPM mode decision and coded residuals with TU splitting (32→16→8); **inter prediction** (`SequenceEncoder` I-B-B-P GOP: fractional-pel ME with QPEL/EPEL interpolation, merge/skip, AMVP/MVD with POC-scaled B-slice candidates, bi-predictive B slices, per-CU SAD mode decision) with Annex B or MP4 output (single-track `hvc1` muxer in `oc-mp4` with signed ctts for reordering); streams decode bit-identically in FFmpeg, libde265 and our decoder (47 dB PSNR at QP20 all-intra; `tests/enc.ps1` 15/15 incl. the 7-frame GOP, 20-frame POC wrap, QP0/QP51, a weighted fade sequence, and a libx265 weightp/weightb stream (flagged luma+chroma weights) decoded differing-0). **Weighted prediction** (per-slice luma gain/offset LSQ fit, denom 0..=7, P single-list and B symmetric both-lists tables, chroma defaults; identity fallback) is implemented; CU partitioning beyond 2Nx2N is next |
| AAC-LC decoder (`oc-aac`) | Working: AAC-LC, ADTS and `AudioSpecificConfig`, 1024/128-sample frames, PNS/TNS/M-S/intensity stereo, short windows, 5.1/7.1 channel ordering; matches FFmpeg to f32 rounding |
| MP3 decoder (`oc-mp3`) | Working: MPEG-1/2/2.5 Layer III, bit exact vs FFmpeg. Header, side info, scalefactors, Huffman with the bit reservoir, requantisation, M/S and intensity stereo, reordering, alias reduction, long/short IMDCT, polyphase synthesis, and LAME gapless trimming. Also decodes Layer I (384 samples/frame, 4-bit allocation, 6-bit scalefactors) and Layer II (allocation tables B.2a-d and MPEG-2, scfsi scalefactors, grouped 3/5/9-level codes, 36/18 slots): Layer II is bit-exact to f32 rounding on the corpus MP2 stream (correlation 1.000000, max diff 7.45e-7 vs FFmpeg's float decoder); Layer I plain stereo decodes and matches FFmpeg's mp1float on the ISO Layer I test vector (mp1-sample.mp1, 32 kHz stereo): correlation 1.000000, max diff 3.27e-5 (float32 rounding); Joint stereo (intensity stereo above bound) is decoded for both layers: Layer I matches mp1float on the ISO test vector (correlation 1.000000, 48 frames); Layer II matches mp2float on a synthetic joint-stereo stream (correlation 1.000000, max diff 2.3e-5). |
| WAVE reader/writer (`oc-wav`) | Working: PCM 8/16/24/32-bit, IEEE float 32/64-bit, `WAVE_FORMAT_EXTENSIBLE`; canonical 16-bit writer |
| HEIF/HEIC still images and sequences (`oc-heif`) | Working: `hvc1`/`hev1`, `av01` (AVIF) and `unci` (uncompressed, incl. `uncC` block packing and Brotli/zlib/deflate generic compression) items, `grid`, `iden` derived images, auxiliary alpha images, compact `mini` (Annex O, incl. HDR metadata and gain-map signalling), `msf1` image sequences, ICC matrix/TRC colour management, `clap`/`irot`/`imir`; RGB/RGBA output to PNG/PPM/raw, built on `oc-hevc`/`oc-av1`; no external codec libraries |
| Android HEIC viewer (`android/`) | Scaffold: framework-Activity app (`org.opencodecs.heicviewer`) that opens `.heic`/`.heif` via VIEW/SEND/SAF and displays `oc-heif` pixels from a hand-rolled zero-dependency JNI bridge (`oc-heic-jni`, workspace-excluded); Rust core host-tested and Android-target type-checked, APK build requires the Android SDK/NDK (see `android/README.md`) and is not yet done |
| AV1 decoder (`oc-av1`) | Working: profiles 0–2, 4:2:0/4:2:2/4:4:4/mono, 8/10/12-bit, intra and inter (compound, wedge, interintra, intra block copy, global/warped motion, OBMC), tiles, loop filter/CDEF/loop restoration/film grain, superres and segmentation; bit exact vs dav1d across the corpus, panic-free on corrupt streams. Wired into the codec registry (`occodecs`, DirectShow/MFT) and `ocav1decode` (`.obu` and MP4 `av01`) |
| VP9 decoder (`oc-vp9`) | Working: profiles 0–3, 4:2:0/4:2:2/4:4:4/4:4:0, 8/10/12-bit, intra and inter (single/compound reference, NEWMV/NEARESTMV/ZEROMV modes, switchable interpolation filters), tiles, segmentation (validated on libvpx cyclic-refresh streams and spliced conforming streams), loop filter, superframes; bit exact vs FFmpeg/libvpx across the corpus including 720p, panic-free on 300 mutation trials. Wired into the codec registry (`occodecs`, DirectShow/MFT) and `ocvp9decode` (IVF and MP4 `vp09`). With AVX2 MC/loop-filter/output packing and parallel tile decoding over shared frame buffers it decodes the 2x2-tile 720p test stream faster than FFmpeg (0.56 s vs 0.66 s minimum wall time, 30 frames); the single-tile 720p stream remains ~2.4x slower than FFmpeg |
| Apple ProRes decoder (`oc-prores`) | Working for 4:2:2/4:4:4 without alpha: frame header (dimensions, 4:2:2/4:4:4 chroma — 10-bit by definition for those codes, no depth byte exists — aspect ratio, colour description, alpha channel type, embedded quantisation matrices, version word and matrix-selection byte resolved by oracle mutation probing) and slice-size table parsing/validation (including the slice-resolution byte), plus DC/AC coefficient reconstruction (signed Exp-Golomb DC prediction with magnitude-categorised diff orders, prev-coefficient-indexed AC level tables with previous-run-length-selected Exp-Golomb run orders, empirical scan-order table, greedy power-of-two slice tiling, dequantisation by slice quantiser and embedded matrices, exact integer inverse DCT (fused dequant input with quantiser mapping, per-format constants and rounding stages) with profile-dependent output saturation). Bit-exact (zero differing samples) on solid-colour oracle streams for Proxy/LT/Standard/HQ 4:2:2 and 4444/4444XQ 4:4:4 at all tested sizes including odd geometries, on all 63 single-coefficient 4:2:2 basis patterns, and on dense clips (`tests/prores.ps1` 24/24, including named rejections for alpha and no-matrix headers and colour-byte regressions). Remaining gaps: alpha planes, profile-default matrices (`headerSize=20` / byte 27 selecting defaults), slice resolutions beyond height 1, interlaced frames and frame versions > 1 are rejected by name; dense encoder streams are bit-exact (differing-0 on dense probe subsets, 27264/27264 and 31808/31808 samples). Not in the codec registry (`oc-media` frames have no alpha plane); `ocproresdecode` (MOV via `oc-mp4`, or raw concatenated frames) drives the crate directly and writes raw planar little-endian `u16` YUV (FFmpeg `yuv422p10le`/`yuv444p10le` layout) |

The HEVC decoder is checked against the JCT-VC conformance streams mirrored in
FFmpeg's FATE suite (`tests/hevc_conformance.ps1`): 186 of 188 decode to the
same bytes as FFmpeg, and FFmpeg gives no pictures for the other two. Ours
decodes both: `EXT_A_ericsson_3`, and `TSUNEQBD_A_MAIN10_Technicolor_2`, whose
luma has 10 bits and chroma 9. Their pictures match the MD5s in the streams.
121 of the 188 carry an MD5 of
every picture and are not cropped, which allows a second check that does not
involve another decoder: all of those pictures match.
That run was made with an equivalent script at one thread and at several, on an
aarch64 build and on an x86_64 one under Rosetta, which has no AVX2; the
PowerShell script has not been run yet.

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

All this was measured on aarch64. The x86_64 build only ran under Rosetta, which
has no AVX2, so its speed on real hardware is not known.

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

## Layout

```
crates/oc-hevc   HEVC decoder: CABAC, prediction, transforms, deblock, SAO
crates/oc-mp4    MP4/ISOBMFF demuxer
crates/oc-aac    AAC-LC decoder: Huffman, scalefactors, TNS, PNS, stereo tools
crates/oc-mp3    MPEG audio (MPEG-1/2/2.5 Layers I, II, III) decoder
crates/oc-wav    RIFF/WAVE reader and 16-bit PCM writer
crates/oc-heif   HEIF/HEIC still-image reader (hvc1/grid) with PNG/PPM output
crates/oc-media platform-neutral types: Frame/Plane, CodecInfo, Config, Codec, Decoder
crates/oc-codecs codec registry: adapters implementing oc-media::Codec, and ALL
crates/oc-mft Media Foundation decoder transform (oc_mft.dll)
crates/oc-dshow DirectShow decoder filter (oc_dshow.dll)
crates/oc-cli    ocdecode, ocprobe, ocpsdump, ocbitdump, ocyuvdiff, ocplay,
                 ocannexb (MP4 to Annex-B), ocslpatch (scaling lists),
                 ocaudio (AAC/MP4/WAV to WAV/raw), ocheic (HEIC to PNG/PPM), ocmp3decode
tests/           regression suite and clip generators (PowerShell)
install.ps1 per-user install; registers every codec the registry reports
uninstall.ps1    removes every registry key and file the install created
```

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

## Architecture

The codec engines are pure Rust and know nothing about Windows:

```
crates/oc-hevc, crates/oc-mp4 pure decoders/demuxer, no platform code
crates/oc-media the contract: Frame, Plane, Config, Codec, Decoder
                and CodecInfo (stable uid, FOURCCs, extensions)
crates/oc-codecs adapters implementing oc-media::Codec, and ALL
crates/oc-mft Media Foundation transform: same registry, IMFTransform
crates/oc-dshow DirectShow integration: walks oc_codecs::all()
install.ps1 shell registration: walks `occodecs --json`
```

Adding a codec is one adapter plus one line: write the decoder crate, add a
module under `crates/oc-codecs/src` that implements `oc_media::Codec` (choose a
stable uid, the FOURCCs it accepts and the extensions it claims), append it to
`ALL`, and run the tests. The DirectShow filter derives its class id from the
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
Incomplete AVC (CAVLC subset) and VVC (intra preview) decoders are not
marked preferred so they never displace a working system or Store decoder.


## Using the decoder

```
ocdecode input.mp4 output.yuv --frames 120 --stats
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

`ocaudio` decodes AAC (ADTS, or the AAC track of an MP4/M4A), MP3 and WAVE
files, and `ocheic` decodes HEIF/HEIC stills. All are dependency-free and use
the same decoder crates the registry and the native player use.

```
ocaudio input.aac output.wav          # 16-bit PCM WAVE
ocaudio input.aac output.f32 --raw    # interleaved little-endian f32
ocaudio input.m4a output.f32 --raw    # MP4 audio, our own demuxer
ocaudio input.wav output.wav          # container/transcode check
ocheic  input.heic output.png         # PNG (default), or .ppm / .rgb
```

Reading audio out of MP4 means parsing the container rather than being handed
an ADTS header, so `ocaudio` takes the `AudioSpecificConfig` from the track's
`esds` descriptor and feeds the samples `stsc`/`stsz`/`stco` describe. It also
subtracts the composition offset an encoder declares on its first sample,
which is the AAC priming run; without that the output carries a silent
1024-sample lead-in and runs one frame longer than a player's.

`oc-aac` covers AAC-LC only. It rejects SBR/parametric stereo, coupling
channels, 960-frame AAC and the Main/LTP/SSR object types by name rather than
decoding them incorrectly. Output channel order follows the WAVE mask
(`FL, FR, FC, LFE, BL, BR, ...`) for the standard 1.0–7.1 layouts.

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

`cargo test --release` runs the unit tests, including the inverse
quantisation with scaling factors, the scaling list tables and derivation
rules from clause 7.4.5, and a round trip of the list writer against the
parser.
The integration tests drive the real COM objects:
`crates/oc-mft/tests/transform.rs` compares every frame the transform emits
with a direct decode, and `crates/oc-mft/tests/source_reader.rs` registers
the transform locally with `MFTRegisterLocal` and proves the Media Foundation
source reader demuxes and decodes a real MP4 through it.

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

## Known gaps

Features that currently return `Unsupported` rather than decoding wrongly:

* HEVC: extended precision processing, more than 12 bits per sample, and
  inter prediction in monochrome and separate-plane pictures. Layers above the base layer (multilayer and 3D
  streams) are skipped
* the screen content PPS extension (the range
  extension's cross-component residual prediction and chroma QP offset
  list are implemented; `tests/ccp.ps1` covers them against libde265 —
  FFmpeg 9.1 hevcdec does not consume the chroma QP offset syntax)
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
* WAVE: only the sample encodings listed above; compressed WAVE formats are
  rejected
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
