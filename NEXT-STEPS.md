We are building open-source media codecs from scratch in Rust in E:\open-codecs.
Work through the remaining items below in order. Commit as you go, on topic
branches where the change is invasive, and merge when the suite is green.

## Ground rules (do not violate these)

1. **Nothing external at runtime, and never copy competitor code.** No
   FFmpeg, libde265, libavcodec, x265, VLC/dav1d or any other codec library
   may be linked, loaded or shelled out to by the decoder, encoder or player.
   Those tools exist only in `.tools/` and `tests/` as oracles to prove our
   output is correct. **Never translate, port or transliterate FFmpeg/libaom/
   dav1d/libde265/x265 source into Rust** — implement from the normative
   specification in our own way. Every new feature is our own implementation.
   Constants that a normative specification requires but does not print may be
   measured from the output of other decoders; document how, and what shows
   that they are right (`docs/dts.md`).
2. **Bit-exactness is the gate.** An optimisation or feature lands only when
   `ocyuvdiff` reports zero differing samples against the reference. A 1-LSB
   error compounds through motion compensation and deblocking into visible
   drift, so "looks close" is never acceptable. Where a competitor fails or
   mis-decodes a file, ours must decode it correctly rather than reproduce the
   failure.
3. **Be faster than the competitors, with measured numbers.** Each codec must
   be benchmarked against the relevant oracle (e.g. dav1d for AV1) and must be
   faster, reporting real measurements — never assumed. Optimise only after
   bit-exactness is established.
4. **No `/tmp`.** The C: drive is short on space. Use `.scratch/` inside the
   repo for throwaway files and delete them when done. Deleting anything
   outside the repo requires asking first.
5. **Verify with more than one oracle where possible.** `dec265` and `ffmpeg`
   disagree occasionally; when they do, determine which is right from the spec
   rather than picking the convenient one.
6. **Keep the README honest.** The status table and the known-gaps list must
   match reality at every commit. If something is only partly done, say so
   there rather than implying it works.
7. **Scripts are PowerShell.** This is a Windows box; run them as
   `powershell.exe -NoProfile -ExecutionPolicy Bypass -File <path>`. Note the
   Bash tool and the PowerShell tool have different permission rules — use the
   dedicated PowerShell tool for registry and PowerShell work.

## Where the project stands

* `crates/oc-hevc` — HEVC decoder: CABAC, intra/inter prediction, transforms,
  deblocking and SAO. Main and Main 10 at 4:2:0, 4:2:2 and 4:4:4, WPP and
  tiles all decode bit-exactly.
* `crates/oc-av1` — AV1 decoder: entropy decoding, intra/inter prediction
  (compound, wedge, interintra, intra block copy, global/warped motion, OBMC),
  transforms, loop filter, CDEF, loop restoration, film grain, superres and
  segmentation. Bit-exact vs dav1d on all 54 libaom test vectors tried and on
  124 clips encoded with libaom and SVT-AV1, with SIMD acceleration and
  frame and tile threads. Registered in `oc-codecs`
  (so DirectShow, MFT and installers pick it up) and decoded by `ocav1decode`
  from `.obu` streams and MP4 `av01` tracks (`oc-mp4` now surfaces the `av1C`
  record). Ground rule 3 is still open: on one
  thread it takes 1.06 to 1.20 times the cycles of dav1d (`docs/details.md`).
* `crates/oc-mp4` — MP4/ISOBMFF demuxer.
* `crates/oc-cli` — `ocdecode`, `ocprobe`, `ocpsdump`, `ocbitdump`,
  `ocyuvdiff`, `ocannexb` (MP4 to Annex-B with our own demuxer), `ocslpatch`
  (splices scaling lists into an SPS or PPS) and `ocplay` (native Win32
  player, no FFmpeg, no Media Foundation).
* install.ps1 / uninstall.ps1 — Windows registration driven by `occodecs --json`: per-user shell associations, Default apps entries and DirectShow keys, plus `-MediaFoundation` elevation for the `HKLM` transform registration.
* `crates/oc-media` — platform-neutral decoder contract: `Frame`, `Plane`,
  `CodecInfo`, `Config`, `Codec` and `Decoder`, plus NV12/P010 conversion.
* `crates/oc-codecs` — codec registry: adapters implementing `oc_media::Codec`
  and `ALL`; `occodecs` lists id, name, class id, FOURCCs and extensions as
  JSON for integrations and installers.
* `crates/oc-dshow` — DirectShow decoder filter (`oc_dshow.dll`) that walks the
  registry: one class id per codec from its stable uid, input subtypes from its
  FOURCCs; verified bit exact through its COM pins on all 63 clips.
* `crates/oc-mft` — Media Foundation transform (`oc_mft.dll`): codec-agnostic
`IMFTransform` built on the same registry, NV12/P010 output, registered with
`MFTRegister`; verified bit exact through COM and through the MF source reader.
* Verified: 4/4 frames of a 2x2 tiled 1280x720 stream bit-exact vs `dec265`;
  4 frames of the 7K Main 10 clip bit-exact at 10 bits; 63/63 regression
  clips (converted with our own `ocannexb`, so `dec265` is the only external
  tool in that path), including 8- and 10-bit 4:2:2 and 4:4:4; 32/32 scaling
list combinations in `tests/scaling.ps1`; 37 unit tests and 8 integration tests.
* Current per-picture cost on the 7K clip: parse 210 ms, deblock 22 ms,
  SAO 29 ms, total 261 ms. Parsing/reconstruction is ~80 % of the time.

## Task 1 — Close the remaining correctness gaps

Each of these currently returns `Error::Unsupported` rather than decoding
wrongly. Add them in this order, because this is roughly the order in which
real-world files hit them.

**1a. Scaling lists. Done.** The 7.3.4 syntax is parsed for both the SPS and
the PPS (including `scaling_list_pred_matrix_id_delta` chains and the 16x16 /
32x32 derivation of 7.4.5), stored as dequant matrices, and applied in
`residual.rs` so that each coefficient is multiplied by its factor instead of
the flat 16. Since no local encoder emits non-flat matrices, `ocslpatch`
splices real `scaling_list_data()` into the SPS or PPS of a stream by
rewriting the RBSP bits and re-parsing the result before writing it, and
`tests/scaling.ps1` checks four list styles on four clips against `dec265`
(32/32 zero differences, with the spec default tables, an all-flat list, one
constant per matrix and prediction chains). The reference picture for the
explicit lists differs from the unscaled one by 171800 samples, so a decoder
that ignored the lists could not pass.

**1b. Chroma formats 4:2:2 and 4:4:4. Done.** `ChromaArrayType` now drives the
picture planes, the intra/inter chroma prediction, the chroma transform tree,
deblocking's chroma grid, SAO's chroma indexing and the residual path. Two
details matter: 7.3.8.9 codes every half of Cb before the first half of Cr in a
4:2:2 block (interleaving them desynchronises CABAC after one block), and 4:2:2
remaps the intra chroma mode through the 35-entry table rather than using the
luma mode. Separate colour planes (`separate_colour_plane_flag`, one 4:4:4
picture split into three monochrome slices) are decoded: each slice codes
only its own plane (`colour_plane_id` selects the component, CU syntax is
the monochrome form), the picture completes after the third plane slice,
and loop filtering runs per plane against that plane's own PicInfo
snapshots. Inter-predicted separate-plane slices are rejected by name.
Validated by `tests/separate.ps1` on hand-built streams (plane 0 a PCM
unit with a known pattern, planes 1/2 intra-skip at the DC fill) with
deblocking both off and on; FFmpeg is not used as the oracle there
because it fills unavailable luma references with 126 instead of the
spec's 128 and mis-decodes the plane-0 PCM slice (libde265 agrees with
128 on the intra planes).

**1c. PCM sample coding. Done.** The `pcm_enabled` path in `coding_unit`
(7.3.8.4 / 8.4.4.4) is implemented: `pcm_flag` is the CABAC terminate bin,
samples follow at a byte boundary (16-bit-lookahead flush alignment) at
the PCM bit depth scaled to the picture bit depth, and the arithmetic
coder restarts afterwards with its context models intact. With
`pcm_loop_filter_disabled_flag` set, deblocking leaves PCM samples
untouched (the neighbour side still filters against them) and SAO
offsets are not applied to PCM samples. No local encoder emits PCM
blocks (x265 and Kvazaar never select the mode), so the test streams are
hand-built by `tests/pcm_gen.py`, a small CABAC encoder that writes one
PCM coding unit per picture; `tests/pcm.ps1` checks four variants
(plain, deblocking on with the loop-filter exemption both ways, and
8-bit PCM in a 10-bit picture) sample-exactly against FFmpeg.

**1d. PPS extension / range extension. Done.** 7.3.2.3.1 is parsed and the
parts that change reconstruction are applied (`log2_max_transform_skip_block_size`
— present in the extension only when transform skip is enabled in the base
PPS, verified against Kvazaar RExt streams — and the SAO offset scales).
Cross-component residual prediction (7.3.8.12/8.6.6: `log2_res_scale_abs_plus1`
+ sign syntax in the transform unit, `ResScaleVal` modification of chroma
residuals from the luma residual) and the chroma QP offset list
(`cu_chroma_qp_offset_flag`/`_idx` in the transform unit, gated by the
slice-header enabled flag and the `diff_cu_chroma_qp_offset_depth` size
rule) are implemented. Validated bit-exact against libde265 on hand-built
streams from `tests/ccp_gen.py` (`tests/ccp.ps1`, 8/8: intra/inter CCP with
positive and negative scales, CQPO with and without slice chroma qp offsets
present); FFmpeg 9.1 hevcdec agrees on the CCP variants once the SPS carries
the FormatRangeExtensions profile, but does not consume the chroma QP
offset syntax at all. The multilayer, 3D and screen content extensions are
rejected by name too: no blanket "pps extension" error remains.

**1e. Robustness, not a feature. Done.** `five_minus_max_num_merge_cand = 5`
leaves no merge candidate, which is a malformed stream, not a missing feature:
it now returns `Error::Decode("max_num_merge_cand is zero")`, with a unit test
that builds the header. The remaining `Unsupported` sites were audited in 1d;
each names the specific syntax it cannot decode.

## Task 2 — Optimise the reconstruction path

Profiling shows parse/reconstruction now dominates (~80 %). Deblocking and
SAO are already threaded and AVX2-accelerated, and the 32-point IDCT is
already using a 32-bit accumulator. The remaining hot spots:

**2a. SIMD intra angular prediction. Done.** Planar rows, DC fill and both
angular orientations are vectorised over 8-sample chunks in `intra.rs`
behind a runtime AVX2 check with identical scalar fallbacks, gated to
blocks of 16 samples and up: below that the chunk dispatch measured
neutral-to-slower on the all-intra clip (min of runs within noise of the
scalar build), so small blocks stay scalar. Validated bit-exact on
all-intra and mixed 720p clips against FFmpeg and the scalar build.

**2b. SIMD 8-tap motion compensation. Done.** The horizontal and vertical
interpolation passes in `motion.rs` are vectorised over 8-sample chunks
with scalar fallbacks at picture edges, keeping the 14-bit intermediate
and the defined rounding. A unit test cross-checks the vectorised
`mc_plane` against an independent scalar reference over every fraction,
both bit depths and out-of-picture vectors. On the 720p mixed clip
`ocdecode --stats` went from parse 28.7 ms to 13.8 ms per picture
(total 33.5 ms to 18.9 ms), output bit-identical.

**2c. Remaining transform work. Checked, nothing to land.** The 4-point
transforms stay scalar (the AVX2 path needs 8 lanes) and a DC-only fast
path was measured and rejected: scanning every block's coefficients for
a DC-only pattern costs more than the AVX2 transform saves (720p clip
min-of-5 wall time 0.79 s without the scan vs 0.85 s with it), because
DC-only blocks are rare next to the dequantised blocks the scan runs on.

**2d. Measure first, then optimise. Done for 2a/2b/2c above.** The
numbers quoted there are `ocdecode --stats` per-picture times on the 720p
clip and min-of-repeated wall-clock runs on the all-intra clip;
bit-exactness (zero differing samples) was the gate for every change.
The README performance table carries the current per-clip figures.
The 4K Main 10 before/after for the SIMD round (parse 119.2 → 105.3 ms
per picture over the first 10 pictures, byte-identical output) is in
the README design notes alongside the earlier 7K table.

## Task 3 — Encoder

In progress, in stages. Stage 1 landed (`crates/oc-hevc-enc`,
`ochevcenc`): a CABAC encoder over the clause-9.3 tables, VPS/SPS/PPS
and slice-header writers, and all-intra CU syntax (64x64 CTBs, implicit
2Nx2N, MPM 0, forced TU32 splits) with every `cbf_* = 0`, so the
reconstruction is pure intra prediction. FFmpeg, libde265 and our
decoder all produce identical pixels for its streams. Stage 2 added
residual coding: per TU the encoder runs the decoder's own intra
prediction on its reconstruction picture, forward-transforms (exact
f64 inverse of the decoder's two-pass map) and quantizes the residual,
codes levels with the full residual syntax (last-sig prefix/suffix in
spec order, coded-sub-block and significant flags, greater1/2, signs,
Rice/Exp-Golomb levels), and rebuilds with the decoder's inverse
transform. Stage 3 added MPM mode decision (best SAD over the CU) and
TU splitting down to 8x8 by an SSE + lambda*nnz decision pass that
applies the chosen path in stream order, including the mode-dependent
angular scans for TU8/TU4 blocks. Verified bit-exact against FFmpeg
and libde265 on gradient and Mandelbrot content (47.1 dB PSNR at QP20
in 38.7 KB, 37.4 dB at QP32 in 18.4 KB, 3 frames 256x256; TU32-only
was 45.2 dB/55.4 KB and 35.1 dB/23.9 KB) and by `tests/enc.ps1`.
Stage 4 (inter) added P slices: `SequenceEncoder` writes an IDR frame followed by P frames predicted from the previous reconstruction (explicit short-term RPS in the slice header, POC counting in display order). Per 64x64 CU, hierarchical integer-pel motion estimation (coarse ±32 search at step 8, even-step refinement; MVs are even whole samples so chroma prediction is an exact copy) competes against the best intra MPM candidate by SAD; inter units code 2Nx2N with AMVP/MVD (single reference at POC-1, so no MV scaling) and the same TU split/residual machinery as intra (SPS inter transform depth raised to 3 to match). Verified bit-exact vs FFmpeg and our decoder on `tests/enc.ps1` (qp20/qp32/mp4/inter I,P,P checks) and a 20-frame Mandelbrot sequence at QP32 (90 KB, MAE 2.4 vs source, POC LSB wrap exercised).
Stage 5 added fractional-pel prediction (separable QPEL/EPEL interpolation mirroring the decoder's `mc_plane`, quarter-sample ME refinement, chroma at eighth-sample fractions), merge/skip mode decision (spatial merge candidates with the decoder's redundancy rules, combined bi-predictive candidates, `CU_SKIP` contexts from neighbour flags, skip on all-zero residuals), and B slices in an I-B-B-P GOP (`SequenceEncoder` buffers two display frames between anchors and emits them as bi-predictive B slices once the next anchor is coded; `finish()` flushes trailing frames as chained P slices). B explicit units choose L0/L1/Bi per CU (`inter_pred_idc` syntax, per-list AMVP with POC-scaled candidates via `scale_mv`), merge lists carry combined candidates, and the SPS now declares reorder depth 2. MP4 output gained a signed (v1) ctts box (`write_hvc1_mp4_with_offsets`, offsets from unwrapped POCs) so reordered streams present correctly. Verified bit-exact vs FFmpeg and our decoder on `tests/enc.ps1` (11 checks incl. gop-annexb/gop-order/gop-types/gop-mp4 at 7 frames, wrap20, qp0, qp51) plus unit tests for fractional taps, a direct fractional-ME winner, true skip frames (decoder skip-flag assertions on identical-to-reconstruction frames) and order-discriminating GOP checks (own-vs-neighbour MAE). Still to do: CU/PU partitioning beyond 2Nx2N, rate control.

Stage 6 added weighted prediction: the PPS signals `weighted_pred_flag`/`weighted_bipred_flag` (Config `weighted`, on by default; CLI `--no-weighted` to opt out, reproducing the pre-stage-6 streams byte-for-byte), and every P/B slice writes a `pred_weight_table` (only non-default entries flagged; chroma entries always default, delta 0). Per slice, a pre-pass collects luma (prediction, original) pairs at the 14-bit stage under per-CU motion estimates and fits gain/offset by least squares; every denominator 0..=7 whose signalled weight fits the spec se(v) range is scored with the exact weighted rounding and kept only when it improves SSE over identity by more than 10%, otherwise the table signals the denom-0 defaults and reconstructs exactly as the unweighted encoder did. P slices fit their single list; B slices fit one symmetric (weight, offset) applied to both lists, so single-list and bi-predictive CUs see the same effective gain/offset. Mode decision rescores inter/merge/bi candidates under the fitted table, and residuals/reconstruction use the weighted prediction the decoder forms. Verified bit-exact vs FFmpeg and our decoder on `tests/enc.ps1` (15 checks incl. a 7-frame fade-in at QP32: 17930 bytes weighted vs 18585 unweighted, MAE 1.285 vs 1.343; plus a libx265 weightp/weightb stream decoded differing-0 on every plane) and unit tests for default-weight identity at denoms 0..=7 (incl. negative offsets), synthetic gain recovery (single and bi), table round-tripping through the decoder parser, and 10-bit offset scaling. Cross-checking libx265 weighted streams also fixed latent decoder derivation bugs in `parse_pred_weight_table` (7.4.7.3): flagged weights are offsets from the default `(1<<denom)` (libx265 signals -65 at denom 7 for a 0.5 gain), chroma offsets subtract the signalled weight scaled by `1<<((bd-1)-chroma_denom)` and clip to the spec range, chroma denom clips to 0..7, table presence keys off ChromaArrayType (separate colour planes => 0), and out-of-range denoms/weights are rejected by name; derived offsets are scaled in the parser so single- and bi-predictive paths consume them consistently at 8- and 10-bit depth. Still to do: CU/PU partitioning beyond 2Nx2N, rate control.

## Task 3b — Windows integration surface

**DirectShow filter. Done, and codec-agnostic.** `crates/oc-dshow` builds
`oc_dshow.dll`, a real decoder filter: `IBaseFilter`/`IMediaFilter`/`IPersist`
on the filter, `IPin` plus `IMemInputPin` on the input, `IPin` on the output,
our own allocator when the renderer does not supply one, `hvcC` and Annex B
extradata, and NV12/P010 output. It does not name a codec: `DllGetClassObject`
and `DllRegisterServer` loop `oc_codecs::all()`, derive each class id from the
codec uid and each input subtype from the FOURCC list, so a new codec in the
registry is a new filter instance with no change here. `regsvr32 /s` registers
every codec per user under `HKCU\Software\Classes` (no admin); `IFilterMapper2`
registration needs `HKLM`, so it only succeeds from an elevated prompt and is
reported in `OC_DSHOW_LOG` when it does not. `crates/oc-dshow/tests/pipeline.rs`
drives the pins with a stub upstream and a capturing renderer, and
`tests/registry.rs` creates the registered classes through COM: 63/63 clips
decode bit exact, for Annex B and `hvcC` extradata and for 8-bit NV12 and
10-bit P010 output. Remaining work:

**Media Foundation transform. Done, and codec-agnostic.** `crates/oc-mft`
builds `oc_mft.dll`, an `IMFTransform` around the same decoder core: input
types from the codec's FOURCCs (`MFVideoFormat_HEVC`, `MFVideoFormat_HEVC_ES`
and any custom FOURCC), NV12 and P010 output, and length-prefixed and Annex B
samples. Its `DllRegisterServer` writes the class keys and calls `MFTRegister`
in `MFT_CATEGORY_VIDEO_DECODER` for every codec in `oc_codecs::all()`.
Media Foundation does not enumerate the `HKCU` transform keys a per-user
install can write, so this half needs an administrator; `install.ps1
-MediaFoundation` self-elevates and runs it. `crates/oc-mft/tests/transform.rs`
checks the COM object and every frame against a direct decode, and
`crates/oc-mft/tests/source_reader.rs` registers the transform locally and
plays a real MP4 through the Media Foundation source reader bit exactly.

Remaining work:

* **D3D11 aware transform.** The MFT is synchronous and software only, with
  no `MF_SA_D3D11_AWARE` and no DXVA; applications that insist on a hardware
  decoder will ignore it or reject HEVC outright.
* **Variable frame rate timestamps. Done (with a caveat).** Both
  integrations now carry the upstream sample times through to the
  output samples instead of synthesising a constant frame duration:
  the MFT queues (time, duration) per input sample, DirectShow queues
  the splitter's media times, and each output picture consumes the
  next pair (clamped monotonic, synthesis fallback when the source
  provides no times).  Times are assigned in decode order, so with
  B-frame reordering they are shifted by the reorder depth; exact
  presentation timestamps would need timestamp plumbing through the
  oc-media codec interface.

**Elevated installer. Done.** `install.ps1 -MediaFoundation` relaunches
itself with `Start-Process -Verb RunAs` and runs `regsvr32 oc_mft.dll`, so the
Media Foundation keys land in `HKLM`; `uninstall.ps1` reverses it. The
DirectShow half still installs per user without admin.

## Task 4 — Further codecs

**AAC-LC, WAVE and HEIF still images. Done.** Three new dependency-free crates:

* `crates/oc-aac` — AAC-LC decoder (ADTS and `AudioSpecificConfig`), 1024/128
  sample frames, all eleven spectral codebooks, scalefactors, pulse, TNS, PNS,
  mid/side and intensity stereo, short windows, and the standard 1.0–7.1 output
  channel order. Verified blackbox against FFmpeg on 20 fixtures (mono/stereo,
  noise, sweeps, tones, 8k–96k, forced PNS/TNS/IS/MS, short windows, 3 s
  twoloop, 5.1, 3.0/4.0/5.0): correlation 1.0, RMSE ≤ 5e-7 (f32 rounding).
  SBR/parametric stereo, coupling channels, 960-frame AAC, Main/LTP/SSR and
  PCE-defined layouts are rejected by name. The 7.1 order is spec-derived but
  not oracle-verified (FFmpeg's ADTS muxer refuses `channelConfiguration > 7`).
* `crates/oc-wav` — RIFF/WAVE reader (PCM 8/16/24/32, IEEE float 32/64,
  `WAVE_FORMAT_EXTENSIBLE`) and a canonical 16-bit writer.
* `crates/oc-mp3` — MPEG-1/2/2.5 Layer III decoder: header and side info, the
  bit reservoir, MPEG-1 and MPEG-2 scalefactor coding, all 16 Huffman codebooks
  with `linbits` and the count1 quadruples, requantisation, M/S and intensity
  stereo, short-block reordering, alias reduction, long/short IMDCT over a
  folded 9-value overlap, the polyphase synthesis filterbank, frame
  resynchronisation, and LAME/Xing gapless trimming. Bit exact vs FFmpeg on a
  synthetic matrix and on the corpus. Layer I and Layer II are decoded too:
  Layer II is bit-exact to f32 rounding on the corpus MP2 stream; Layer I plain
  stereo matches FFmpeg mp1float on the ISO Layer I test vector (correlation
  1.000000, max diff 3.27e-5, f32 rounding). Joint stereo (intensity stereo above
  bound) decodes for both layers and matches FFmpeg (correlation 1.000000).
* `crates/oc-heif` — HEIF/HEIC still and sequence reader (`hvc1`/`hev1`,
  `av01`, `unci` incl. `uncC` block packing and RFC 7932 Brotli/zlib/deflate
  generic compression, `grid`, `iden`, auxiliary alpha, `msf1` image
  sequences, `mini` Annex O incl. HDR metadata and gain-map signalling,
  ICC matrix/TRC colour management; `irot`, `imir`, `clap`) built on
  `oc-hevc`/`oc-av1`, with a from-scratch PNG encoder (stored deflate) and
  PPM/raw RGB output. YUV-to-RGB matches the ISO/IEC 23008-12 colour
  conversion pipeline; bit-exact against libheif across the HEIC corpus.
  Remaining HEIF gaps: gain-map tone-mapping application (not implemented;
  `mini_metadata()` exposes the HDR/gain-map metadata and the main image
  is decoded), multi-Y block packing (rejected by name), LUT-based ICC
  profiles (rejected by name).

**MP3 (MPEG-1/2/2.5 Layer III). Done.** `crates/oc-mp3` is a dependency-free
decoder covering the header, side info, MPEG-1 and MPEG-2 scalefactor coding,
all 16 Huffman codebooks with the bit reservoir, requantisation, M/S and
intensity stereo, short-block reordering, alias reduction, long and short
IMDCT, and the polyphase synthesis filterbank. Bit exact against FFmpeg on a
synthetic matrix (mono/stereo at 32/64/128/192 kbps, zero differing samples
over 1,156 frames) and on the corpus at 120–125 dB SNR. On top of that it
reads the LAME/Xing gapless tag and trims exactly what the encoder asked for,
including the 529-sample filterbank delay. One corpus stream is bit exact in
16,829 of 16,835 frames; its other six frames carry `part2_3_length` values
that over-claim the frame, which FFmpeg repairs with a private rewind the
standard does not define, so that file is held to a bounded check instead.
Two further corpus files are damaged on purpose and decode until the frame
chain breaks, and one is Layer II and now decodes.

**Matroska/WebM demuxing. Done.** `crates/oc-mkv` is a dependency-free EBML
demuxer: header/Info/Tracks parsing, cluster walking with
SimpleBlock/BlockGroup decoding and Xiph/fixed-size/EBML lacing,
TimestampScale-based presentation timestamps, and a sample API mirroring
`oc-mp4`. Wired into `ocdecode` (HEVC via CodecPrivate hvcc), `ocvp9decode`,
`ocav1decode` and `ocaudio` (AAC/MP3), selected by EBML magic bytes.
`tests/mkv.ps1` generates MKVs with FFmpeg (HEVC/VP9/AV1/AAC/MP3) and checks
our decoders against FFmpeg's decode (video bit-identical; audio aligned
past encoder delay). Follow-ups since: per-lace timestamps and the
Discardable flag, multiple Segments and Tracks-after-Cluster handling,
CRC-32 verification (little-endian element values), a mutation-fuzz
regression test (found and fixed saturating timestamp arithmetic), a Cues
index with seek-by-time helper, path-based `OwnedMovie::open_file`,
`ocprobe` MKV listings, and a minimal muxer (`oc_mkv::mux`, one cluster per
sample + keyframe cues) whose output FFmpeg decodes bit-identically.

New CLI tools: `ocaudio` (AAC/WAV to WAV or raw f32), `ocheic` (HEIC to
PNG/PPM/RGB) and `ocmp3decode` (MP3 to WAV or raw f32). `steps.md` records the
plan to extract the shared ISOBMFF box parsing into an `oc-isobmff` crate.

**DTS and DTS-HD. Done.** `crates/oc-dts` decodes the core, XCH, XXCH, X96,
XBR and the lossless extension from ETSI TS 102 114, `ocaudio` and `ocprobe` read it
from raw, WAVE, Matroska, MP4 and MPEG-TS files, and `tests/dts.ps1` compares the FATE
samples with FFmpeg. On one thread of an M2 it takes 45 to 64 % of FFmpeg's time.
Lossless output is exact on all public streams, up to 192 kHz. Open (`docs/dts.md`):
DTS Express, whose tables are not published; the height channels and objects of
DTS:X; 384 kHz; the player; speed on a real x86_64 CPU.

**MPEG-TS demuxing. Done.** `crates/oc-ts` is a dependency-free ISO/IEC
13818-1 demuxer: 188-byte transport packets, bare or in M2TS, PAT/PMT (including PMT packets
that precede their PAT), PES reassembly, adaptation fields (discontinuity,
random access, PCR/OPCR, splicing, private data, extension), 33-bit PTS/DTS
and 27 MHz PCR unwrapping, multiple programs, registration descriptors and
private-data classification for AVC/HEVC/VP9/AV1/DTS. The sample API mirrors
`oc-mkv`/`oc-mp4`, but samples own their payload bytes because a PES spans
non-contiguous packets. Wired into `ocdecode`, `ocavcdecode`, `ocvp9decode`,
`ocav1decode`, `ocaudio` and `ocprobe` by sync-byte sniffing, and into
`oc-codecs` (`for_mpegts` / `for_mpegts_track`). `tests/ts.ps1` generates TS
files with FFmpeg and checks HEVC/AVC/VP9/AV1 video bit-exactly and AAC/MP3
audio aligned within 1e-4, plus `ocprobe` and 192-byte M2TS packets and named
rejections for 204-byte Reed-Solomon framing, truncated packets and AC-3. Limit: 204-byte framing
and scrambled streams are rejected by name.

**Apple Lossless and CAF. Done.** `crates/oc-alac` decodes 16, 20, 24 and 32 bits
and one to eight channels to exact integers, from the description of the format in
the Audio Formats Reference of Python Audio Tools and Apple's text about the magic
cookie. What these leave open was found out by writing streams with odd headers and
asking CoreAudio; `tests/crafted.rs` keeps the answers. Every stream of a matrix over
encoders, containers, depths, rates, channels, lengths and content gives the original
PCM. `crates/oc-caf` reads CAF files, with every channel layout. `oc-mp4` knows the `alac`
entries of iTunes and QuickTime, edit lists, compressed movie headers (`cmov`) and
fragmented files, and `oc-mkv` unpacks `ContentEncodings`. MP4, Matroska and CAF files that were cut off or damaged play as far as
they are there; `ocaudio` puts silence where a packet is damaged, says so and ends with
exit code 3. It reads these files packet by packet. `ocaudio` writes a WAVE file of the stream's depth and
`ocprobe` lists the format; `tests/alac.ps1` is the oracle test. On one thread of an M2
it takes 57 to 76 % of the time of CoreAudio and 37 to 43 % of FFmpeg's
(`docs/details.md`). What is open is in Task 5.

**AVI demuxing. Done.** `crates/oc-avi` is a dependency-free RIFF/AVI
demuxer: `hdrl` (`avih`, `strl`/`strh`/`strf`, optional `strn`, OpenDML
`dmlh`), `movi` chunks including `LIST 'rec '` groups and odd-byte padding,
`idx1` offset/keyframe resolution (trying the `movi` fourcc, data and list
bases, then chunk order), video FOURCC and audio WAVEFORMATEX/extensible
codec mapping, video/audio extradata, and per-stream nanosecond timestamps
from `dwScale`/`dwRate` with byte-accumulated PCM timing. The sample API
mirrors `oc-mkv`/`oc-mp4` (`Movie::open`, `OwnedMovie::open_file`, borrowed
payloads, `video_track`/`audio_track`, `track_index`,
`sample_at_or_after`). Wired into `ocdecode` (HEVC), `ocavcdecode`,
`ocvp8decode`, `ocvp9decode`, `ocav1decode`, `ocaudio` (AAC/MP3/MPEG/PCM/
float) and `ocprobe`, and into `oc-codecs` (`for_avi_codec` /
`for_avi_track`). `tests/avi.ps1` generates AVI files with FFmpeg and checks
HEVC/AVC/VP8/VP9/AV1 video bit-exactly, PCM audio bit-exactly and AAC/MP3
audio sample-for-sample to f32 rounding, plus `ocprobe` and named rejections
for MJPEG, AC-3, OpenDML `AVIX`, RF64 and truncation. Limit: RF64, `AVIX`
segments and `indx`/`ix##` indexes are rejected by name; uncompressed AVI
video is parsed but not decoded by the CLIs.

**Vorbis I decoder. Done.** `crates/oc-vorbis` is a dependency-free Vorbis I
decoder written from the specification: Ogg framing (RFC 3533) with page
CRC-32 and `continued`-flag validation, packet reassembly across pages and
chained streams, identification/comment/setup headers, Huffman codebooks
(scalar and VQ lattice), floor 1 curve synthesis, residue formats 0/1/2,
channel coupling, FFT-factored inverse MDCT (from the spec's cosine kernel)
with the Vorbis window and mixed-block overlap-add, granule-position tail
trimming, and Matroska `A_VORBIS` packed headers. Bit-exact to f32 rounding
against FFmpeg's libvorbis oracle (correlation 1.000000, max diff ≤ 3.6e-7)
on mono, stereo and 3.0/quad/5.0/5.1/6.1/7.1, 8–48 kHz, quality 0–9, silence,
clicks, sweeps and noise. Measured faster than FFmpeg's decoder on a 30 s
stereo 44.1 kHz file (0.20 s vs 0.72 s, release build). Wired into
`ocvorbisdecode` (WAVE output via `oc-wav`), `ocaudio` (Ogg and Matroska
`A_VORBIS`, with `DiscardPadding` tail trimming; `CodecDelay` is the Vorbis
seek pre-roll and is not trimmed) and `ocprobe` (granule lookup by logical
stream serial). `oc-mkv` now parses BlockGroup `DiscardPadding` as a signed
value. Floor type 0 (LSP) with a non-zero amplitude, multiplexed Ogg streams
and chained streams with differing parameters are rejected by name.
`tests/vorbis.ps1` runs the oracle comparison and the
Ogg/WAVE/Matroska/ocprobe checks. Limit: the encoder side is out of scope;
floor 0 is rejected by name (the spec notes it was unused by encoders after
beta 4).

**Android HEIC viewer (`android/`). Scaffold.** A framework-only
Android app opens `.heic`/`.heif` via VIEW/SEND/SAF intents and shows
`oc-heif` pixels through the workspace-excluded `oc-heic-jni` crate
(hand-rolled JNI, packed RGBA, named unsupported-tail errors). The Rust
core is host-tested and checks for `aarch64-linux-android`; next step
is building the APK and smoke-testing on a device/ emulator with the
Android SDK/NDK (exact steps in `android/README.md`) — that build has
not happened yet, so treat the app as unproven on-device.

AV1 decodes correctly (`crates/oc-av1`, above, merged and wired into the
registry) but is still slower than dav1d on one thread. Most of its time goes
to reading coefficients at high bitrates and to motion compensation at low ones.
VP8 (`crates/oc-vp8`) is faster than FFmpeg on an Apple M2 with one thread and
with eight, and decodes all 61 public test vectors (`docs/details.md`). Still
open: a comparison of its speed on an x86_64 processor.
VP9 is done (`crates/oc-vp9`, merged and wired into the registry):
full intra/inter decoding bit-exact vs FFmpeg/libvpx across the corpus
(keyframes, GOPs, tiles, 4:2:2/4:4:4/4:4:0, 10/12-bit, lossless, odd
sizes, error-resilient and non-parallel (probability-adapting)
streams, lag/altref/superframe streams, 720p), plus `ocvp9decode` for
IVF and MP4 `vp09`. Segmentation is validated against libvpx
cyclic-refresh (`-aq-mode cyclic`) streams, which carry map/temporal
updates and feature data, plus spliced conforming streams for the
ALT_Q/ALT_L paths. Performance: ~2.4x slower than
FFmpeg on the 720p/60-frame stream (min of interleaved runs; shared-VM
noise is ±20% run to run) after byte-state bool decoding, unrolled
token-tree decoding, LF prefix-sum wide filters with lazy line
gathers, plane-parallel execution, AVX2 motion compensation and
loop-filter chunks (both passes), and parallel multi-tile decoding
(band-parallel with shared frame buffers: forks write disjoint tile
rectangles into Arc-shared planes and mode arrays instead of cloning
the frame per tile).  On the 2x2-tile 720p stream that took the tiled
case from ~1.3x slower than FFmpeg to faster than FFmpeg (0.56s vs
0.66s minimum wall time for 30 frames, same box, interleaved runs).
Single-tile follow-up (phase timers over the 60-frame stream:
prediction ~42% of CPU, loop filter ~20%, IDCT ~15%, tokens ~14%):
AVX2 plane-write in `predict_inter` (scalar loop 248ms -> ~115ms
CPU), tap-vector hoisting + 16-wide unroll in both subpel filter
passes (paired A/B median 0.90x wall), division-free dequantization
when `dq_denom == 1`, and skipping dequantize/IDCT/reconstruct for
all-zero transform blocks (IDCT CPU 214ms -> ~145ms). All changes
bit-exact on the single-tile and 2x2-tile 720p streams. Absolute
vs-FFmpeg ratios on this shared VM swing with load (FFmpeg itself
varies 2-3x run to run), so paired old/new ratios are the reliable
signal; the remaining hot spots are the subpel filters, IDCT and
loop filter.
Reuse the CABAC arithmetic coder where the syntax
allows, and keep `oc-hevc` untouched by extracting genuinely shared pieces (bit
reader, YUV plane handling, the player) into a common crate at that point.

## Task 5 — Later: not supported yet

What was left out on purpose. Each is an error by name today, is named in the output, or
is a cost that is known. Take them up as features of their own.

### Apple Lossless and the containers (#58)

**Can be done as it is**

* **The player.** ALAC sound in `oc-player`, for MP4, QuickTime and Matroska, once the
  photos app is merged.
* **Reading packet by packet.** `ocaudio` still loads MP3, Ogg, AVI and MPEG-TS files
  whole. Ogg first needs a reader in `oc-vorbis` that gives packets one by one.
* **Damage that still decodes.** ALAC has no checksum, so a changed packet can become
  wrong sound without a message. Clusters of Matroska files often have a CRC-32, which
  `ocaudio` could check while it reads, and then warn. MP4 has nothing of the kind.
* **Matroska tracks packed with bzlib or lzo1x.** Both need a decompressor of our own, with
  a limit on the output like `oc-inflate`. RFC 9559 advises against them, so old files
  only.
* **MP4 files that were cut off before their `moov`.** Nothing says where the samples
  are. For H.264 and HEVC they could be found by their lengths and headers, with the
  parameter sets from a good file of the same camera; for ALAC by trying packets with
  a given cookie. This is repair, so a tool of its own and never a silent guess.

**Needs material first**

* **Encrypted files** (`cenc` and the like in MP4, `ContentEncryption` in Matroska). Only
  with a key that the user gives, and never around a protection. Needs the text of ISO/IEC
  23001-7 and test files with known keys.
* **ALAC with program config or coupling elements before the last channel, and packets of
  more than 4096 samples.** CoreAudio refuses them, no description says what they mean,
  and no encoder is known to write them. Needs a real file or a description.
* **`cmov` with a method other than zlib.** Needs a description and a file.

**Needs a machine**

* `tests/alac.ps1` with PowerShell, and the speed on a real x86_64 CPU.

### DTS and DTS-HD (#62)

`docs/dts.md` has the details and comes with that PR.

**Can be done as it is**

* **The player.** DTS sound in `oc-player`, once the photos app is merged, and cutting it
  in the editor of the app.
* **MPEG-TS packet by packet.** `oc-ts` reads the whole file: 205 MB for one of 66 MB, where
  the other containers need 3 to 5. A reader that gives packets one by one helps every
  codec in MPEG-TS, not only DTS.
* **Dynamic range and downmix.** The values in the stream are read and not applied. Both as
  options, off by default, so that the output stays exact.
* **More than one audio asset or presentation.** Only the first is decoded. `ocprobe` could
  list them, and `ocaudio` could take a choice.

**Needs tables, a description or a file first**

* **DTS Express (LBR).** The standard does not print its tables. They would have to be
  measured like the other constants, if that is possible at all, and checked without a
  decoder.
* **Height channels and objects of DTS:X.** The channel bed plays and the output says that
  there is more. No public text describes them.
* **All of 352.8 and 384 kHz.** Only the lowest of four frequency bands is decoded, as 88.2 or
  96 kHz. How the four are joined is not in the standard, and there is no sample.
* **LFE channel at 128 times its rate in lossless streams.** It decodes, but without a
  sample nobody knows whether it is exact, so `Frame::lossless` is false.
* **Rare forms, rejected by name.** In the core: partial subsubframes, user defined
  arrangements, those above five channels, and revisions above 7. In the extensions: XCH
  with more than one channel and X96 revisions above 8. In lossless streams: more than 24
  bits or 32 channels, channel sets of different rates or widths, no speaker mask, and a
  syntax version above 1. No sample of any of them is known.

**Cannot be solved by the decoder alone**

* **Damage that still decodes.** Most DTS sound data has no checksum, so a changed unit can
  become wrong sound without a message. The CRC-32 of Matroska clusters would help here
  too.

**Needs a machine**

* `tests/dts.ps1` with PowerShell, the speed on a real x86_64 CPU, a second decoder to compare
  Master Audio with, and a real file with a `dtsc`, `dtsh`, `dtsl` or `dtse` entry.

### FLAC (#69)

`docs/details.md` has the details and comes with that PR. Everything in RFC 9639 decodes, so
nothing of the format itself is open.

**Can be done as it is**

* **The player.** FLAC sound in `oc-player`, once the photos app (#37), which rewrites that
  crate, is merged. `oc_flac::Reader::seek` and `oc_ogg::seek` are there for it.
* **WAVE files over 4 GiB.** `ocaudio` ends with an error there, for every codec. `RF64` (EBU Tech
  3306) has room for more. It belongs into the one place that writes the files of all codecs,
  after the PRs that change it now.

**Needs a machine**

* `tests/flac.ps1` with PowerShell, and the speed on a real x86_64 CPU.

### Opus and Ogg (#70)

**Can be done as it is**

* **The player.** Opus and Vorbis sound in `oc-player`, once the photos app is merged.
* **MPEG-TS packet by packet.** `oc-ts` loads the whole file; the sound of Opus is already
  written packet by packet. One reader in `oc-ts` helps every codec.
* **SILK sample by sample like libopus at 48 kHz.** RFC 6716 (4.2.9) leaves the filter from
  the rate of SILK to 48 kHz to the decoder, and ours is another one, 48 dB apart. To be
  equal, its coefficients and integer steps would have to come from the source in the
  appendix. That is a decision about ground rule 1, not a missing feature: the samples
  before the filter are right, and all official vectors pass.
* **Loudness tags.** `R128_TRACK_GAIN` and `R128_ALBUM_GAIN` are not applied, as in other
  decoders. They could be an option, off by default.

**Needs a description or a file first**

* **Opus in CAF with more than two channels.** No text says where the mapping of the
  channels would be, and CoreAudio refuses such files.
* **The final text of Opus in MPEG-TS.** Only the draft 0.1.3 is public; the files of FFmpeg
  follow it.
* **A real file with mapping family 3** (ambisonics with a matrix). It decodes, but no
  encoder here writes it, so it is only tested against the formulas of RFC 8486.

**Needs a machine**

* `tests/opus.ps1` with PowerShell, and the speed on a real x86_64 CPU.

### AC-3 and E-AC-3 (#71)

**Can be done as it is, once #69 is merged**

* **A change of the sample rate inside a file.** What follows is silence now, as a WAVE file
  has one rate. #69 writes another file when the format changes, and AC-3 can use the same.
  Not done here, because it would be the same change to the same lines twice.

**Needs material first**

* **Objects of Dolby Atmos.** `oc-ac3` plays the channel bed and says that there is more.
  How the objects are packed is in ETSI TS 103 420, but not how a player places them in a
  room, and neither FFmpeg nor CoreAudio's `AudioConverter` gives output to compare with. It
  needs a reference rendering of a public stream.
* **Half sample rates of E-AC-3 (24, 22.05 and 16 kHz).** They decode, but no public stream,
  no encoder and no other decoder was found, and the current edition of the standard has
  dropped them. The decoder takes whichever of two bit allocations gives a valid frame. One
  real stream would settle it.
* **Angle and chaos of enhanced coupling.** Editions up to V1.3.1 describe them; V1.4.1
  makes the fields reserved, and CoreAudio ignores them, as `oc-ac3` does. No public stream
  uses enhanced coupling, so nobody knows whether one has them.

**Cannot be solved by the decoder alone**

* **Mixing of two programmes**, such as a description for the blind into the main sound.
  `ocaudio --programme` decodes either. The levels are in the stream, but the two often come
  in separate streams, and nothing here plays two at once.
* **A choice of the voices of karaoke streams.** All channels come out, and the stereo mix
  is the one of the standard's Annex C. Anything more is a control of a player, which that
  annex leaves open.

**Needs a machine**

* **Speed on a real x86_64 processor.** The output is checked under Rosetta, with and
  without AVX2. Its speed there says nothing.
* **The player.** `oc-player` does not play AC-3 yet. PR #37 rewrites it at the moment;
  after that, `oc_cli::sound::open` gives it the samples. Playing on Windows has to be tried
  on Windows.

## Definition of done for each item

* Feature works, or the specific unsupported case fails with a precise error.
* `ocyuvdiff` reports zero differences on every affected clip, and the
 regression suite is green (currently 63/63; add a clip for the new feature —
  `tests/bgen.ps1` generates them, and it must skip gracefully when an encoder
  is unavailable rather than failing).
* Unit tests cover the tricky invariant, not just the happy path.
* README status table, performance table and known-gaps list updated.
* Committed with a message that explains *why*, and that records any spec
  clause the change depends on.

Start with Task 1a (scaling lists), and tell me before starting Task 3, since
the encoder changes the shape of the repository.
