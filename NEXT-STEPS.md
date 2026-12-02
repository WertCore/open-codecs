We are building open-source media codecs from scratch in Rust in E:\open-codecs.
Work through the remaining items below in order. Commit as you go, on topic
branches where the change is invasive, and merge when the suite is green.

## Ground rules (do not violate these)

1. **Nothing external at runtime.** No FFmpeg, libde265, libavcodec, x265 or
   any other codec library may be linked, loaded or shelled out to by the
   decoder, encoder or player. Those tools exist only in `.tools/` and
   `tests/` as oracles to prove our output is correct. Every new feature is
   our own implementation.
2. **Bit-exactness is the gate.** An optimisation or feature lands only when
   `ocyuvdiff` reports zero differing samples against the reference. A 1-LSB
   error compounds through motion compensation and deblocking into visible
   drift, so "looks close" is never acceptable.
3. **No `/tmp`.** The C: drive is short on space. Use `.scratch/` inside the
   repo for throwaway files and delete them when done. Deleting anything
   outside the repo requires asking first.
4. **Verify with more than one oracle where possible.** `dec265` and `ffmpeg`
   disagree occasionally; when they do, determine which is right from the spec
   rather than picking the convenient one.
5. **Keep the README honest.** The status table and the known-gaps list must
   match reality at every commit. If something is only partly done, say so
   there rather than implying it works.
6. **Scripts are PowerShell.** This is a Windows box; run them as
   `powershell.exe -NoProfile -ExecutionPolicy Bypass -File <path>`. Note the
   Bash tool and the PowerShell tool have different permission rules — use the
   dedicated PowerShell tool for registry and PowerShell work.

## Where the project stands

* `crates/oc-hevc` — HEVC decoder: CABAC, intra/inter prediction, transforms,
  deblocking and SAO. Main and Main 10, 4:2:0, WPP and tiles all decode
  bit-exactly.
* `crates/oc-mp4` — MP4/ISOBMFF demuxer.
* `crates/oc-cli` — `ocdecode`, `ocprobe`, `ocpsdump`, `ocbitdump`,
  `ocyuvdiff`, `ocannexb` (MP4 to Annex-B with our own demuxer), `ocslpatch`
  (splices scaling lists into an SPS or PPS) and `ocplay` (native Win32
  player, no FFmpeg, no Media Foundation).
* `install.ps1` / `uninstall.ps1` — per-user Windows codec registration.
* Verified: 4/4 frames of a 2x2 tiled 1280x720 stream bit-exact vs `dec265`;
  4 frames of the 7K Main 10 clip bit-exact at 10 bits; 59/59 regression
  clips (converted with our own `ocannexb`, so `dec265` is the only external
  tool in that path); 32/32 scaling list combinations in `tests/scaling.ps1`;
  21 unit tests.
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

**1b. Chroma formats 4:2:2 and 4:4:4, and separate colour planes.**
`chroma_format_idc` is currently assumed to be 1. Generalise the picture
planes, the intra/inter chroma prediction, the transform tree for chroma,
deblocking's chroma grid, SAO's chroma indexing, and the residual path so
`ChromaArrayType` (0, 1, 2, 3) drives the geometry. `separate_colour_plane`
needs `colour_plane_id` to select which plane a slice writes. This is the
largest item; treat it as its own branch and keep 4:2:0 bit-exact throughout.

**1c. PCM sample coding.** `pcm_enabled` path in `coding_unit` (7.3.8.4 /
8.4.4.4): `pcm_flag`, byte alignment, raw `pcm_sample_luma/chroma` reads, and
the rule that a PCM block terminates the CABAC substream context updates while
skipping the transform, deblocking and SAO for that block. Reconstruct raw
samples with the right bit depth (Main 10 reads 10-bit PCM values).

**1d. PPS extension / range extension.** `param.rs:952` rejects any PPS
extension. Parse the range extension (7.3.2.3.1) and support at least the
parts that change decoding: extended precision, chroma QP offset lists,
cross-component prediction, and `transform_skip_rotation`. Anything genuinely
inapplicable should stay a clear `Unsupported` error naming the specific flag,
not a blanket "pps extension".

**1e. Robustness, not a feature.** `slice_header.rs:322` returns
`Unsupported("zero merge candidates")`. That is a *malformed* stream, not an
unsupported feature — reclassify it as an `Error::Decode`/invalid-bitstream
error so a corrupt file reports corruption rather than a missing capability.
Audit the other `Unsupported` sites for the same confusion.

## Task 2 — Optimise the reconstruction path

Profiling shows parse/reconstruction now dominates (~80 %). Deblocking and
SAO are already threaded and AVX2-accelerated, and the 32-point IDCT is
already using a 32-bit accumulator. The remaining hot spots:

**2a. SIMD intra angular prediction.** `intra.rs` is 376 lines and has no
`is_x86_feature_detected!` anywhere — it is entirely scalar. Angular
prediction is a per-sample gather with a shift, which vectorises well for the
common sizes (8/16/32). Do planar and DC first (they are the most common in
flat regions), then the angular modes. Follow the existing pattern: a scalar
reference, an AVX2 kernel behind a runtime feature check, and a unit test that
cross-checks them.

**2b. SIMD 8-tap motion compensation.** `motion.rs` is 920 lines, also fully
scalar. The luma 8-tap filter (`hpel`/`qpel` interpolation) is the single
heaviest arithmetic in P/B pictures at these resolutions. Vectorise the
horizontal and vertical passes. Note the intermediate needs enough precision
for bit-exactness: keep the 14-bit intermediate and the defined rounding, and
prove it with a test rather than assuming.

**2c. Remaining transform work.** Check whether the 4-point and 8-point
inverse transforms and the DC-only fast path still cost meaningful time; add a
dedicated DC-only path if they do.

**2d. Measure first, then optimise.** Run `--stats` before and after, and put
the real before/after numbers in the README performance table. Do not claim a
speedup you have not measured, and do not land a change that trades
bit-exactness for speed.

## Task 3 — Encoder

Not started at all. Build `crates/oc-hevc-enc` decoding's inverse: intra
prediction and mode decision, motion estimation with at least a diamond and
full search, quantisation, CABAC encoding, and slice/NAL packaging into the
existing MP4 muxer path (which also needs writing — `oc-mp4` is demux-only).
Aim first for a conformant all-intra Main profile stream that *our own
decoder* round-trips, then add inter. Rate-distortion optimisation is a later
step; correctness and conformance come first. Verify against a real decoder
(`dec265` and `ffmpeg`) — an encoder that only our decoder accepts is not
finished.

## Task 4 — Further codecs

Only after the HEVC decoder is feature-complete. AV1 or VP9 next, then AAC for
the audio side. Reuse the CABAC arithmetic coder where the syntax allows, and
keep `oc-hevc` untouched by extracting genuinely shared pieces (bit reader,
YUV plane handling, the player) into a common crate at that point.

## Definition of done for each item

* Feature works, or the specific unsupported case fails with a precise error.
* `ocyuvdiff` reports zero differences on every affected clip, and the
  regression suite is green (currently 59/59; add a clip for the new feature —
  `tests/bgen.ps1` generates them, and it must skip gracefully when an encoder
  is unavailable rather than failing).
* Unit tests cover the tricky invariant, not just the happy path.
* README status table, performance table and known-gaps list updated.
* Committed with a message that explains *why*, and that records any spec
  clause the change depends on.

Start with Task 1a (scaling lists), and tell me before starting Task 3, since
the encoder changes the shape of the repository.
