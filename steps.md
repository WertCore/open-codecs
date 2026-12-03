# Steps: extract `oc-isobmff`

Status: proposed. This file records the plan for a future refactor. Nothing here
is required for the current HEVC/AAC/WAV/HEIF work to be correct; it is about
paying down duplication before the ISO Base Media File Format logic grows a
third consumer.

## Why

Two crates now parse ISOBMFF boxes independently:

* `oc-mp4` — the MP4 demuxer. It owns `bytes` (a `Buf` cursor, `fourcc`,
  `child_boxes`, `find_child`/`find_children`) and `hvcc`
  (`HvcC`, `SampleEntry`).
* `oc-heif` — the HEIF/HEIC still-image reader. It has its own `boxes`
  iterator, `full_box`, `read_u8/u16/u32/u64`, `fourcc`, and it already reuses
  `oc_mp4::hvcc::HvcC` for the `hvcC` property.

The box-walking code is the same shape in both places, and `oc-heif` reaching
into `oc-mp4` for `hvcC` is a layering smell: a still-image crate should not
depend on the video demuxer. A shared `oc-isobmff` crate removes the duplication
and the cross-dependency.

## Scope

`oc-isobmff` should contain only reusable, format-agnostic pieces:

* `Buf` — the bounds-checked big-endian cursor (`u8/u16/u24/u32/u64`, `skip`,
  `take`, `rest`, `full_box`, `cstring`, `fourcc`).
* `fourcc` / `parse_fourcc` — FOURCC <-> string helpers.
* Box iteration — a `BoxRef { kind, payload, payload_start }` plus a
  `boxes(data, base)` that understands 32-bit, 64-bit (`size == 1`) and
  `size == 0` (to end of file) headers and the `uuid` extra header.
* `HvcC` and `SampleEntry` (moved from `oc-mp4::hvcc`), since both the MP4
  demuxer and the HEIF reader need them.
* Optionally `iloc`/`iinf`/`iref`/`iprp`/`ipma` parsing, if a third consumer
  (for example an AVIF reader) appears. Until then, leave the item-property
  logic in `oc-heif`.

It should **not** contain MP4 track/sample-table logic (`stts`, `stsc`,
`stsz`, `stco`, `moov` walking) or HEIF image semantics (grid, clap, irot,
colour conversion). Those stay in their crates.

## Steps

1. Create `crates/oc-isobmff` with `bytes.rs` and `hvcc.rs` moved verbatim from
   `oc-mp4` (keep the public API identical so `oc-mp4` is a thin re-export at
   first).
2. Add `oc-isobmff` to the workspace `Cargo.toml`.
3. In `oc-mp4`, replace `pub mod bytes; pub mod hvcc;` with
   `pub use oc_isobmff::{bytes, hvcc};` (or re-export the specific items) so
   existing `oc_mp4::bytes::*` and `oc_mp4::hvcc::*` paths keep working.
4. In `oc-heif`, delete the local `boxes`/`full_box`/`read_*`/`fourcc` helpers
   and import them from `oc-isobmff`. Drop the `oc-mp4` dependency entirely;
   depend on `oc-isobmff` for `HvcC`.
5. Run `cargo test --release --workspace`. The HEVC regression suite and the
   `oc-mp4`/`oc-heif` unit tests must stay green; this is a pure move.
6. Update the README Layout section to list `oc-isobmff`.

## Risks

* `oc-mp4` returns `io::Result` from its `bytes` helpers while `oc-heif` uses a
  `String` error. Pick one error type in `oc-isobmff` (the `io::Error` version
  is the smaller change) and adapt at the `oc-heif` boundary.
* Keep `payload_start` semantics identical: `oc-heif` uses it to resolve `iloc`
  construction method 1 (offsets into `idat`), so a change there silently
  breaks HEIF items stored in `idat`.
* Do not move `hvcc::SampleEntry`'s MP4-specific `colr`/`pasp`/`btrt` parsing
  assumptions into a place where HEIF would be tempted to reuse them; HEIF
  reads `colr` from `ipco`, not from a sample entry.

## Out of scope

* A general-purpose box writer. `oc-heif` only reads; `oc-mp4` only reads.
* AVIF/AV1 support. If it is added later, it can share `oc-isobmff` the same
  way HEIF does.