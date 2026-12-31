# OC Photos (Android)

An Android gallery app — **OC Photos** — in the spirit of iPhone
Photos: it opens iPhone `.heic` / `.heif` / `.avif` photos, plus
JPEG/PNG/WebP/GIF/BMP stills and MP4/Matroska/WebM videos, in the
system **Open with** / **Share to** flow and in its own
MediaStore-backed library.

**Every pixel is decoded and encoded by the project's own pure-Rust
codecs — no platform/system codec is used anywhere.** HEIC/HEIF/AVIF
decode via `oc-heif` (HEVC/AV1), stills via `oc-image`
(PNG/JPEG/GIF/BMP/WebP decode, PNG/JPEG encode), and video/audio via
`oc-player`. There is no `VideoView`/`MediaCodec`, no
`BitmapFactory`/`loadThumbnail`/`MediaMetadataRetriever`, and no
`Bitmap.compress` in the app. (Framework pieces that remain are not
codecs: `Bitmap` as an in-memory pixel surface for stills and video
thumbnails, `ExifInterface` read for metadata/orientation only,
`SurfaceView`/`ANativeWindow` for video output composition and `AAudio`
as the PCM sink, `MediaStore`/`MediaScannerConnection`/`WallpaperManager`
plumbing.)

> **Status: the app has changed a lot since it last ran.** What follows was
> true for the build that ran on an emulator. Since then the viewer, the grid,
> the video export, motion photos, HDR, the icons and most screens are new, and
> no APK was built and no screen has run with them; see "What is verified where".
>
> Debug (`assembleDebug`) and unsigned release (`assembleRelease`)
> APKs were built on a Windows machine whose whole toolchain lives
> under `E:\softwares\` (see “Build steps”); both contain
> `liboc_heic_jni.so` for arm64-v8a and x86_64, carrying the
> `oc-heif`, `oc-image` and `oc-player` JNI bridges. Host tests are
> green (`cargo test --release --manifest-path
> android/oc-heic-jni/Cargo.toml`: 28 passed incl. 8 video-edit tests;
> `cargo test --release -p oc-player`: 14 unit + 7 integration
> passed; `cargo test --release -p oc-mp4`: 9 passed;
> `tests/image.ps1`: 21 passed, 0 failed; `tests/playback.ps1`: all
> checks passed; `tests/avc.ps1`: 37 passed, 9 unchanged known gaps).
> The viewer (JPEG/PNG/WebP
> lossy+lossless/GIF/BMP/progressive+grayscale JPEG/HEIC stills, and
> MP4 video over the native `ANativeWindow` + AAudio path with the
> bottom scrubber + filmstrip) was exercised on the MuMu emulator
> (Android 12, x86_64) with screenshots; see “Known gaps” for what
> remains unverified.

## Features

- **Library start screen**: full-bleed date-grouped photo grid
  (three columns on a phone, and photos of the same size in wider windows), square center-cropped
  thumbnails, month section headers, **pinch to change column
  density**. At the top of Library the bottom bar is an iOS 26-style
  floating blurred glass capsule with Library / Collections tabs and a
  separate circular frosted search button; any scroll in either direction
  crossfades it into a separate circular Library button plus a
  Years / Months / All capsule (even when scrolled back to the top), and
  tapping the Library button brings the tabs back until the next scroll.
  The top header has
  a real blurred backdrop (both Library and Collections) with the large
  title, frosted menu circle and Select capsule, while the grid scrolls
  beneath it. There are states for loading, for an empty library or album, for
  a denied permission (with a way to the settings), and a line that says so
  when Android 14 gives access to chosen photos only.
- **Photo sources**: MediaStore (`READ_MEDIA_IMAGES` on API 33+,
  `READ_EXTERNAL_STORAGE` up to API 32, requested at runtime;
  Pictures/DCIM/Download buckets included), SAF folder/file imports
  (persistable, kept as recents), and direct `ACTION_VIEW` /
  `ACTION_SEND` / `ACTION_SEND_MULTIPLE` opens into the viewer.
- **Tabs**: Library, **Albums** (Favorites, Recents, Saved by OC Photos,
  Screenshots smart albums), and **Search** (name/date text filter).
- **Folders and Recently Deleted** in Collections: every folder of the
  media library is an album, and on Android 11 and later what was
  deleted can be recovered until the system removes it.
- **Search** by words, which must all fit: names, folders, dates ("june
  2025", "sunday", "yesterday") and kinds ("video", "heic", "favorites").
- **Selection mode**: long-press a photo for iPhone-Photos-style
  multi-select, or drag sideways over the grid to select a range, which
  scrolls along at the edges (Select All, multi-share, multi-delete,
  favorite-all).
- **Full-screen viewer**: hand-rolled swipe pager between library
  photos (neighbour pages pre-attached, zoomed photos keep pan/pinch),
  **swipe-down-to-dismiss** with scale/fade, tap-to-toggle chrome
  (back, filename, date; Share / Favorite / Info / Delete / More),
  swipe up for the info, a filmstrip to leaf through, double-tap zoom cycle, pinch/pan/fling on the photo itself
  (existing `ZoomableImageView`, no zoom slider - Photos-style).
- **Video playback in Rust**: video pages play through the pure-Rust
  `oc-player` core (MP4/Matroska/WebM/WAV demux; AVC/HEVC/AV1/VP8/VP9/VVC
  video and AAC/MP3 audio) with a **native playback engine**: `nativeStart`
  hands the opened `PlaybackHandle` and the SurfaceView's `Surface` to a
  Rust playback thread (`android/oc-heic-jni/src/native.rs`), which owns
  decoding, PTS pacing, frame presentation and audio output end to end.
  There are **no per-frame JNI calls**, no Java byte arrays, no `Bitmap`
  and no `Canvas` on the playback path. Each converted RGBA frame is
  copied straight into a locked `ANativeWindow` buffer; SurfaceFlinger
  scales and rotates it while compositing (`ANativeWindow_setBuffersTransform`
  from the MP4 `tkhd` display matrix, 0/90/180/270°), so no scalar
  rotation/downscale pass is needed. PCM16 is written to an `AAudio` stream
  from the same thread with non-blocking writes, so a full audio buffer
  never stalls video pacing. Kotlin (`RustVideoView`) aspect-fits the
  `SurfaceView`, forwards play/pause/seek/surface commands, and polls
  progress/state at ~30 Hz on the main thread. If the native library or
  stream is unavailable the page shows a named error state — there is no
  platform `VideoView` fallback. A video is read from its file while it plays,
  also one that another app hands over; only what comes through a pipe is read
  into memory first. Sound in a format without a decoder is left out, and the
  viewer says so. RGBA frames are
  capped at 1920 px on the longest edge. SDR colour conversion is
  vectorised (AVX2/NEON) and threaded (`oc-player/src/rgba.rs`,
  `rgba_simd.rs`). The frame is converted straight into the locked window
  buffer (respecting its row stride), so there is no frame-sized RGBA
  allocation or extra copy per frame. A file opens with one decoder thread, which is all that
  a thumbnail or a neighbouring page needs; playback switches to one per
  core, up to eight. A damaged picture is left out, damaged audio is
  silent, and playback goes on. Colours follow what the video or its
  container says; HDR (HLG and PQ) goes to the
  window as it is, with ten bits and its data space, if the device has Android 9
  or later and a screen that shows that curve; everywhere else, and in
  thumbnails, it is mapped to SDR. Of Dolby Vision 8.4, as iPhones record it, the
  HLG video in it is used. Frames larger than
  the cap are downscaled before the conversion, which 4K needs to play in
  time.
- **Video editor** (opened from the viewer's **Edit** button): an
  iOS-Photos-style overlay with Cancel/Done pills, a speaker toggle
  (mute), the centred preview (its own native `RustVideoView` session),
  and a trim strip — decoded thumbnails, dimmed out-of-range regions,
  white bracket handles (drag start/end, 0.3 s minimum), a playhead
  that scrubs and follows playback, and a play/pause button. The
  bottom pill switches between **Video**, **Audio Mix** (mute + a
  volume slider, both for the saved video too), **Adjust** (Exposure, Brilliance,
  Highlights, Shadows, Contrast, Brightness, Black Point, Saturation,
  Vibrance, Warmth, Tint, Sharpness, Definition — sliders whose drags
  update the paused preview immediately), **Filters** (Original,
  Vibrant, Warm, Cool, Mono — live thumbnails decoded by `oc-player`)
  and **Crop** (Rotate, Flip, Aspect ratio — no straighten for video).
  Every look, geometry change, trim range and mute is applied on the
  **native playback thread** through a 100-byte `RenderConfig` (no
  per-frame JNI): the Rust pipeline converts the frame to unrotated
  RGBA reduced to the preview cap, runs the colour pass
  (`color_pass_rgba`), then container rotation, edit flip, quarter
  turns and the centre aspect crop, and redraws a paused frame when
  only the look changes. Audio trim and gain are applied in the
  playback thread's `AudioPlayer::pump`. **Done** exports to
  `Movies/OpenCodecs/<name>_edited[_n].mp4` via MediaStore (pending
  row → full copy → publish) with a progress overlay that can be
  cancelled; that, and a failure, leads back to the editor with all edits.
  Export is pure Rust (`oc-heic-jni/src/export.rs`, `mp4_writer.rs`):
  - A video that is only turned, trimmed or given another volume **keeps its pictures as they
    are**, H.264 and HEVC to the bit, wherever it is cut. The one to four
    pictures at a cut that depend on removed ones are coded once more without
    loss (`trim.rs`); with the encoders of phones a cut adds 2 to 13 MB in 4K. The
    pictures around it are compared with the source before the file is saved.
    Where so many pictures depend on each other that this would take more than
    96 MB, HEVC pictures up to the next keyframe are coded with a small loss.
    Other videos (interlaced or 10-bit H.264, VP9, AV1) are cut within 0.1 s of
    keyframes or coded again.
  - Others are **coded again** as HEVC (`oc_hevc_enc::VideoEncoder`) in the size
    of the source, or in 1080p or 720p if the user picks that from the menu,
    while they are decoded on other threads. The colours, the range and the depth
    stay those of the source: **HDR stays HDR**, as Main 10 with the PQ or HLG
    curve, and with what the source says of its display and light, as far as that
    is still true. There is no choice of SDR, as other apps map HDR themselves.
  - Sound is copied: any kind from MP4 and MOV, and AAC, MP3 and Opus from
    Matroska and WebM. Packets of **AAC-LC at a cut** have sound from both sides of
    it, so the one or two at each end are coded again with silence for what was
    removed (`sound.rs`); all others stay as they are, and the cut is right to the
    sample. Uncompressed sound is cut to the
    sample. Of HE-AAC, MP3, MPEG layer II, AC-3, E-AC-3, Opus in one stream, ALAC and
    FLAC only packets that have nothing of the time outside are kept (the table in
    `packets.rs`), so up to 0.2 s are silent at each end; each packet near a cut has
    to be as long as its header says. Everything else, or a table that does not agree
    with its packets, is coded again if the app can decode it. If not (DTS, TrueHD,
    ADPCM, Opus with more than two channels), a message says that the video can be
    saved muted or at full length.
  - With **another volume** the sound is decoded and coded again as AAC-LC at
    160 kbit/s per channel (`oc-aac-enc`), and the pictures are still copied. This
    works for the sound that the app plays: AAC-LC and MP3 (and HE-AAC, without the
    highest tones). For others there is a message, and mute still works.
  - What was cut away, or what the source hides with an edit list, is **not in
    the new file**, neither pictures nor sound. The part that the encoder of the
    source hides at the start (up to three packets) stays.
  After a successful export the viewer page switches to the
  new item and plays it; Cancel/Back during an export aborts it.
- **Motion photos**: a badge in the grid and the viewer; press and hold the
  photo to play it with sound, or tap the badge. After a swipe, the moment
  before the photo plays once without sound (not when animations are off). It
  can be saved as a video, or without the motion. The video is found in JPEG
  (`Container:Directory` and `MicroVideoOffset` in XMP, and trailers with a
  directory), in HEIC and AVIF (`mpvd` box), and in a second file, as iPhones
  make it: a HEIC or JPEG and a MOV of a few seconds with the same name in the
  same folder. A deleted photo takes that MOV along only if both files carry
  the same identifier, and the app says how many files go.
- **HDR photos**: on Android 14 and later with an HDR screen, photos with a
  gain map are shown in HDR: Ultra HDR and other JPEG files with a
  Multi-Picture index, and HEIC and AVIF with the map of ISO 21496-1 or that of
  iPhones. Photos with the PQ or HLG curve get a gain map from the decoder. The
  map stays with the photo when it is zoomed, and the window is in HDR only
  while such a photo is on it. Everywhere else the SDR picture is shown.
  **An edited HDR photo stays HDR** on every Android version: it is saved as an
  Ultra HDR JPEG file, whose gain map has the same cut, turn, colours and vignette
  as the picture (`hdr_photo.rs`). Programs that do not know gain maps show the SDR
  picture. The editor itself shows that one. Pictures with transparent parts are
  saved as PNG in SDR, and so is, as JPEG, an edit on top of one that could not be
  saved. Sharing or copying a photo as it is keeps everything.
- **Colours** of photos follow their ICC profile, such as Display P3 in JPEG,
  PNG and HEIC files, and are shown as sRGB.
- **Stills in Rust**: JPEG/PNG/WebP/GIF/BMP decode (and PNG/JPEG
  encode for share/save-copy and the on-disk thumbnail cache) go
  through the in-house `oc-image` crate via `ImageNative` JNI — see
  `tests/image.ps1` (21 oracle checks vs FFmpeg, bit-exact for the
  lossless formats).
- **Info sheet**: date, filename, folder, dimensions, megapixels, size
  and format, and the camera, exposure and place from `ExifInterface`.
- **Favorites** (heart, persisted) with a Favorites album. **Delete** goes
  through the system's question to its trash on API 30+
  (`createTrashRequest`); imports, and everything before API 30, are
  deleted at once after a question of our own. **Share** as it is or as
  PNG/JPEG via the share-cache provider, with a note when a location is or
  may be included. An **edited photo** is saved as a new file with the
  date, place and camera of the original; "Save copy" copies the file.
  Wallpaper; slideshow (3 s a photo, videos to their end).
- **Edge-to-edge with transparent system bars**: the app draws behind
  the status and navigation bars from first frame on API 26+
  (`Ui.edgeToEdge`: `setDecorFitsSystemWindows(false)` on API 30+,
  transparent `statusBarColor`/`navigationBarColor`, contrast
  enforcement off, short-edges cutout mode), so the system icons sit
  over the app background. Status/navigation icon tint follows the
  theme (`Ui.systemBarIcons`); the dark viewer clears light icons.
- **Immersive viewer full screen**: tapping a photo or video in the
  viewer hides the app chrome AND the system status/navigation bars
  (API 30+ `WindowInsetsController` with transient-bars-by-swipe;
  legacy immersive-sticky flags below 30). A second tap restores both;
  `onResume`/`onWindowFocusChanged` re-apply the state after dialogs
  or transient swipes.
- Follows the system light/dark setting (light `values/` theme,
  dark `values-night/` theme; viewer/photo canvas stays black).
- Accessibility: content descriptions on tabs, cells, controls and
  the photo (with pixel dimensions).
- A photo or video that cannot be opened says so in plain words; the reason is
  in the log (`adb logcat -s OcPhotos`).
- The icons (`Glyphs.kt`) are drawn for this app on one 24-unit grid, and the
  launcher icon has a one-colour version for themed icons.

## Architecture / thumbnail strategy

```
org.opencodecs.ocphotos
├── GalleryActivity    tabs (Library/Albums/Search), segmented
│                      Years/Months/All, date-grouped ListView grid,
│                      pinch density, selection mode, SAF imports,
│                      runtime media permission + empty state
├── ViewerActivity     PagerLayout (swipe pager + swipe-down
│                      dismiss), chrome, info sheet, favorite,
│                      delete, share/save/wallpaper/slideshow
├── PhotoRepository    MediaStore query merged with SAF recents,
│                      favorites persistence, URI resolution, delete
├── ImageDecoder       format dispatch: HEIC/HEIF/AVIF → oc-heif JNI;
│                      JPEG/PNG/WebP/GIF/BMP → oc-image JNI (both
│                      capped, EXIF rotation for the latter); video
│                      thumbs + durations via oc-player; EXIF basics
├── ThumbLoader        one for the app: 3 workers, newest request first,
│                      LruCache + on-disk JPEG cache (oc-image)
├── LibraryModel       plain Kotlin with tests in src/test: grouping by
│                      month, search, drag selection, paging, filmstrip
├── PagerLayout        swipe pager with dismiss and swipe up
├── FilmstripView      draws the visible thumbnails only
├── MediaAccess        which URIs and files may be opened and copied
├── MediaSaver         new files in the media library, with EXIF
├── HeicNative         JNI bridge → Bitmap + metadata, named errors
├── ImageNative        JNI bridge → oc-image decode/encode (PNG/JPEG)
├── PlaybackNative     JNI bridge → oc-player handles/packets (still-image
│                      thumbnails+durations) and native session control
│                      (start/surface/play/pause/seek/render/volume/poll/release)
├── RustVideoView      video page: aspect-fitted SurfaceView + native
│                      session; main-thread event/progress poll, seek bar
├── VideoEditor        video editor overlay: tools, preview RenderConfig,
│                      trim strip, audio mix, filters, crop, export UI
├── TrimStripView      filmstrip thumbnails, dimming, bracket handles,
│                      playhead and touch drag/scrub
├── VideoExportNative  JNI bridge → video_edit export jobs (start/progress/
│                      cancel/error/release) and RenderConfig encoding
├── ZoomableImageView  pinch/pan/fling, double-tap cycle, single-tap
└── ShareCacheProvider serves shared PNG/JPEG from cache/shared
```

Thumbnails: a HEIC from a phone has a small version of itself, which is
decoded in about a millisecond. A JPEG is decoded at 1/8 of its size, for
which only the entropy decoding is needed in full. A HEIC without its own
thumbnail has to be decoded as a whole, on several threads. Everything is
kept as JPEG in the cache directory, about 17 KB each. Viewer pages show
the thumbnail at once, neighbours are decoded as large as the screen, and
the current photo at the 4096 cap.

## Layout

```
android/
├── README.md                  this file
├── settings.gradle.kts        Gradle root: google/mavenCentral, :app
├── build.gradle.kts           plugin versions (AGP 8.7.3, Kotlin 2.0.21)
├── gradle.properties
├── gradlew / gradlew.bat      generated wrapper scripts (committed)
├── gradle/wrapper/
│   ├── gradle-wrapper.jar     generated by Gradle 8.9 (committed)
│   └── gradle-wrapper.properties   pins Gradle 8.9 (bin)
├── oc-heic-jni/               Rust JNI crate (standalone, workspace-excluded)
│   ├── Cargo.toml             cdylib oc_heic_jni, zero external crates
│   ├── Cargo.lock
│   ├── src/lib.rs             platform-independent decode core:
│   │                          downscale-capped decode + box downscale,
│   │                          v2 packed header, host tests
│   ├── src/jni.rs             hand-rolled JNI glue (raw JNIEnv pointers)
│   ├── src/native.rs          Android-only native playback engine:
│   │                          ANativeWindow render + AAudio sink +
│   │                          decode/pacing thread (no per-frame JNI)
│   ├── src/playback.rs        oc-player handle + packed info/video/
│                              audio wire formats, host tests
│   ├── src/image.rs           oc-image decode (capped) + PNG/JPEG
│   │                          encode behind the same v2 buffer, tests
│   ├── src/video_edit.rs      video editor: 100-byte RenderConfig, colour
│   │                          pass, geometry/crop pipeline, export job
│   ├── src/export.rs          export: copied samples or a new HEVC track
│   ├── src/mp4_writer.rs      writes MP4 files sample by sample
│   ├── src/motion.rs          finds the video of a motion photo
│   ├── src/trim*.rs           cuts between keyframes, for H.264 and HEVC
│   ├── src/packets.rs         which packets of a sound can stay at a cut
│   ├── src/sound.rs           sound of an export: copied, cut or coded again
│   ├── src/grade.rs           colours of the editor, HDR for screens and files
│   ├── src/light.rs           what a video says of its display and light
│   ├── src/hdr_photo.rs       the gain map of an edited photo, Ultra HDR files
│   ├── src/gainmap.rs         gain maps in JPEG files
│   ├── tests/limits.rs        damaged files against a memory limit
│   └── tests/fixtures/tiny.heic   generated 64×48 HEIC still (test fixture)
└── app/                       Gradle Android app module
    ├── build.gradle.kts       namespace org.opencodecs.ocphotos,
    │                          compileSdk/targetSdk 35, minSdk 26,
    │                          abiFilters arm64-v8a + x86_64
    ├── proguard-rules.pro     keeps JNI symbols / entry classes
    └── src/main/
        ├── AndroidManifest.xml    MAIN (Gallery) + VIEW/SEND/SEND_MULTIPLE (Viewer)
        ├── res/                   light (values) + dark (values-night) themes,
        │                          strings, adaptive icon
        └── java/org/opencodecs/ocphotos/
            ├── GalleryActivity.kt     library/tabs/albums/search/selection
            ├── ViewerActivity.kt      swipe pager viewer + PagerLayout
            ├── PhotoRepository.kt     MediaStore + imports + favorites
            ├── ImageDecoder.kt        HEIC/oc-image/oc-player dispatch
            ├── ThumbLoader.kt         async thumbnails (pool + LRU + disk)
            ├── LibraryModel.kt        logic without Android classes
            ├── PagerLayout.kt         swipe pager
            ├── FilmstripView.kt       filmstrip
            ├── MediaAccess.kt         which files may be opened and copied
            ├── MediaSaver.kt          new files in the media library
            ├── HeicNative.kt          JNI bridge → Bitmap, named errors
            ├── ImageNative.kt         oc-image JNI: stills decode/encode
            ├── PlaybackNative.kt      oc-player JNI: open/frames/audio + native session
            ├── RustVideoView.kt       video page: native session, poll, SurfaceView
            ├── ZoomableImageView.kt   pinch/pan/fling, double-tap, tap
            └── ShareCacheProvider.kt  serves shared PNG/JPEG from cache/shared
```

The Rust crate is **excluded from the root Cargo workspace**
(`exclude = ["android/oc-heic-jni"]` in the repository-root
`Cargo.toml`) and carries its own empty `[workspace]` table, so it
builds standalone for Android ABIs without disturbing the desktop
`cargo build`. Its dependencies are path dependencies on the in-repo
crates `crates/oc-heif`, `crates/oc-image`, `crates/oc-player`,
`crates/oc-hevc-enc` (video editor re-encode) and `crates/oc-mp4`
(editor remux/mux) (plus their transitive in-repo deps) —
“zero-dependency” means zero *external* (crates.io) crates.

### How decoding reaches the screen

1. Kotlin reads the photo bytes (intent grant URI or SAF picker).
2. JNI `HeicNative.decodeSized(bytes, maxDim)` (or `decode(bytes)`
   with the default cap) runs the Rust core —
   [`oc_heif::decode_rgba`](../../crates/oc-heif/src/lib.rs) → RGBA —
   then **box-downscales in Rust** so the longest edge is at most
   `maxDim` (4096 for the viewer, 256 for thumbnails).
3. Native packs a 19-byte v2 header (version byte, shown width/height
   BE u32, original width/height BE u32, has-alpha byte, downscaled
   byte) in front of the RGBA plane; Kotlin validates the length and
   copies the plane into an `ARGB_8888` `Bitmap`.
   JPEG/PNG/WebP/GIF/BMP take the same-shaped path through
   `ImageNative.decode(bytes, maxDim)` → `oc_image::decode` in
   `crates/oc-image`, box-downscaled in Rust to the same cap, then
   EXIF orientation is applied (HEIC orientation is already
   applied by oc-heif and never re-applied). MIME is sniffed from
   the resolver type, falling back to the file extension. Video
   thumbnails and durations come from `oc-player` via
   `PlaybackNative` (first frame / container info), never from a
   platform retriever.
4. Failures throw `IllegalArgumentException` with a named message —
   `HEIC_UNSUPPORTED[brotli]: …`, `…[uncC-block]`, `…[mini-hdr]`,
   `…[msf1-sequence]`, `…[icc]`, `…[unsupported-feature]`, or
   `HEIC_INVALID: …` — which the UI maps to a specific explanation
   (brotli generic compression, `uncC` block packing, `mini`
   HDR/gain-map, `msf1` image sequences, ICC profiles). Those features
   now decode through `oc-heif`; the labels remain as a safety net for
   malformed files that still mention them.
   The `msf1` tail matches only the item-type name (an AV1 "sequence
   header" error is corrupt input, not a sequence).
5. **Orientation is applied by the decoder** (`irot`/`imir`/`clap`),
   exactly as in the desktop `ocheic` tool. The app must not apply
   EXIF rotation on top (that would double-rotate portrait iPhone
   photos).

### Memory behaviour (review M1)

`oc-heif` decodes the full HEVC frame in Rust — there is no partial
or sample-size decode — so the native peak is still one full-size
RGBA vector (a 48 MP photo is ~192 MiB). The cap is applied in Rust
*before* the JNI return, so the Java-side copies are bounded:
`byte[]` ≤ 4096×4096×4 + 19 ≈ 64 MiB and the `ARGB_8888` Bitmap
≤ 64 MiB instead of ~192 MiB each. Kotlin additionally catches
`OutOfMemoryError` (an `Error`, not an `Exception`) on the decode
executor and maps it to a named error state. In-flight
share/save/wallpaper operations hold a reference to their bitmap and
protect it from recycling until they finish; stale-generation
results are recycled immediately.

### Design choices

- **Framework-only UI, no AndroidX.** `GalleryActivity`/`ViewerActivity` are plain
  `android.app.Activity` with programmatic views; the build needs only
  the SDK platform. Sharing likewise uses a small framework
  `ContentProvider` (`ShareCacheProvider`) instead of AndroidX
  `FileProvider`: non-exported, read-only, canonical-path checked
  under `cache/shared`, readable only with a per-URI grant — the
  same security model, zero dependencies.
- **Zero external Rust crates.** The JNI glue uses raw `JNIEnv`
  vtable slots verified against `jni.h` (`FindClass`=6, `ThrowNew`=14,
  `ExceptionClear`=17, `NewStringUTF`=167, `GetArrayLength`=171,
  `NewByteArray`=176, `GetByteArrayRegion`=200,
  `SetByteArrayRegion`=208, `ExceptionCheck`=228). Pending
  exceptions are checked after the byte-array region calls, and a
  failed `FindClass` clears its pending exception. A decoder panic
  on corrupt input is caught before it can unwind across the FFI
  boundary.
- **No INTERNET.** Images arrive via MediaStore (runtime media
  permission), `ACTION_VIEW` / `ACTION_SEND` grants, or the Storage
  Access Framework picker; nothing is uploaded anywhere. Permissions:
  `READ_MEDIA_IMAGES` (API 33+) / `READ_EXTERNAL_STORAGE` (≤32) for
  the library, `SET_WALLPAPER` (normal), and legacy
  `WRITE_EXTERNAL_STORAGE` (`maxSdkVersion="28"`) for pre-29 saves.
- **minSdk 26 (Android 8.0), targetSdk 35.** API 26 gives adaptive
  launcher icons and modern SAF/intent behaviour while covering
  effectively every device in use; target/compile 35 matches current
  Play alignment requirements and scoped-storage flows.

## Build steps (reproducible bootstrap, as executed)

Everything below was executed on Windows with the toolchain under
`E:\softwares\` (nothing is committed from there; it is outside the
repo). On Linux/macOS substitute your own SDK/Gradle locations —
the versions are what matter: **cmdline-tools 19.0, platform 35,
build-tools 35.0.0, NDK 27.2.12479018, Gradle 8.9, JDK 21, AGP
8.7.3, Kotlin 2.0.21, cargo-ndk 4.1.2**.

```powershell
$env:JAVA_HOME = 'E:\softwares\jdk-21'          # Zulu OpenJDK 21.0.12.1 (AGP 8.7.3 / Gradle 8.9)
$env:ANDROID_HOME = 'E:\softwares\android-sdk'
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
$env:ANDROID_NDK_HOME = "$env:ANDROID_HOME\ndk\27.2.12479018"
```

1. **Android command-line tools** (19.0):

   ```powershell
   curl.exe -L -o E:\softwares\gradle-dist\cmdline.zip `
     https://dl.google.com/android/repository/commandlinetools-win-13114758_latest.zip
   # 143,040,480 bytes; unzip and place the contents at
   # E:\softwares\android-sdk\cmdline-tools\latest\
   & "$env:ANDROID_HOME\cmdline-tools\latest\bin\sdkmanager.bat" --version   # 19.0
   ```

2. **Licenses** (answer “y” to each prompt; note the join — a single
   `yyy…` string does not work in PowerShell):

   ```powershell
   $yes = ((1..200 | ForEach-Object { 'y' }) -join "`n")
   $yes | & "$env:ANDROID_HOME\cmdline-tools\latest\bin\sdkmanager.bat" `
     --sdk_root=$env:ANDROID_HOME --licenses
   # → "All SDK package licenses accepted" (8 of 8)
   ```

3. **SDK packages** (compileSdk stays 35, matching the installed
   platform):

   ```powershell
   & "$env:ANDROID_HOME\cmdline-tools\latest\bin\sdkmanager.bat" `
     --sdk_root=$env:ANDROID_HOME `
     'platform-tools' 'platforms;android-35' 'build-tools;35.0.0' 'ndk;27.2.12479018'
   ```

4. **Gradle 8.9 distribution** (skippable now that the wrapper jar is
   committed, needed only to regenerate the wrapper):

   ```powershell
   curl.exe -L -o E:\softwares\gradle-dist\gradle-8.9-bin.zip `
     https://services.gradle.org/distributions/gradle-8.9-bin.zip
   # 136,114,148 bytes; unzip to E:\softwares\gradle-8.9\
   cd android
   & 'E:\softwares\gradle-8.9\bin\gradle.bat' wrapper `
     --gradle-version 8.9 --distribution-type bin --no-daemon
   # generates gradle/wrapper/gradle-wrapper.jar (43,504 bytes),
   # gradlew / gradlew.bat — all committed
   ```

5. **Rust Android targets + cargo-ndk**:

   ```powershell
   rustup target add aarch64-linux-android x86_64-linux-android
   cargo install cargo-ndk        # cargo-ndk 4.1.2
   ```

6. **Build the native libraries** into `app/src/main/jniLibs/`
   (gitignored; never committed):

   ```powershell
   cd android\oc-heic-jni
   cargo ndk -t arm64-v8a -t x86_64 -o ../app/src/main/jniLibs build --release
   # lib/arm64-v8a/liboc_heic_jni.so  1,894,920 bytes
   # lib/x86_64/liboc_heic_jni.so     2,024,400 bytes
   ```

   Manual alternative without cargo-ndk: point the linker at the NDK
   clang and copy the `.so` yourself, e.g. on Windows
   `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=%ANDROID_NDK_HOME%\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android21-clang.cmd`,
   then `cargo build --target aarch64-linux-android --release` and copy
   `target/aarch64-linux-android/release/liboc_heic_jni.so` to
   `../app/src/main/jniLibs/arm64-v8a/`. (cargo-ndk is the verified
   route above.)

7. **SDK location for Gradle** — `android/local.properties`
   (gitignored), or rely on `ANDROID_HOME`:

   ```properties
   sdk.dir=E\:\\softwares\\android-sdk
   ```

8. **Build the APK**:

   ```powershell
   cd android
   .\gradlew.bat assembleDebug --no-daemon
   # BUILD SUCCESSFUL → app\build\outputs\apk\debug\app-debug.apk
   ```
   On the verifying machine the OC Photos build produced a
   6,879,590-byte `app-debug.apk` (SHA256
   `887B9DD5C29ADFBB8F5E8A95054E3DA85FDAC1C6BD3AB3CE9657C62C38EDF339`)
   and a 4,655,476-byte unsigned `app-release-unsigned.apk`, both
   containing the two `.so` files (check with `aapt2 dump badging`
   from build-tools 35.0.0, or any zip listing).
   The APK is build output: it stays under `app/build/` (gitignored),
   never committed. Install with
   `adb install app\build\outputs\apk\debug\app-debug.apk` on a
   device/emulator when one is available.

## What is verified where

The device, emulator and APK rows are from before the thumbnail loader,
grid, viewer and image decoders were reworked. Since then the Kotlin was only
type-checked and its unit tests run (26 tests), so the APK
needs a new build and a pass on a device.

| Check | Where | Command / result |
|---|---|---|
| Damaged photos and videos: memory and time | host | `cargo test --release --test limits` in `android/oc-heic-jni`, with a counting allocator. 10,000 files from each of 20 examples (GIF, PNG, BMP, JPEG, WebP, HEIC, AVIF, uncompressed HEIF, MP4, with grids, alpha, gain maps and motion photos): no panic, at most 648 MB and 0.4 s |
| Gain maps, PQ and HLG | host | `cargo test -p oc-heif --test hdr`: the light of a test picture is within 6 % of what macOS makes of the same files. A JPEG was compared by hand; AVIF was not compared |
| Exported videos | host | tests in `src/export.rs`; FFmpeg decodes the files. On an Apple M2 with a filter, 1080p takes 9 ms a frame and 64 MB, 4K 31 to 33 ms and 223 MB, 4K HDR 38 to 42 ms and 391 MB, for any length |
| Edited HDR photos | host | tests in `src/hdr_photo.rs`; macOS shows the same light for JPEG and HEIC with a gain map, PQ and HLG photos (median within 0.2 %, HLG 2.5 %), and light above white gets darker by the same factor as the rest |
| `oc-heif` RGBA API + whole crate | host | `cargo test -p oc-heif` → passed |
| JNI core decode, downscale, classify, v2 packing, image decode/encode, playback packing | host | `cargo test --manifest-path android/oc-heic-jni/Cargo.toml` → 20 passed |
| `oc-image` still codecs vs FFmpeg oracles (PNG/JPEG/GIF/BMP/WebP decode + PNG/JPEG encode round-trips) | host | `tests/image.ps1` → 21 passed, 0 failed |
| `oc-player` threads, seeks and damaged files | host | `cargo test --release -p oc-player` → 14 unit + 7 integration passed |
| Playback packing (info/video/audio) + `oc-player` host oracle | host | same crate tests + `tests/playback.ps1` → all checks passed (byte-exact video vs FFmpeg, audio ≤1e-4, timings ≤1 µs) |
| `oc-player` decode + SIMD RGBA speed | host (i5-12500T) | `examples/bench` release: 1080p H.264 3.40 ms/f (decode 0.32 + RGBA 3.07), 1080p HEVC 3.43 ms/f, 1080p HEVC 10-bit 4.72 ms/f, 720p H.264 1.56 ms/f — comfortably above 60/120 fps frame budgets; the native path writes conversion output straight into the window buffer (no extra 8 MiB alloc/copy at 1080p) |
| JNI crate type-checks for Android ARM64 + x86_64 | host | `cargo check --target aarch64-linux-android --release` (and x86_64) → ok |
| `.so` link for arm64-v8a + x86_64 | this machine (NDK 27.2.12479018) | `cargo ndk … build --release` → ok |
| Gradle wrapper generation (8.9) | this machine | `gradle wrapper --gradle-version 8.9` → ok, jar/scripts committed |
| Debug APK build + `.so` packaging | this machine | `./gradlew assembleDebug` → `BUILD SUCCESSFUL`; `aapt2 dump badging`: label `OC Photos`, package `org.opencodecs.ocphotos`, launcher `GalleryActivity`; both `.so` files in the APK |
| Unsigned release APK build | this machine | `./gradlew assembleRelease` → `BUILD SUCCESSFUL` (`app-release-unsigned.apk`, 7,974,304 bytes) |
| Native Rust video playback (ANativeWindow + AAudio, zero per-frame JNI) | MuMu emulator (Android 12, x86_64, 4 cores) | debug APK: 1080p H.264, 1080p HEVC 8-bit, 1080p HEVC 10-bit, 720p H.264, 90°/270° `tkhd` clips (upright via `setBuffersTransform`) and H.264+AAC clip all render correctly (screenshots); pause freezes the frame and flips the glyph, seek while paused renders the target frame and resumes from it, loop wraps at the clip end, HOME/back-to-foreground resumes; `logcat` has no playback/AAudio errors; playback thread ~18% of one core at 1080p30 with the decoder threads nearly idle |
| 60/120 fps stress | MuMu emulator | 1080p H.264 60 fps clip: SurfaceFlinger timeline shows 106 presents over 1.75 s (avg 16.68 ms, median 16.44 ms, max 27.9 ms, no gap >40 ms); 1080p H.264 120 fps source plays in real time (loop/scrubber advancing) with the playback thread at ~28.5% of one core (`top -H`) on this emulator |
| Rust video playback on real phone | Samsung SM-A505F (Android 11, arm64-v8a, 1080×2340) | earlier SurfaceView+AudioTrack path: debug APK installed, 5 pushed MP4s (H.264 480p/720p/1080p, HEVC 1080p 8-bit, H.264+AAC) played in `RustVideoView` with the bottom scrubber row visible (screenshots), including 90°/270° rotation; native ANativeWindow+AAudio APK still needs a real-phone pass |
| `oc-player` rotation | host | `ocplayback --rgba` on FFmpeg `-display_rotation 90/180/270` remuxes matches the expected clockwise rotation pixel-exactly and the orientation of FFmpeg's auto-rotated output; unit tests cover the `tkhd` matrix and RGBA rotation mapping |
| `oc-image` stills on device | MuMu emulator | viewer pages for JPEG, PNG (incl. alpha/palette), WebP (lossy + lossless-alpha), GIF, BMP, progressive JPEG and grayscale JPEG all render, with filmstrip thumbnails generated by `oc-image` |
| On-device/emulator runtime | this machine (MuMu emulator, Android 12 / API 32, x86_64) | installed and exercised end to end: Library (all segments), Collections, album drill-down, search, selection mode, viewer, info panel, dark mode; no crashes in `logcat -s AndroidRuntime:E` |
| Gallery pinch-to-zoom density | this machine (MuMu emulator, synthetic two-finger `sendevent` injection) | grid zooms in place: 3→2 columns on spread (`final_pinch_out.png`), 2→3→4 columns on repeated pinch-in (`final_pinch_in_4cols.png`), and 4→2 in a drilled collection (`final_recents_pinch_out.png`); every visible tile resizes uniformly, the first visible photo stays anchored, and selection mode is never entered during the pinch |
| Edge-to-edge + transparent system bars | real Samsung SM-A505F (Android 11, light theme) and MuMu (Android 12, dark theme) | Gallery draws under the status bar (dark icons over the white app background; nav icons on a transparent bar) on the phone (`real3_gallery.png`), and white icons over the dark background on MuMu (`dbg_gallery.png`); `Ui.edgeToEdge` + XML themes carry the transparent bar colours |
| Viewer tap → full screen (chrome + system bars) | real Samsung SM-A505F and MuMu | one tap on a video page hides the app top/bottom chrome and the status + navigation bars (`real5_video_full.png`, `dbg2_video_full.png`); a second tap restores both (`real6_video_restored.png`, `dbg2_video_restored.png`); the same tap-toggle works on a photo page (`real8_photo_chrome.png` → `real9_photo_full.png`); touch listener sits on the `RustVideoView` container so the SurfaceView cannot swallow the tap |
| Video editor preview + export | host + MuMu emulator (Android 12, x86_64) | `cargo test --release video_edit` (8 tests: RenderConfig, colour pass, geometry/crop, remux, mute, 12-frame HEVC re-encode round-trip through the in-house decoder, cancel, progress). On MuMu with `sample_av.mp4`: editor opens from Edit with Cancel/Done, speaker, VIDEO, ellipsis, preview, trim strip with decoded thumbnails and time label, and the Video/Audio Mix/Adjust/Filters/Crop pill; handle drags trimmed 0.8–1.5 s and the remux export produced a 0.72 s `hvc1` + AAC clip (validated with `ocprobe`); Audio Mix mute + volume slider update playback and a muted export produced a video-only `avc1` clip (same samples, no audio track); Vibrant changed the preview and its re-encode export produced a 2.0 s `hvc1` 512×384 clip + AAC (validated with `ocprobe`); Adjust exposure drag brightened/darkened the paused preview; Rotate turned the preview portrait and rescaled the SurfaceView; export progress overlay shown and Cancel during export returns to the viewer; after success the viewer page switches to the exported item and plays it |

The `tiny.heic` fixture (64×48, generated from a colour test pattern
HEVC still wrapped as HEIF) is committed so the host test decodes a
real HEIC file without any external sample; larger corpus files are
available via `tests/corpus.ps1` downloads for manual checks.

## Known gaps / next steps

- **On-device smoke test still outstanding (partial)**: the viewer
  stills/video pass above was done on the MuMu emulator via pushed
  files + `--esal URIS` intents. Still to check on a real device:
  the library (MediaStore permission grant/deny,
  Pictures/DCIM/Download contents, grid scrolling with hundreds of
  photos, pinch-density feel), Years/Months/All navigation, albums
  and search, selection mode, viewer pager + swipe-down-dismiss
  gesture arbitration vs pinch/pan, double-tap, tap-chrome, info
  sheet EXIF, favorite persistence, PNG/JPEG share round-trip
  (encoder is host-verified; the chooser round-trip is not),
  MediaStore save + delete confirmation flow, wallpaper, slideshow,
  SAF import + recents reopen, process-death restore, portrait HEIC
  `irot` photos (no double-rotate), and the extension-only fallback
  (`android:pathPattern=".*\\.heic"` etc.: verified against the
  `<data>` docs — `.*` is any sequence and `\\.` a literal period
  in GLOB mode — but content-URI paths vary by provider and matching
  is case-sensitive).
- **HDR, motion photos, the new export and all new screens have not run on a
  device.** HDR needs an HDR screen with Android 14 to be seen at all.
- **HDR video on a screen can only be seen on a phone**: whether the window takes
  ten bits (it falls back to SDR if not), how bright it is next to the controls,
  and the switch between HDR and SDR pages. What is written into the buffer is
  tested on the host.
- An edited HDR photo was checked with macOS on the host. Android's own reader of
  Ultra HDR, and `ExifInterface`, which adds the date and place to the file
  afterwards, only run on a phone.
- A gain map whose values are for red, green and blue apart, and one that was
  made for a wider range of colours than sRGB, can shift strong colours a little.
- Non-destructive rotate/edit and iCloud-style cloud sync do not
  exist (by design — everything is on-device); in-viewer rotate is
  future work if wanted.
- **Video editor limits**: the volume cannot go above that of the
  source, and cannot change for sound that the app does not play (Opus, ALAC, FLAC,
  AC-3, uncompressed). Coding pictures again takes a quarter of the length of a 1080p
  video on an Apple M2 and as long as a 4K one at 30 frames per second; longer on a
  phone, which was not measured. It needs more space for the same quality than
  slower encoders do. Sound in more than three million separate pieces is not
  saved, with a message. Straighten is
  not offered for video (Rotate/Flip/Aspect only).
- `msf1` image sequences decode the first frame through `decode_rgba`;
  sequence playback in the viewer is future work.
- ICC colour management, Brotli generic compression, `uncC` block
  packing and `mini` HDR/gain-map images are decoded through `oc-heif`'s
  current support.
- Source chroma/bit depth are not exposed by oc-heif's RGBA API, so
  the info panel reports the 8-bit RGBA output honestly instead.
- Rust video playback (`RustVideoView`) uses the native `ANativeWindow` +
  `AAudio` engine and is verified on the MuMu emulator for H.264/HEVC
  MP4 (8- and 10-bit), 90°/270° rotation and AAC audio; pause/resume,
  seek, loop and background/foreground were exercised there. A real-phone
  pass of this native path, long-video seeking, non-MP4 containers on
  device, and audible real-device audio still deserve a check. The player
  also reads the whole file into memory (`open_path` exists for real
  filesystem paths, but MediaStore/SAF URIs go through bytes), RGBA frames
  are capped at 1920 px, and audio layouts other than mono/stereo/5.1/7.1
  play silently instead of being downmixed.
