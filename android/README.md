# OC Photos (Android)

An Android gallery app — **OC Photos** — in the spirit of iPhone
Photos: it opens iPhone `.heic` / `.heif` / `.avif` photos (decoded by
our own pure-Rust `oc-heif` via `oc-hevc` / `oc-av1`, regardless of
device MediaCodec HEIF support) plus JPEG/PNG/WebP/GIF (framework
`BitmapFactory`), in the system **Open with** / **Share to** flow and
in its own MediaStore-backed library.

> **Status: full gallery app; APK builds verified locally.**
> Debug (`assembleDebug`, 6,879,590 bytes) and unsigned release
> (`assembleRelease`, 4,655,476 bytes) APKs were built on a Windows
> machine whose whole toolchain lives under `E:\softwares\`
> (see “Build steps”); both contain `liboc_heic_jni.so` for
> arm64-v8a and x86_64. Host tests are green
> (`cargo test -p oc-heif`: 10 passed;
> `cargo test --manifest-path android/oc-heic-jni/Cargo.toml`: 9 passed).
> **Not verified:** on-device/emulator runtime behaviour — no device
> or emulator was available on the build machine, so the library,
> pager gestures, permissions, and share/delete round-trips still
> need a device smoke test (see “Known gaps”).

## Features

- **Library start screen**: full-bleed date-grouped photo grid
  (3 columns portrait, 5 landscape by default), square center-cropped
  thumbnails, month section headers, **pinch to change column
  density** (2–6), and a Years / Months / All Photos segmented
  control (year tiles → month tiles → filtered grid). Empty state
  with the photo-access rationale and grant button when needed.
- **Photo sources**: MediaStore (`READ_MEDIA_IMAGES` on API 33+,
  `READ_EXTERNAL_STORAGE` up to API 32, requested at runtime;
  Pictures/DCIM/Download buckets included), SAF folder/file imports
  (persistable, kept as recents), and direct `ACTION_VIEW` /
  `ACTION_SEND` / `ACTION_SEND_MULTIPLE` opens into the viewer.
- **Tabs**: Library, **Albums** (Favorites, Recents, Saved by OC Photos,
  Screenshots smart albums), and **Search** (name/date text filter).
- **Selection mode**: long-press a photo for iPhone-Photos-style
  multi-select (checkmarks, Select All, multi-share, multi-delete,
  favorite-all).
- **Full-screen viewer**: hand-rolled swipe pager between library
  photos (neighbour pages pre-attached, zoomed photos keep pan/pinch),
  **swipe-down-to-dismiss** with scale/fade, tap-to-toggle chrome
  (back, filename, date; Share / Favorite / Info / Delete / More),
  double-tap zoom cycle, pinch/pan/fling on the photo itself
  (existing `ZoomableImageView`, no zoom slider — Photos-style).
- **Info sheet**: filename, date, file size, shown vs original
  dimensions, alpha/downscale flags, format note, orientation note,
  framework `ExifInterface` basics (date, camera make/model,
  aperture/exposure/ISO/focal, GPS when present), native version.
- **Favorites** (heart, persisted) with a Favorites album; delete
  with confirmation (MediaStore `createDeleteRequest` on API 30+,
  direct delete for SAF/file/pre-30); share as PNG/JPEG (quality
  slider) via the share-cache provider; save copy to
  `Pictures/OpenCodecs` (MediaStore on API 29+, legacy path on
  26–28); set wallpaper; slideshow (3 s advance in the viewer).
- Follows the system light/dark setting (light `values/` theme,
  dark `values-night/` theme; viewer/photo canvas stays black).
- Accessibility: content descriptions on tabs, cells, controls and
  the photo (with pixel dimensions).
- Named decode failures for the HEIF tails oc-heif rejects
  (brotli, uncC block packing, mini HDR/gain-map, msf1 sequences,
  ICC profiles, generic unsupported, invalid) plus a named
  out-of-memory state; unsupported raster formats get a named
  “not a supported image” error.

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
├── ImageDecoder       format dispatch: HEIC/HEIF/AVIF → oc-heif JNI
│                      (capped); JPEG/PNG/WebP/GIF → BitmapFactory
│                      (inSampleSize + EXIF rotation); EXIF basics
├── ThumbLoader        3-worker pool + LruCache; tag-based cancel on
│                      cell recycle; HEIC thumbs try
│                      ContentResolver.loadThumbnail (API 29+,
│                      platform cache) and fall back to our decoder
│                      at a 256 px cap
├── HeicNative         JNI bridge → Bitmap + metadata, named errors
├── ZoomableImageView  pinch/pan/fling, double-tap cycle, single-tap
└── ShareCacheProvider serves shared PNG/JPEG from cache/shared
```

Thumbnail honesty: HEIC thumbnails are the expensive path — oc-heif
has no partial decode, so a fallback HEIC thumbnail is a full HEVC
decode downscaled to 256 px in Rust. That is bounded by the
3-worker pool, the LRU cache, and (where available) the platform
`loadThumbnail` cache; the grid shows placeholders meanwhile and
never decodes on the main thread. Full-size viewer pages decode the
current photo at the 4096 cap and neighbours at 512 px until they
become current.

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
            ├── ImageDecoder.kt        HEIC-JNI / BitmapFactory dispatch
            ├── ThumbLoader.kt         async thumbnails (pool + LRU)
            ├── HeicNative.kt          JNI bridge → Bitmap, named errors
            ├── ZoomableImageView.kt   pinch/pan/fling, double-tap, tap
            └── ShareCacheProvider.kt  serves shared PNG/JPEG from cache/shared
```

The Rust crate is **excluded from the root Cargo workspace**
(`exclude = ["android/oc-heic-jni"]` in the repository-root
`Cargo.toml`) and carries its own empty `[workspace]` table, so it
builds standalone for Android ABIs without disturbing the desktop
`cargo build`. Its only dependency is the path dependency on
`crates/oc-heif` — “zero-dependency” means zero *external*
(crates.io) crates; the in-repo codec crates come along via the path
dependency.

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
   JPEG/PNG/WebP/GIF take the framework path instead: a
   `BitmapFactory` bounds pass picks an `inSampleSize` for the cap,
   then EXIF orientation is applied (HEIC orientation is already
   applied by oc-heif and never re-applied). MIME is sniffed from
   the resolver type, falling back to the file extension.
4. Failures throw `IllegalArgumentException` with a named message —
   `HEIC_UNSUPPORTED[brotli]: …`, `…[uncC-block]`, `…[mini-hdr]`,
   `…[msf1-sequence]`, `…[icc]`, `…[unsupported-feature]`, or
   `HEIC_INVALID: …` — which the UI maps to a specific explanation.
   The `msf1` tail matches only the msf1 item-type name (AV1
   “sequence header” parse errors are corrupt input, not sequences),
   and the `icc` tail matches the full “icc profile” phrase: no
   oc-heif error currently contains “icc”, so that tail is named for
   future errors rather than describing current desktop behaviour.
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

| Check | Where | Command / result |
|---|---|---|
| `oc-heif` RGBA API + whole crate | host | `cargo test -p oc-heif` → 6 passed |
| JNI core decode, downscale, classify, v2 packing | host | `cargo test --manifest-path android/oc-heic-jni/Cargo.toml` → 9 passed |
| JNI crate type-checks for Android ARM64 | host | `cargo check --target aarch64-linux-android --release` → ok |
| `.so` link for arm64-v8a + x86_64 | this machine (NDK 27.2.12479018) | `cargo ndk … build --release` → ok |
| Gradle wrapper generation (8.9) | this machine | `gradle wrapper --gradle-version 8.9` → ok, jar/scripts committed |
| Debug APK build + `.so` packaging | this machine | `./gradlew assembleDebug` → `BUILD SUCCESSFUL`; `aapt2 dump badging`: label `OC Photos`, package `org.opencodecs.ocphotos`, launcher `GalleryActivity`; both `.so` files in the APK |
| Unsigned release APK build | this machine | `./gradlew assembleRelease` → `BUILD SUCCESSFUL` (`app-release-unsigned.apk`, 4,655,476 bytes) |
| On-device/emulator runtime | this machine (MuMu emulator, Android 12 / API 32, x86_64) | installed and exercised end to end: Library (all segments), Collections, album drill-down, search, selection mode, viewer, info panel, dark mode; no crashes in `logcat -s AndroidRuntime:E` |

The `tiny.heic` fixture (64×48, generated from a colour test pattern
HEVC still wrapped as HEIF) is committed so the host test decodes a
real HEIC file without any external sample; larger corpus files are
available via `tests/corpus.ps1` downloads for manual checks.

## Known gaps / next steps

- **On-device/emulator smoke test still outstanding**: install the
  APK and check the library (MediaStore permission grant/deny,
  Pictures/DCIM/Download contents, grid scrolling with hundreds of
  photos, pinch-density feel), Years/Months/All navigation, albums
  and search, selection mode, viewer pager + swipe-down-dismiss
  gesture arbitration vs pinch/pan, double-tap, tap-chrome, info
  sheet EXIF, favorite persistence, PNG/JPEG share round-trip,
  MediaStore save + delete confirmation flow, wallpaper, slideshow,
  SAF import + recents reopen, process-death restore, portrait HEIC
  `irot` photos (no double-rotate), and the extension-only fallback
  (`android:pathPattern=".*\\.heic"` etc.: verified against the
  `<data>` docs — `.*` is any sequence and `\\.` a literal period
  in GLOB mode — but content-URI paths vary by provider and matching
  is case-sensitive).
- No emulator was installed on the build machine (no
  `emulator`/system-image packages), so headless emulator boot was
  not attempted; a device or emulator run is the remaining gap.
- HEIC grid thumbnails on devices without a platform thumbnail
  cache fall back to full oc-heif decodes (bounded pool + LRU, see
  “Architecture / thumbnail strategy”); a persistent on-disk
  thumbnail cache is future work if large libraries scroll slowly.
- Non-destructive rotate/edit and iCloud-style cloud sync do not
  exist (by design — everything is on-device); in-viewer rotate is
  future work if wanted.
- `msf1` image sequences are routed to the viewer and rejected with
  the named `msf1-sequence` message; sequence playback is future work.
- ICC colour management and `mini` HDR/gain-map images are rejected
  by name where oc-heif rejects them; ICC handling itself is future
  work (no oc-heif error currently names ICC — see the classifier).
- Source chroma/bit depth are not exposed by oc-heif's RGBA API, so
  the info panel reports the 8-bit RGBA output honestly instead.
