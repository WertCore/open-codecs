# OC HEIC Viewer (Android)

An Android app that opens iPhone `.heic` / `.heif` photos in the system
**Open with** / **Share to** flow, decoded by our own pure-Rust
`oc-heif` (via `oc-hevc` / `oc-av1`) — no separate viewer download and
no dependence on whether the device's MediaCodec stack handles HEIF.

> **Status: scaffold (Phase 1).** The Rust core and JNI bridge are
> host-tested; the APK itself has **not** been built yet because the
> machine this was authored on has no Android SDK/NDK. Building the APK
> and on-device testing are the first steps for anyone with the SDK —
> see “Build steps” below. Nothing here is claimed verified on-device.

## Layout

```
android/
├── README.md                  this file
├── settings.gradle.kts        Gradle root: google/mavenCentral, :app
├── build.gradle.kts           plugin versions (AGP 8.7.3, Kotlin 2.0.21)
├── gradle.properties
├── gradle/wrapper/
│   └── gradle-wrapper.properties   pins Gradle 8.9 (jar generated, see below)
├── oc-heic-jni/               Rust JNI crate (standalone, workspace-excluded)
│   ├── Cargo.toml             cdylib oc_heic_jni, zero external crates
│   ├── Cargo.lock
│   ├── src/lib.rs             platform-independent decode core + host tests
│   ├── src/jni.rs             hand-rolled JNI glue (raw JNIEnv pointers)
│   └── tests/fixtures/tiny.heic   generated 64×48 HEIC still (test fixture)
└── app/                       Gradle Android app module
    ├── build.gradle.kts       namespace org.opencodecs.heicviewer,
    │                          compileSdk/targetSdk 35, minSdk 26,
    │                          abiFilters arm64-v8a + x86_64
    ├── proguard-rules.pro     keeps JNI symbols / entry classes
    └── src/main/
        ├── AndroidManifest.xml    MAIN + VIEW + SEND (heic/heif/heif-sequence)
        ├── res/                   dark framework theme, strings, adaptive icon
        └── java/org/opencodecs/heicviewer/
            ├── MainActivity.kt        VIEW/SEND/SAF viewer, toolbar, share
            ├── HeicNative.kt          JNI bridge → Bitmap, named errors
            ├── ZoomableImageView.kt   pinch zoom / pan / double-tap reset
            └── ShareCacheProvider.kt  serves shared PNG from cache/shared
```

The Rust crate is **excluded from the root Cargo workspace**
(`exclude = ["android/oc-heic-jni"]` in the repository-root
`Cargo.toml`) and carries its own empty `[workspace]` table, so it
builds standalone for Android ABIs without disturbing the desktop
`cargo build`. Its only dependency is the path dependency on
`crates/oc-heif`.

### How decoding reaches the screen

1. Kotlin reads the photo bytes (intent grant URI or SAF picker).
2. JNI `HeicNative.decode(bytes)` runs the Rust core:
   [`oc_heif::decode_rgba`](../../crates/oc-heif/src/lib.rs) →
   packed RGBA + width/height/`has_alpha`.
3. Native packs a 9-byte header (width BE u32, height BE u32,
   has-alpha byte) in front of the RGBA plane; Kotlin validates the
   length and copies the plane into an `ARGB_8888` `Bitmap`.
4. Failures throw `IllegalArgumentException` with a named message —
   `HEIC_UNSUPPORTED[brotli]: …`, `…[uncC-block]`, `…[mini-hdr]`,
   `…[msf1-sequence]`, `…[icc]`, `…[unsupported-feature]`, or
   `HEIC_INVALID: …` — which the UI maps to a specific explanation
   (brotli generic compression, `uncC` block packing, `mini`
   HDR/gain-map, `msf1` image sequences, ICC profiles). Those features
   now decode through `oc-heif`; the labels remain as a safety net for
   malformed files that still mention them.
5. **Orientation is applied by the decoder** (`irot`/`imir`/`clap`),
   exactly as in the desktop `ocheic` tool. The app must not apply
   EXIF rotation on top (that would double-rotate portrait iPhone
   photos).

### Design choices

- **Framework-only UI, no AndroidX.** `MainActivity` is a plain
  `android.app.Activity` with programmatic views; the build needs only
  the SDK platform, which keeps the (currently unbuildable-here)
  Gradle step as friction-free as possible. Sharing likewise uses a
  small framework `ContentProvider` (`ShareCacheProvider`) instead of
  AndroidX `FileProvider`: non-exported, read-only, canonical-path
  checked under `cache/shared`, readable only with a per-URI grant —
  the same security model, one 80-line class, zero dependencies.
- **Zero external Rust crates.** The JNI glue uses raw `JNIEnv`
  vtable slots verified against `jni.h` (`FindClass`=6, `ThrowNew`=14,
  `NewStringUTF`=167, `GetArrayLength`=171, `NewByteArray`=176,
  `GetByteArrayRegion`=200, `SetByteArrayRegion`=208). A decoder panic
  on corrupt input is caught before it can unwind across the FFI
  boundary.
- **No permissions, no INTERNET.** Images arrive via `ACTION_VIEW` /
  `ACTION_SEND` grants or the Storage Access Framework picker; nothing
  is uploaded anywhere.
- **minSdk 26 (Android 8.0), targetSdk 35.** API 26 gives adaptive
  launcher icons and modern SAF/intent behaviour while covering
  effectively every device in use; target/compile 35 matches current
  Play alignment requirements and scoped-storage flows.

## Build steps (machine with the Android SDK)

Prerequisites: JDK 17+, Android SDK with platform 35 and build-tools
(installed via Android Studio, or `sdkmanager "platforms;android-35"
"build-tools;35.0.0"`), an NDK (e.g. `sdkmanager "ndk;27.2.12479018"`),
and stable Rust with the Android targets.

Environment (adjust paths to your machine; `%LOCALAPPDATA%` below is
fine on Windows):

```powershell
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
$env:ANDROID_SDK_ROOT = $env:ANDROID_HOME
$env:ANDROID_NDK_HOME = "$env:ANDROID_HOME\ndk\27.2.12479018"
```

On Linux/macOS the equivalents are
`export ANDROID_HOME=$HOME/Android/Sdk` etc.

1. **Rust targets + cargo-ndk** (once):

   ```bash
   rustup target add aarch64-linux-android x86_64-linux-android
   cargo install cargo-ndk
   ```

2. **Build the native library** into `app/src/main/jniLibs/`:

   ```bash
   cd android/oc-heic-jni
   cargo ndk -t aarch64-v8a -o ../app/src/main/jniLibs build --release
   cargo ndk -t x86_64     -o ../app/src/main/jniLibs build --release   # emulator, optional
   ```

   Manual alternative without cargo-ndk: point the linker at the NDK
   clang and copy the `.so` yourself, e.g. on Windows
   `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=%ANDROID_NDK_HOME%\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android21-clang.cmd`,
   then `cargo build --target aarch64-linux-android --release` and copy
   `target/aarch64-linux-android/release/liboc_heic_jni.so` to
   `../app/src/main/jniLibs/arm64-v8a/`.

3. **Gradle wrapper** (once — the wrapper JAR is not committed because
   it cannot be generated without Gradle):

   ```bash
   cd android
   gradle wrapper --gradle-version 8.9
   ```

4. **Build the APK**:

   ```bash
   ./gradlew assembleDebug        # Windows: gradlew.bat assembleDebug
   adb install app/build/outputs/apk/debug/app-debug.apk
   ```

## What is verified where

| Check | Where | Command |
|---|---|---|
| `oc-heif` RGBA API + whole crate | host (any OS) | `cargo test -p oc-heif` |
| JNI core decode (fixture + errors + packing) | host | `cargo test --manifest-path android/oc-heic-jni/Cargo.toml` |
| JNI crate type-checks for Android ARM64 | host (no NDK needed) | `cargo check --manifest-path android/oc-heic-jni/Cargo.toml --target aarch64-linux-android --release` |
| `.so` link, APK build, on-device decode | SDK machine | steps above |

The `tiny.heic` fixture (64×48, generated from a colour test pattern
HEVC still wrapped as HEIF) is committed so the host test decodes a
real HEIC file without any external sample; larger corpus files are
available via `tests/corpus.ps1` downloads for manual checks.

## Known gaps / next steps

- APK build and on-device smoke test (not done yet — no SDK here).
- `msf1` image sequences decode the first frame through `decode_rgba`;
  sequence playback in the viewer is future work.
- ICC colour management, Brotli generic compression, `uncC` block
  packing and `mini` HDR/gain-map images are decoded through `oc-heif`'s
  current support. Gain-map tone mapping is not applied (the main image
  is shown, matching `ocheic`).
- Very large photos decode fully into memory (input bytes + RGBA +
  Bitmap); downsampling for the grid case is future work.
