//! Hand-rolled JNI glue: raw `JNIEnv` pointers, zero external crates.
//!
//! Only the handful of `JNINativeInterface` slots below are used.  The
//! indices count the four reserved slots at the head of the table and
//! were verified against the `JNINativeInterface` declaration in
//! `jni.h` (JDK 25 `include/jni.h`): `FindClass` is entry 6, `ThrowNew`
//! 14, `NewStringUTF` 167, `GetArrayLength` 171, `NewByteArray` 176,
//! `GetByteArrayRegion` 200 and `SetByteArrayRegion` 208.  Keeping to
//! array/string primitives means no Kotlin class construction happens
//! in native code, so class-loader lookup for app classes (a common
//! `FindClass` footgun) is never needed: the only class resolved here
//! is the bootstrap-visible `java/lang/IllegalArgumentException`.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::os::raw::{c_char, c_void};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::playback::{PlaybackHandle, FORMAT_P010, FORMAT_RGBA};
use crate::{decode_heif_capped, decode_heif_hdr, pack, DEFAULT_MAX_DIM};

/// Opaque JNI environment handle; only the vtable pointer is read.
#[repr(C)]
pub struct JNIEnv {
    vtable: *const *const c_void,
}

type JObject = *mut c_void;
type JArray = *mut c_void;

// JNINativeInterface slot indices (including the 4 reserved slots).
const IDX_FIND_CLASS: usize = 6;
const IDX_THROW_NEW: usize = 14;
const IDX_EXCEPTION_CLEAR: usize = 17;
const IDX_NEW_STRING_UTF: usize = 167;
const IDX_GET_ARRAY_LENGTH: usize = 171;
const IDX_NEW_BYTE_ARRAY: usize = 176;
const IDX_GET_BYTE_ARRAY_REGION: usize = 200;
const IDX_SET_BYTE_ARRAY_REGION: usize = 208;
/// Verified the same way as the slots above against JDK 25 `jni.h`
/// (`JNINativeInterface_` entries counted from the 4 reserved slots:
/// `ExceptionCheck` is entry 228, `ExceptionClear` entry 17).
const IDX_EXCEPTION_CHECK: usize = 228;
/// `GetStringUTFChars` / `ReleaseStringUTFChars` (entries 169/170,
/// verified the same way; used only for the playback `openPath` entry).
const IDX_GET_STRING_UTF_CHARS: usize = 169;
const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;

type FnFindClass = unsafe extern "system" fn(*mut JNIEnv, *const c_char) -> JObject;
type FnThrowNew =
    unsafe extern "system" fn(*mut JNIEnv, JObject, *const c_char) -> std::os::raw::c_int;
type FnNewStringUtf = unsafe extern "system" fn(*mut JNIEnv, *const c_char) -> JObject;
type FnGetArrayLength = unsafe extern "system" fn(*mut JNIEnv, JArray) -> std::os::raw::c_int;
type FnNewByteArray = unsafe extern "system" fn(*mut JNIEnv, std::os::raw::c_int) -> JArray;
type FnGetByteArrayRegion =
    unsafe extern "system" fn(*mut JNIEnv, JArray, std::os::raw::c_int, std::os::raw::c_int, *mut u8);
type FnSetByteArrayRegion = unsafe extern "system" fn(
    *mut JNIEnv,
    JArray,
    std::os::raw::c_int,
    std::os::raw::c_int,
    *const u8,
);
type FnExceptionCheck = unsafe extern "system" fn(*mut JNIEnv) -> u8;
type FnExceptionClear = unsafe extern "system" fn(*mut JNIEnv);
type FnGetStringUtfChars =
    unsafe extern "system" fn(*mut JNIEnv, JObject, *mut u8) -> *const c_char;
type FnReleaseStringUtfChars =
    unsafe extern "system" fn(*mut JNIEnv, JObject, *const c_char);

/// The native objects that Kotlin holds, by the number that it knows them by.
///
/// Calls come from several threads.  An object that one of them closes lives on
/// until the others have returned, and a number that is no longer valid is an
/// error instead of a pointer to freed memory.
struct Handles<T>(Mutex<(i64, BTreeMap<i64, Arc<T>>)>);

static PLAYERS: Handles<PlaybackHandle> = Handles::new();
#[cfg(target_os = "android")]
static SESSIONS: Handles<crate::native::NativeSession> = Handles::new();
static EXPORTS: Handles<crate::video_edit::ExportState> = Handles::new();

impl<T> Handles<T> {
    const fn new() -> Handles<T> {
        Handles(Mutex::new((0, BTreeMap::new())))
    }

    fn lock(&self) -> MutexGuard<'_, (i64, BTreeMap<i64, Arc<T>>)> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn add(&self, value: T) -> i64 {
        let mut inner = self.lock();
        inner.0 += 1;
        let handle = inner.0;
        inner.1.insert(handle, Arc::new(value));
        handle
    }

    fn get(&self, handle: i64) -> Option<Arc<T>> {
        self.lock().1.get(&handle).cloned()
    }

    fn remove(&self, handle: i64) -> Option<Arc<T>> {
        self.lock().1.remove(&handle)
    }
}

/// Strings cross JNI in a variant of UTF-8 in which characters above U+FFFF are
/// two surrogates of three bytes each, and U+0000 has two bytes.
fn from_modified_utf8(bytes: &[u8]) -> String {
    let mut units = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        let low = |i: usize| bytes.get(at + i).map_or(0, |&b| b as u16 & 0x3F);
        let (unit, len) = match bytes[at] {
            b if b < 0x80 => (b as u16, 1),
            b if b & 0xE0 == 0xC0 => ((b as u16 & 0x1F) << 6 | low(1), 2),
            b if b & 0xF0 == 0xE0 => ((b as u16 & 0x0F) << 12 | low(1) << 6 | low(2), 3),
            _ => (0xFFFD, 1),
        };
        units.push(unit);
        at += len;
    }
    String::from_utf16_lossy(&units)
}

fn to_modified_utf8(text: &str) -> CString {
    let mut out = Vec::with_capacity(text.len());
    for unit in text.encode_utf16() {
        match unit {
            1..=0x7F => out.push(unit as u8),
            0 | 0x80..=0x7FF => out.extend([0xC0 | (unit >> 6) as u8, 0x80 | (unit & 0x3F) as u8]),
            _ => out.extend([
                0xE0 | (unit >> 12) as u8,
                0x80 | (unit >> 6 & 0x3F) as u8,
                0x80 | (unit & 0x3F) as u8,
            ]),
        }
    }
    CString::new(out).unwrap_or_default()
}

/// Load one vtable slot as the requested function-pointer type.
unsafe fn slot<T>(env: *mut JNIEnv, index: usize) -> T {
    let table = (*env).vtable;
    let entry = *table.add(index);
    std::mem::transmute_copy(&entry)
}

/// Throw `java.lang.IllegalArgumentException` with `message`.  Returns
/// silently if the class cannot be found (nothing else can be done on
/// that path; the caller then returns null).
unsafe fn throw_illegal_argument(env: *mut JNIEnv, message: &str) {
    let find_class: FnFindClass = slot(env, IDX_FIND_CLASS);
    let class_name = CString::new("java/lang/IllegalArgumentException")
        .unwrap_or_else(|_| CString::new("java/lang/RuntimeException").unwrap());
    let class = find_class(env, class_name.as_ptr());
    if class.is_null() {
        // Clear the pending FindClass exception (review m1) so it
        // does not propagate as a misleading error; the caller
        // returns null and Kotlin sees a failed decode.
        let clear: FnExceptionClear = slot(env, IDX_EXCEPTION_CLEAR);
        clear(env);
        return;
    }
    let throw_new: FnThrowNew = slot(env, IDX_THROW_NEW);
    let msg = to_modified_utf8(message);
    throw_new(env, class, msg.as_ptr());
}

unsafe fn exception_pending(env: *mut JNIEnv) -> bool {
    let check: FnExceptionCheck = slot(env, IDX_EXCEPTION_CHECK);
    check(env) != 0
}

/// Shared decode implementation for `decode` / `decodeSized`.
/// `max_dim` caps the longest edge (0 = uncapped); see the crate
/// docs for the packed v2 header format.
unsafe fn decode_impl(env: *mut JNIEnv, input: JArray, max_dim: u32, hdr: bool) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    if input.is_null() {
        unsafe { throw_illegal_argument(env, "HEIC_INVALID: null input") };
        return std::ptr::null_mut();
    }
    let get_array_length: FnGetArrayLength = unsafe { slot(env, IDX_GET_ARRAY_LENGTH) };
    let length = unsafe { get_array_length(env, input) };
    if length < 0 {
        unsafe { throw_illegal_argument(env, "HEIC_INVALID: unreadable input array") };
        return std::ptr::null_mut();
    }
    let mut bytes = vec![0u8; length as usize];
    if length > 0 {
        let get_region: FnGetByteArrayRegion = unsafe { slot(env, IDX_GET_BYTE_ARRAY_REGION) };
        unsafe {
            get_region(env, input, 0, length, bytes.as_mut_ptr());
        }
        // Review m1: a pending exception after a region call means
        // the copy did not complete; leave it pending for Kotlin.
        if unsafe { exception_pending(env) } {
            return std::ptr::null_mut();
        }
    }
    // A decoder panic on corrupt input must never unwind across the
    // FFI boundary into the JVM.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let decode = if hdr { decode_heif_hdr } else { decode_heif_capped };
        decode(&bytes, max_dim).map(|decoded| pack(&decoded))
    }));
    let packed = match result {
        Ok(Ok(packed)) => packed,
        Ok(Err(e)) => {
            unsafe { throw_illegal_argument(env, &e.to_string()) };
            return std::ptr::null_mut();
        }
        Err(_) => {
            unsafe {
                throw_illegal_argument(env, "HEIC_INVALID: decoder failed on corrupt input")
            };
            return std::ptr::null_mut();
        }
    };
    let Ok(packed_len) = std::os::raw::c_int::try_from(packed.len()) else {
        unsafe {
            throw_illegal_argument(env, "HEIC_INVALID: decoded image is too large")
        };
        return std::ptr::null_mut();
    };
    let new_byte_array: FnNewByteArray = unsafe { slot(env, IDX_NEW_BYTE_ARRAY) };
    let out = unsafe { new_byte_array(env, packed_len) };
    if out.is_null() {
        return std::ptr::null_mut();
    }
    let set_region: FnSetByteArrayRegion = unsafe { slot(env, IDX_SET_BYTE_ARRAY_REGION) };
    unsafe {
        set_region(env, out, 0, packed_len, packed.as_ptr());
    }
    if unsafe { exception_pending(env) } {
        return std::ptr::null_mut();
    }
    out
}

/// Kotlin: `org.opencodecs.ocphotos.HeicNative.decode(ByteArray): ByteArray`
///
/// On success returns the packed image documented in `crate` (19-byte
/// v2 big-endian header followed by RGBA), downscaled to
/// [`DEFAULT_MAX_DIM`] on the longest edge.  On failure throws
/// `IllegalArgumentException` with a named `HEIC_UNSUPPORTED[kind]: …`
/// or `HEIC_INVALID: …` message and returns null.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_HeicNative_decode(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { decode_impl(env, input, DEFAULT_MAX_DIM, false) }
}

/// Kotlin: `org.opencodecs.ocphotos.HeicNative.decodeSized(ByteArray, Int): ByteArray`
///
/// Like `decode`, with an explicit longest-edge cap in pixels
/// (`0` = no cap).  Kotlin passes 4096 for the full-screen viewer
/// and a smaller cap for thumbnails.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_HeicNative_decodeSized(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
    max_dim: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let cap = if max_dim > 0 { max_dim as u32 } else { 0 };
    unsafe { decode_impl(env, input, cap, false) }
}

/// Kotlin: `org.opencodecs.ocphotos.HeicNative.decodeHdr(ByteArray, Int): ByteArray`
///
/// Like `decodeSized`, never from a thumbnail, and with the gain map.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_HeicNative_decodeHdr(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
    max_dim: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { decode_impl(env, input, max_dim.max(0) as u32, true) }
}

/// Kotlin: `org.opencodecs.ocphotos.HeicNative.version(): String`
///
/// Smoke-test entry point: touching the native library from the viewer
/// returns this string before any decode is attempted.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_HeicNative_version(
    env: *mut JNIEnv,
    _this: JObject,
) -> JObject {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { new_java_string(env, concat!("oc-heic-jni ", env!("CARGO_PKG_VERSION"))) }
}

// ---------------------------------------------------------------------
// Playback: org.opencodecs.ocphotos.PlaybackNative
//
// The handle is a `Box<PlaybackHandle>` handed to Kotlin as a jlong
// and returned on every call; `close` drops it.  Packing layouts live
// in `crate::playback`.  `nextVideo`/`nextAudio` return null at end
// of stream; failures throw IllegalArgumentException with a
// `PLAYBACK_INVALID: ...` message and return null/0.

/// Copy a Java byte array into a Vec; throws on null/unreadable input.
unsafe fn read_byte_array(env: *mut JNIEnv, input: JArray) -> Option<Vec<u8>> {
    if input.is_null() {
        unsafe { throw_illegal_argument(env, "PLAYBACK_INVALID: null input") };
        return None;
    }
    let get_array_length: FnGetArrayLength = unsafe { slot(env, IDX_GET_ARRAY_LENGTH) };
    let length = unsafe { get_array_length(env, input) };
    if length < 0 {
        unsafe { throw_illegal_argument(env, "PLAYBACK_INVALID: unreadable input array") };
        return None;
    }
    let mut bytes = vec![0u8; length as usize];
    if length > 0 {
        let get_region: FnGetByteArrayRegion = unsafe { slot(env, IDX_GET_BYTE_ARRAY_REGION) };
        unsafe { get_region(env, input, 0, length, bytes.as_mut_ptr()) };
        if unsafe { exception_pending(env) } {
            return None;
        }
    }
    Some(bytes)
}

/// Copy a Java string (modified UTF-8) into a Rust String.
unsafe fn read_java_string(env: *mut JNIEnv, input: JObject) -> Option<String> {
    if input.is_null() {
        unsafe { throw_illegal_argument(env, "PLAYBACK_INVALID: null path") };
        return None;
    }
    let get_chars: FnGetStringUtfChars = unsafe { slot(env, IDX_GET_STRING_UTF_CHARS) };
    let release: FnReleaseStringUtfChars = unsafe { slot(env, IDX_RELEASE_STRING_UTF_CHARS) };
    let ptr = unsafe { get_chars(env, input, std::ptr::null_mut()) };
    if ptr.is_null() {
        return None;
    }
    let text = from_modified_utf8(unsafe { std::ffi::CStr::from_ptr(ptr) }.to_bytes());
    unsafe { release(env, input, ptr) };
    Some(text)
}

/// Wrap Rust bytes in a Java byte array; null on failure.
unsafe fn to_java_bytes(env: *mut JNIEnv, bytes: &[u8]) -> JArray {
    let Ok(len) = std::os::raw::c_int::try_from(bytes.len()) else {
        unsafe { throw_illegal_argument(env, "PLAYBACK_INVALID: frame is too large") };
        return std::ptr::null_mut();
    };
    let new_byte_array: FnNewByteArray = unsafe { slot(env, IDX_NEW_BYTE_ARRAY) };
    let out = unsafe { new_byte_array(env, len) };
    if out.is_null() {
        return std::ptr::null_mut();
    }
    if len > 0 {
        let set_region: FnSetByteArrayRegion = unsafe { slot(env, IDX_SET_BYTE_ARRAY_REGION) };
        unsafe { set_region(env, out, 0, len, bytes.as_ptr()) };
        if unsafe { exception_pending(env) } {
            return std::ptr::null_mut();
        }
    }
    out
}

/// The player with a number; throws when it is closed.
unsafe fn player(env: *mut JNIEnv, handle: i64) -> Option<Arc<PlaybackHandle>> {
    let player = PLAYERS.get(handle);
    if player.is_none() {
        unsafe { throw_illegal_argument(env, "PLAYBACK_INVALID: closed player handle") };
    }
    player
}

unsafe fn playback_error(env: *mut JNIEnv, message: &str) {
    let mut text = String::from("PLAYBACK_INVALID: ");
    text.push_str(message);
    unsafe { throw_illegal_argument(env, &text) };
}

/// Kotlin: `PlaybackNative.open(ByteArray): Long`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_open(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
) -> i64 {
    if env.is_null() {
        return 0;
    }
    let Some(bytes) = (unsafe { read_byte_array(env, input) }) else {
        return 0;
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        PlaybackHandle::open_bytes(bytes)
    }));
    match result {
        Ok(Ok(handle)) => PLAYERS.add(handle),
        Ok(Err(e)) => {
            playback_error(env, &e);
            0
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            0
        }
    }
}

/// Kotlin: `PlaybackNative.openPath(String): Long`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_openPath(
    env: *mut JNIEnv,
    _this: JObject,
    input: JObject,
) -> i64 {
    if env.is_null() {
        return 0;
    }
    let Some(path) = (unsafe { read_java_string(env, input) }) else {
        return 0;
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        PlaybackHandle::open_path(&path)
    }));
    match result {
        Ok(Ok(handle)) => PLAYERS.add(handle),
        Ok(Err(e)) => {
            playback_error(env, &e);
            0
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            0
        }
    }
}

/// Kotlin: `PlaybackNative.openFd(Int, Long, Long): Long`
///
/// Takes ownership of `fd` in all cases. With a `length`, the media is only that
/// part of the file.
#[cfg(unix)]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_openFd(
    env: *mut JNIEnv,
    _this: JObject,
    fd: std::os::raw::c_int,
    offset: i64,
    length: i64,
) -> i64 {
    if env.is_null() || fd < 0 {
        return 0;
    }
    let file: std::fs::File = unsafe { std::os::fd::FromRawFd::from_raw_fd(fd) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        PlaybackHandle::open_file(file, offset, length)
    }));
    match result {
        Ok(Ok(handle)) => PLAYERS.add(handle),
        Ok(Err(e)) => {
            playback_error(env, &e);
            0
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            0
        }
    }
}

/// The file behind a descriptor that stays the caller's.
#[cfg(unix)]
unsafe fn borrowed(fd: std::os::raw::c_int) -> std::mem::ManuallyDrop<std::fs::File> {
    std::mem::ManuallyDrop::new(unsafe { std::os::fd::FromRawFd::from_raw_fd(fd) })
}

/// Kotlin: `MotionNative.find(Int): ByteArray?`
///
/// Offset, length and time of the photo in microseconds (-1 if unknown) of the
/// video in a motion photo, big-endian, or null.
#[cfg(unix)]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_MotionNative_find(
    env: *mut JNIEnv,
    _this: JObject,
    fd: std::os::raw::c_int,
) -> JArray {
    if env.is_null() || fd < 0 {
        return std::ptr::null_mut();
    }
    let mut file = unsafe { borrowed(fd) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::motion::find(&mut *file))) {
        Ok(Ok(Some(video))) => {
            let fields = [video.offset as i64, video.len as i64, video.still_us.unwrap_or(-1)];
            unsafe { to_java_bytes(env, &fields.map(i64::to_be_bytes).concat()) }
        }
        _ => std::ptr::null_mut(),
    }
}

/// Kotlin: `MotionNative.livePhotoId(Int): String?`
#[cfg(unix)]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_MotionNative_livePhotoId(
    env: *mut JNIEnv,
    _this: JObject,
    fd: std::os::raw::c_int,
) -> JObject {
    if env.is_null() || fd < 0 {
        return std::ptr::null_mut();
    }
    let mut file = unsafe { borrowed(fd) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::motion::live_photo_id(&mut *file))) {
        Ok(Ok(Some(id))) => unsafe { new_java_string(env, &id) },
        _ => std::ptr::null_mut(),
    }
}

/// Kotlin: `PlaybackNative.info(Long): ByteArray`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_info(
    env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(handle) = (unsafe { player(env, handle) }) else {
        return std::ptr::null_mut();
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.info_packed()));
    match result {
        Ok(Ok(packed)) => unsafe { to_java_bytes(env, &packed) },
        Ok(Err(e)) => {
            playback_error(env, &e);
            std::ptr::null_mut()
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            std::ptr::null_mut()
        }
    }
}

/// Kotlin: `PlaybackNative.nextVideo(Long, Int, Int): ByteArray?`
///
/// `format`: 0 = RGBA (box-downscaled to `maxDim` longest edge,
/// 0 = no cap), 1 = NV12, 2 = P010 (planar formats ignore `maxDim`).
/// Returns null at end of stream.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nextVideo(
    env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
    format: std::os::raw::c_int,
    max_dim: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(handle) = (unsafe { player(env, handle) }) else {
        return std::ptr::null_mut();
    };
    let format = match format {
        1 => 1,
        2 => FORMAT_P010,
        _ => FORMAT_RGBA,
    };
    let cap = if max_dim > 0 { max_dim as u32 } else { 0 };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle.next_video_packed(format, cap)
    }));
    match result {
        Ok(Ok(Some(packed))) => unsafe { to_java_bytes(env, &packed) },
        Ok(Ok(None)) => std::ptr::null_mut(),
        Ok(Err(e)) => {
            playback_error(env, &e);
            std::ptr::null_mut()
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            std::ptr::null_mut()
        }
    }
}

/// Kotlin: `PlaybackNative.nextAudio(Long, Int): ByteArray?`
///
/// Returns null at end of stream.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nextAudio(
    env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
    max_frames: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(handle) = (unsafe { player(env, handle) }) else {
        return std::ptr::null_mut();
    };
    let want = if max_frames > 0 { max_frames as usize } else { 1 };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle.next_audio_packed(want)
    }));
    match result {
        Ok(Ok(Some(packed))) => unsafe { to_java_bytes(env, &packed) },
        Ok(Ok(None)) => std::ptr::null_mut(),
        Ok(Err(e)) => {
            playback_error(env, &e);
            std::ptr::null_mut()
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            std::ptr::null_mut()
        }
    }
}

/// Kotlin: `PlaybackNative.seek(Long, Long): Boolean`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_seek(
    env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
    pts_ns: i64,
) -> u8 {
    if env.is_null() {
        return 0;
    }
    let Some(handle) = (unsafe { player(env, handle) }) else {
        return 0;
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle.seek(pts_ns)
    }));
    match result {
        Ok(Ok(())) => 1,
        Ok(Err(e)) => {
            playback_error(env, &e);
            0
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            0
        }
    }
}

/// Kotlin: `PlaybackNative.useAllThreads(Long): Boolean`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_useAllThreads(
    env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) -> u8 {
    if env.is_null() {
        return 0;
    }
    let Some(handle) = (unsafe { player(env, handle) }) else {
        return 0;
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle.use_all_threads()
    }));
    match result {
        Ok(Ok(())) => 1,
        Ok(Err(e)) => {
            playback_error(env, &e);
            0
        }
        Err(_) => {
            playback_error(env, "decoder failed on corrupt input");
            0
        }
    }
}

/// Kotlin: `PlaybackNative.close(Long)`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_close(
    _env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) {
    drop(PLAYERS.remove(handle));
}

/// Kotlin: `org.opencodecs.ocphotos.PlaybackNative.version(): String`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_version(
    env: *mut JNIEnv,
    _this: JObject,
) -> JObject {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { new_java_string(env, concat!("oc-player-jni ", env!("CARGO_PKG_VERSION"))) }
}

// ---------------------------------------------------------------------
// Native playback session: org.opencodecs.ocphotos.PlaybackNative
//
// Kotlin hands over the opened PlaybackHandle (ownership transfers to the
// session) plus a Surface; the Rust playback thread then owns decoding,
// pacing, ANativeWindow rendering and AAudio output with no per-frame JNI.

#[cfg(target_os = "android")]
unsafe fn session(env: *mut JNIEnv, handle: i64) -> Option<Arc<crate::native::NativeSession>> {
    let session = SESSIONS.get(handle);
    if session.is_none() {
        unsafe { playback_error(env, "closed playback session") };
    }
    session
}

unsafe fn new_java_string(env: *mut JNIEnv, text: &str) -> JObject {
    let new_string_utf: FnNewStringUtf = unsafe { slot(env, IDX_NEW_STRING_UTF) };
    unsafe { new_string_utf(env, to_modified_utf8(text).as_ptr()) }
}

/// Kotlin: `PlaybackNative.nativeStart(Long, Surface?, Boolean, Boolean): Long`
///
/// Takes ownership of `player_handle` even when starting fails (the handle is
/// closed/dropped).  `surface` may be null; attach it later with
/// `nativeSetSurface`.  Returns the session handle, or 0 after throwing.
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeStart(
    env: *mut JNIEnv,
    _this: JObject,
    player_handle: i64,
    surface: JObject,
    play_now: u8,
    loop_video: u8,
) -> i64 {
    if env.is_null() {
        return 0;
    }
    let Some(playback) = PLAYERS.remove(player_handle) else {
        playback_error(env, "closed player handle");
        return 0;
    };
    let Ok(playback) = Arc::try_unwrap(playback) else {
        playback_error(env, "the player is in use");
        return 0;
    };
    let window = unsafe {
        crate::native::window_from_surface(env as *mut c_void, surface as *mut c_void)
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        crate::native::NativeSession::start(playback, window, play_now != 0, loop_video != 0)
    }));
    match result {
        Ok(Ok(session)) => SESSIONS.add(session),
        Ok(Err(e)) => {
            playback_error(env, &e);
            0
        }
        Err(_) => {
            playback_error(env, "native playback failed to start");
            0
        }
    }
}

/// Kotlin: `PlaybackNative.nativeSetSurface(Long, Surface?): Boolean`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeSetSurface(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
    surface: JObject,
) -> u8 {
    if env.is_null() {
        return 0;
    }
    let Some(session) = (unsafe { self::session(env, session) }) else {
        return 0;
    };
    let window = unsafe {
        crate::native::window_from_surface(env as *mut c_void, surface as *mut c_void)
    };
    session.set_surface(window);
    1
}

/// Kotlin: `PlaybackNative.nativeDisplaySize(Long): Long`
///
/// Packed `(width << 32) | height` of the presentation-orientation video.
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeDisplaySize(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) -> i64 {
    if env.is_null() {
        return 0;
    }
    let Some(session) = (unsafe { self::session(env, session) }) else {
        return 0;
    };
    let (width, height) = session.display_size();
    ((width as u64) << 32 | height as u64) as i64
}

/// Kotlin: `PlaybackNative.nativePlay(Long)`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativePlay(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) {
    if env.is_null() {
        return;
    }
    if let Some(session) = unsafe { self::session(env, session) } {
        session.play();
    }
}

/// Kotlin: `PlaybackNative.nativePause(Long)`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativePause(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) {
    if env.is_null() {
        return;
    }
    if let Some(session) = unsafe { self::session(env, session) } {
        session.pause();
    }
}

/// Kotlin: `PlaybackNative.nativeSeek(Long, Long): Boolean`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeSeek(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
    pts_ns: i64,
) -> u8 {
    if env.is_null() {
        return 0;
    }
    let Some(session) = (unsafe { self::session(env, session) }) else {
        return 0;
    };
    session.seek(pts_ns);
    1
}

/// Kotlin: `PlaybackNative.nativeTakeProgress(Long): Long`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeTakeProgress(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) -> i64 {
    if env.is_null() {
        return i64::MIN;
    }
    match unsafe { self::session(env, session) } {
        Some(session) => session.take_progress(),
        None => i64::MIN,
    }
}

/// Kotlin: `PlaybackNative.nativeTakeEvents(Long): Int`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeTakeEvents(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) -> std::os::raw::c_int {
    if env.is_null() {
        return 0;
    }
    match unsafe { self::session(env, session) } {
        Some(session) => session.take_events(),
        None => 0,
    }
}

/// Kotlin: `PlaybackNative.nativeTakeError(Long): String?`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeTakeError(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) -> JObject {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(session) = (unsafe { self::session(env, session) }) else {
        return std::ptr::null_mut();
    };
    match session.take_error() {
        Some(text) => unsafe { new_java_string(env, &text) },
        None => std::ptr::null_mut(),
    }
}

/// Kotlin: `PlaybackNative.nativeRelease(Long)`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeRelease(
    _env: *mut JNIEnv,
    _this: JObject,
    session: i64,
) {
    drop(SESSIONS.remove(session));
}

/// Kotlin: `PlaybackNative.nativeSetRender(Long, ByteArray): Boolean`
///
/// Applies the 96-byte editor render config (look, geometry, trim, preview
/// dimension cap).  Returns false when the session is closed or the config
/// is malformed.
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeSetRender(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
    config: JArray,
) -> u8 {
    if env.is_null() {
        return 0;
    }
    let Some(session) = (unsafe { self::session(env, session) }) else {
        return 0;
    };
    let Some(bytes) = (unsafe { read_byte_array(env, config) }) else {
        return 0;
    };
    match session.set_render(&bytes) {
        Ok(()) => 1,
        Err(_) => 0,
    }
}

/// Kotlin: `PlaybackNative.nativeSetVolume(Long, Float)`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeSetVolume(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
    gain: f32,
) {
    if env.is_null() {
        return;
    }
    if let Some(session) = unsafe { self::session(env, session) } {
        session.set_volume(gain);
    }
}

/// Kotlin: `PlaybackNative.nativeSetHdrTypes(Long, Int)`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeSetHdrTypes(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
    types: i32,
) {
    if env.is_null() {
        return;
    }
    if let Some(session) = unsafe { self::session(env, session) } {
        session.set_hdr_types(types as u32);
    }
}

/// Kotlin: `PlaybackNative.nativeSetTrim(Long, Long, Long)`
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_PlaybackNative_nativeSetTrim(
    env: *mut JNIEnv,
    _this: JObject,
    session: i64,
    start_ns: i64,
    end_ns: i64,
) {
    if env.is_null() {
        return;
    }
    if let Some(session) = unsafe { self::session(env, session) } {
        session.set_trim(start_ns, end_ns);
    }
}

// ---------------------------------------------------------------------
// Video export: org.opencodecs.ocphotos.VideoExportNative
//
// `start` spawns a background export thread (pure-Rust remux or HEVC
// re-encode) and returns an opaque job handle.  Kotlin polls `progress`
// (0..999 running, 1000 done, -1 failed/cancelled) and reads `error` on
// failure; `cancel` requests cancellation and `release` joins and frees.

/// Kotlin: `VideoExportNative.start(String, String, ByteArray): Long`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_VideoExportNative_start(
    env: *mut JNIEnv,
    _this: JObject,
    src: JObject,
    out: JObject,
    config: JArray,
) -> i64 {
    if env.is_null() {
        return 0;
    }
    let Some(src_path) = (unsafe { read_java_string(env, src) }) else {
        return 0;
    };
    let Some(out_path) = (unsafe { read_java_string(env, out) }) else {
        return 0;
    };
    let Some(bytes) = (unsafe { read_byte_array(env, config) }) else {
        return 0;
    };
    let cfg = match crate::video_edit::RenderConfig::parse(&bytes) {
        Ok(cfg) => cfg,
        Err(e) => {
            let message = format!("EXPORT_INVALID: {e}");
            unsafe { throw_illegal_argument(env, &message) };
            return 0;
        }
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::video_edit::ExportState::start(src_path, out_path, cfg)
    }));
    match result {
        Ok(state) => EXPORTS.add(state),
        Err(_) => {
            unsafe { throw_illegal_argument(env, "EXPORT_INVALID: export failed to start") };
            0
        }
    }
}

/// Kotlin: `VideoExportNative.keepsSound(String): Boolean`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_VideoExportNative_keepsSound(
    env: *mut JNIEnv,
    _this: JObject,
    src: JObject,
) -> u8 {
    if env.is_null() {
        return 0;
    }
    let Some(path) = (unsafe { read_java_string(env, src) }) else {
        return 0;
    };
    std::panic::catch_unwind(|| crate::export::keeps_sound(&path)).unwrap_or(false) as u8
}

/// Kotlin: `VideoExportNative.progress(Long): Int`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_VideoExportNative_progress(
    _env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) -> std::os::raw::c_int {
    EXPORTS.get(handle).map_or(-1, |export| export.progress())
}

/// Kotlin: `VideoExportNative.error(Long): String?`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_VideoExportNative_error(
    env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) -> JObject {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(text) = EXPORTS.get(handle).and_then(|export| export.error()) else {
        return std::ptr::null_mut();
    };
    unsafe { new_java_string(env, &text) }
}

/// Kotlin: `VideoExportNative.cancel(Long)`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_VideoExportNative_cancel(
    _env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) {
    if let Some(export) = EXPORTS.get(handle) {
        export.cancel();
    }
}

/// Kotlin: `VideoExportNative.release(Long)`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_VideoExportNative_release(
    _env: *mut JNIEnv,
    _this: JObject,
    handle: i64,
) {
    if let Some(export) = EXPORTS.remove(handle) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| export.stop()));
    }
}

// ---------------------------------------------------------------------
// Still images: org.opencodecs.ocphotos.ImageNative
//
// `decode` uses the same 19-byte v2 packed buffer as HeicNative.
// `encodePng` / `encodeJpeg` take tightly packed RGBA plus width and
// height and return the encoded file bytes.  Failures throw
// IllegalArgumentException with an `IMAGE_INVALID: ...` message.

/// Copy a Java byte array, throwing `IMAGE_INVALID` on null/unreadable input.
unsafe fn read_image_bytes(env: *mut JNIEnv, input: JArray) -> Option<Vec<u8>> {
    if input.is_null() {
        unsafe { throw_illegal_argument(env, "IMAGE_INVALID: null input") };
        return None;
    }
    let get_array_length: FnGetArrayLength = unsafe { slot(env, IDX_GET_ARRAY_LENGTH) };
    let length = unsafe { get_array_length(env, input) };
    if length < 0 {
        unsafe { throw_illegal_argument(env, "IMAGE_INVALID: unreadable input array") };
        return None;
    }
    let mut bytes = vec![0u8; length as usize];
    if length > 0 {
        let get_region: FnGetByteArrayRegion = unsafe { slot(env, IDX_GET_BYTE_ARRAY_REGION) };
        unsafe { get_region(env, input, 0, length, bytes.as_mut_ptr()) };
        if unsafe { exception_pending(env) } {
            return None;
        }
    }
    Some(bytes)
}

/// Run an image operation that returns encoded/decoded bytes and wrap
/// the result in a Java byte array.
unsafe fn image_result_to_array<F>(env: *mut JNIEnv, op: F) -> JArray
where
    F: FnOnce() -> Result<Vec<u8>, String>,
{
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(op));
    match result {
        Ok(Ok(bytes)) => unsafe { to_java_bytes(env, &bytes) },
        Ok(Err(e)) => {
            unsafe { throw_illegal_argument(env, &e) };
            std::ptr::null_mut()
        }
        Err(_) => {
            unsafe { throw_illegal_argument(env, "IMAGE_INVALID: decoder failed on corrupt input") };
            std::ptr::null_mut()
        }
    }
}

/// Kotlin: `ImageNative.decode(ByteArray, Int): ByteArray`
///
/// Decodes PNG / JPEG / GIF / BMP / WebP (first frame) to the packed
/// 19-byte v2 RGBA buffer, downscaled so the longest edge is at most
/// `max_dim` (`0` = no cap).
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_ImageNative_decode(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
    max_dim: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(bytes) = (unsafe { read_image_bytes(env, input) }) else {
        return std::ptr::null_mut();
    };
    let cap = if max_dim > 0 { max_dim as u32 } else { 0 };
    unsafe {
        image_result_to_array(env, || {
            crate::image::decode_image_capped(&bytes, cap).map(|decoded| crate::pack(&decoded))
        })
    }
}

/// Kotlin: `ImageNative.decodeHdr(ByteArray, Int): ByteArray`
///
/// Like `decode`, with the gain map.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_ImageNative_decodeHdr(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
    max_dim: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(bytes) = (unsafe { read_image_bytes(env, input) }) else {
        return std::ptr::null_mut();
    };
    unsafe {
        image_result_to_array(env, || {
            crate::decode_image_hdr(&bytes, max_dim.max(0) as u32).map(|decoded| pack(&decoded))
        })
    }
}

/// Kotlin: `ImageNative.encodePng(ByteArray, Int, Int): ByteArray`
///
/// Encodes packed RGBA (width * height * 4 bytes) as an RGBA PNG.
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_ImageNative_encodePng(
    env: *mut JNIEnv,
    _this: JObject,
    rgba: JArray,
    width: std::os::raw::c_int,
    height: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(bytes) = (unsafe { read_image_bytes(env, rgba) }) else {
        return std::ptr::null_mut();
    };
    unsafe {
        image_result_to_array(env, || crate::image::encode_png_rgba(width, height, &bytes))
    }
}

/// Kotlin: `ImageNative.encodeJpeg(ByteArray, Int, Int, Int): ByteArray`
///
/// Encodes packed RGBA as a baseline 4:4:4 JPEG at `quality` (1..=100).
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_ImageNative_encodeJpeg(
    env: *mut JNIEnv,
    _this: JObject,
    rgba: JArray,
    width: std::os::raw::c_int,
    height: std::os::raw::c_int,
    quality: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let Some(bytes) = (unsafe { read_image_bytes(env, rgba) }) else {
        return std::ptr::null_mut();
    };
    unsafe {
        image_result_to_array(env, || {
            crate::image::encode_jpeg_rgba(width, height, &bytes, quality)
        })
    }
}

/// Kotlin: `ImageNative.encodeEdited(ByteArray, ByteArray, ByteArray, Int, Int, Int): ByteArray`
///
/// Like `encodeJpeg`, with a gain map made from that of the original file; see
/// [`crate::hdr_photo`].
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_ImageNative_encodeEdited(
    env: *mut JNIEnv,
    _this: JObject,
    original: JArray,
    edits: JArray,
    rgba: JArray,
    width: std::os::raw::c_int,
    height: std::os::raw::c_int,
    quality: std::os::raw::c_int,
) -> JArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let mut read = |array| unsafe { read_image_bytes(env, array) };
    let Some(original) = read(original) else { return std::ptr::null_mut() };
    let Some(edits) = read(edits) else { return std::ptr::null_mut() };
    let Some(rgba) = read(rgba) else { return std::ptr::null_mut() };
    unsafe {
        image_result_to_array(env, || {
            let edits = crate::hdr_photo::Edits::parse(&edits)?;
            crate::hdr_photo::encode(&original, &edits, width, height, &rgba, quality)
        })
    }
}

/// Kotlin: `ImageNative.version(): String`
#[no_mangle]
pub unsafe extern "system" fn Java_org_opencodecs_ocphotos_ImageNative_version(
    env: *mut JNIEnv,
    _this: JObject,
) -> JObject {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { new_java_string(env, concat!("oc-image-jni ", env!("CARGO_PKG_VERSION"))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_keep_all_characters() {
        for text in ["", "a.mp4", "Å é 写真", "🎉 party 👨‍👩‍👧.mov", "nul\0nul"] {
            let bytes = to_modified_utf8(text);
            assert!(!bytes.as_bytes().iter().any(|&b| b >= 0xF0));
            assert_eq!(from_modified_utf8(bytes.as_bytes()), text);
        }
        // Damaged input does not panic.
        for bytes in [&[0xE0][..], &[0xC3], &[0xED, 0xA0, 0x80], &[0xFF, 0x41]] {
            from_modified_utf8(bytes);
        }
    }

    #[test]
    fn a_closed_handle_is_an_error_and_not_freed_memory() {
        static NUMBERS: Handles<Vec<u8>> = Handles::new();
        let first = NUMBERS.add(vec![1]);
        let second = NUMBERS.add(vec![2]);
        let used = NUMBERS.get(first).unwrap();
        assert!(NUMBERS.remove(first).is_some());
        assert_eq!(*used, [1]);
        assert!(NUMBERS.get(first).is_none() && NUMBERS.remove(first).is_none());
        assert_eq!(*NUMBERS.get(second).unwrap(), [2]);
        assert!(NUMBERS.get(0).is_none());
    }
}
