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

use std::ffi::CString;
use std::os::raw::{c_char, c_void};

use crate::{decode_heif, pack};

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
const IDX_NEW_STRING_UTF: usize = 167;
const IDX_GET_ARRAY_LENGTH: usize = 171;
const IDX_NEW_BYTE_ARRAY: usize = 176;
const IDX_GET_BYTE_ARRAY_REGION: usize = 200;
const IDX_SET_BYTE_ARRAY_REGION: usize = 208;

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
        return;
    }
    let throw_new: FnThrowNew = slot(env, IDX_THROW_NEW);
    let msg = CString::new(message).unwrap_or_else(|_| CString::new("HEIC decode failed").unwrap());
    throw_new(env, class, msg.as_ptr());
}

/// Kotlin: `org.opencodecs.heicviewer.HeicNative.decode(ByteArray): ByteArray`
///
/// On success returns the packed image documented in `crate` (9-byte
/// big-endian header followed by RGBA).  On failure throws
/// `IllegalArgumentException` with a named `HEIC_UNSUPPORTED[kind]: …`
/// or `HEIC_INVALID: …` message and returns null.
#[no_mangle]
pub extern "system" fn Java_org_opencodecs_heicviewer_HeicNative_decode(
    env: *mut JNIEnv,
    _this: JObject,
    input: JArray,
) -> JArray {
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
    }
    // A decoder panic on corrupt input must never unwind across the
    // FFI boundary into the JVM.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_heif(&bytes).map(|decoded| pack(&decoded))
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
    out
}

/// Kotlin: `org.opencodecs.heicviewer.HeicNative.version(): String`
///
/// Smoke-test entry point: touching the native library from the viewer
/// returns this string before any decode is attempted.
#[no_mangle]
pub extern "system" fn Java_org_opencodecs_heicviewer_HeicNative_version(
    env: *mut JNIEnv,
    _this: JObject,
) -> JObject {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let new_string_utf: FnNewStringUtf = unsafe { slot(env, IDX_NEW_STRING_UTF) };
    let text = CString::new(concat!("oc-heic-jni ", env!("CARGO_PKG_VERSION")))
        .unwrap_or_else(|_| CString::new("oc-heic-jni").unwrap());
    unsafe { new_string_utf(env, text.as_ptr()) }
}
