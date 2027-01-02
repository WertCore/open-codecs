//! Media Foundation decoder transform DLL.
//!
//! Windows only ever needs this glue: the transform drives the neutral
//! interface in `oc-media` (through the codec registry) and speaks
//! `IMFTransform` in both directions. Registering the transform makes every
//! playback path that uses Media Foundation (Films & TV, Photos, Media Player,
//! Edge and so on) pick up the codecs the registry lists.

pub mod media;
pub mod transform;

use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::core::{implement, Error, IUnknown, Interface, Result, GUID, HRESULT, PCWSTR};
use windows::Win32::Foundation::{
    BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, ERROR_FILE_NOT_FOUND,
    ERROR_PATH_NOT_FOUND, ERROR_SUCCESS, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, HMODULE,
    S_FALSE, S_OK,
};
use windows::Win32::Media::MediaFoundation::{
    IMFAttributes, IMFTransform, MFMediaType_Video, MFTRegister, MFTUnregister, MFVideoFormat_NV12,
    MFVideoFormat_P010, MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_SYNCMFT, MFT_REGISTER_TYPE_INFO,
};
use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
use windows::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
};
use windows::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW,
    RegSetValueExW, HKEY, HKEY_CLASSES_ROOT, HKEY_CURRENT_USER, KEY_READ, KEY_WRITE,
    REG_OPTION_NON_VOLATILE, REG_SZ,
};

use oc_media::Codec;

pub use crate::transform::create_transform;

static OBJECTS: AtomicUsize = AtomicUsize::new(0);
static LOCKS: AtomicUsize = AtomicUsize::new(0);

/// Per-user class hive, the fallback when HKEY_CLASSES_ROOT is redirected.
const USER_CLASSES: &str = "Software\\Classes\\";

/// Media Foundation's per-subtype list of preferred decoder class ids. The
/// enum flag `MFT_ENUM_FLAG_SORTANDFILTER` (which packaged players such as
/// the modern Media Player pass) only sees registered transforms that appear
/// here, so `MFTRegister` alone is not enough for a custom DLL.
const PREFERRED_KEY: &str = "MediaFoundation\\Transforms\\Preferred";

/// The Media Foundation class id of a codec. Media Foundation and DirectShow
/// would otherwise collide on the same COM class id, so the marker bytes of
/// the codec's stable uid are mixed with a fixed mask. This never changes once
/// a codec has shipped.
pub fn class_id(codec: &dyn Codec) -> GUID {
    let uid = codec.info().uid;
    let mut data4 = [
        uid[8], uid[9], uid[10], uid[11], uid[12], uid[13], uid[14], uid[15],
    ];
    data4[0] ^= 0x5a;
    data4[7] ^= 0xa5;
    GUID::from_values(
        u32::from_be_bytes([uid[0], uid[1], uid[2], uid[3]]),
        u16::from_be_bytes([uid[4], uid[5]]),
        u16::from_be_bytes([uid[6], uid[7]]),
        data4,
    )
}

/// Create the COM class factory for a codec; used by the DLL and by tests
/// that register a transform locally with MFTRegisterLocal.
pub fn create_class_factory(
    codec: &'static dyn Codec,
) -> windows::Win32::System::Com::IClassFactory {
    Factory { codec }.into()
}

/// Diagnostics: when OC_MFT_LOG names a file, append one line per event.
pub fn log_line(text: &str) {
    use std::io::Write;
    use std::sync::OnceLock;
    static LOG: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let path = LOG.get_or_init(|| std::env::var_os("OC_MFT_LOG").map(std::path::PathBuf::from));
    if let Some(path) = path {
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{text}");
        }
    }
}

#[implement(IClassFactory)]
struct Factory {
    codec: &'static dyn Codec,
}

impl IClassFactory_Impl for Factory_Impl {
    fn CreateInstance(
        &self,
        punkouter: Option<&IUnknown>,
        riid: *const GUID,
        ppvobject: *mut *mut c_void,
    ) -> Result<()> {
        if ppvobject.is_null() || riid.is_null() {
            return Err(E_POINTER.into());
        }
        unsafe { *ppvobject = std::ptr::null_mut() };
        if punkouter.is_some() {
            return Err(CLASS_E_NOAGGREGATION.into());
        }
        let transform = create_transform(self.this.codec);
        let iid = unsafe { &*riid };
        let raw = if *iid == IMFTransform::IID {
            transform
                .cast::<IMFTransform>()
                .map(|value| value.into_raw())
        } else if *iid == IUnknown::IID {
            transform.cast::<IUnknown>().map(|value| value.into_raw())
        } else {
            Err(Error::from(E_NOINTERFACE))
        };
        OBJECTS.fetch_add(1, Ordering::Relaxed);
        unsafe { *ppvobject = raw? };
        Ok(())
    }

    fn LockServer(&self, flock: BOOL) -> Result<()> {
        if flock.as_bool() {
            LOCKS.fetch_add(1, Ordering::Relaxed);
        } else {
            LOCKS.fetch_sub(1, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// # Safety
/// The pointers must be valid, as COM guarantees.
#[no_mangle]
pub unsafe extern "system" fn DllGetClassObject(
    rclsid: *const GUID,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if rclsid.is_null() || riid.is_null() || ppv.is_null() {
        return E_POINTER;
    }
    *ppv = std::ptr::null_mut();
    let Some(codec) = oc_codecs::all()
        .iter()
        .copied()
        .find(|codec| class_id(*codec) == *rclsid)
    else {
        return CLASS_E_CLASSNOTAVAILABLE;
    };
    let factory: IClassFactory = Factory { codec }.into();
    let iid = &*riid;
    let raw = if *iid == IClassFactory::IID {
        factory
            .cast::<IClassFactory>()
            .map(|value| value.into_raw())
    } else if *iid == IUnknown::IID {
        factory.cast::<IUnknown>().map(|value| value.into_raw())
    } else {
        Err(Error::from(E_NOINTERFACE))
    };
    match raw {
        Ok(pointer) => {
            *ppv = pointer;
            S_OK
        }
        Err(error) => error.code(),
    }
}

#[no_mangle]
pub extern "system" fn DllCanUnloadNow() -> HRESULT {
    if OBJECTS.load(Ordering::Acquire) == 0 && LOCKS.load(Ordering::Acquire) == 0 {
        S_OK
    } else {
        S_FALSE
    }
}

#[no_mangle]
pub extern "system" fn DllRegisterServer() -> HRESULT {
    register_dll(oc_codecs::all())
}

fn register_dll(codecs: &[&'static dyn Codec]) -> HRESULT {
    match std::panic::catch_unwind(AssertUnwindSafe(|| unsafe { register(codecs) })) {
        Ok(Ok(())) => S_OK,
        Ok(Err(error)) => {
            log_line(&format!("register failed: {error:?}"));
            E_FAIL
        }
        Err(_) => E_FAIL,
    }
}

#[no_mangle]
pub extern "system" fn DllUnregisterServer() -> HRESULT {
    match std::panic::catch_unwind(|| unsafe { unregister() }) {
        Ok(Ok(())) => S_OK,
        Ok(Err(error)) => {
            log_line(&format!("unregister failed: {error:?}"));
            E_FAIL
        }
        Err(_) => E_FAIL,
    }
}

/// `regsvr32 /n /i:hevc,av1` registers these codecs and no others: ones that
/// were registered before and are not in the list are removed. Without a list,
/// or with `all`, every codec is registered. `/u` removes all of them.
///
/// # Safety
/// `command_line` must be null or point to a string that ends with a zero.
#[no_mangle]
pub unsafe extern "system" fn DllInstall(install: BOOL, command_line: PCWSTR) -> HRESULT {
    if !install.as_bool() {
        return DllUnregisterServer();
    }
    let list = if command_line.is_null() {
        String::new()
    } else {
        String::from_utf16_lossy(command_line.as_wide())
    };
    let list = if list.trim().is_empty() { "all" } else { list.as_str() };
    let codecs = match oc_codecs::select(list) {
        Ok(codecs) => codecs,
        Err(error) => {
            log_line(&format!("install: {error}"));
            return E_INVALIDARG;
        }
    };
    // Those that were not registered cannot be removed, which is no failure.
    let _ = DllUnregisterServer();
    register_dll(&codecs)
}

fn to_wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn value_bytes(text: &str) -> Vec<u8> {
    text.encode_utf16()
        .chain(std::iter::once(0))
        .flat_map(|unit| unit.to_le_bytes())
        .collect()
}

fn guid_string(guid: &GUID) -> String {
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        guid.data1,
        guid.data2,
        guid.data3,
        guid.data4[0],
        guid.data4[1],
        guid.data4[2],
        guid.data4[3],
        guid.data4[4],
        guid.data4[5],
        guid.data4[6],
        guid.data4[7]
    )
}

unsafe fn module_path() -> String {
    let mut module = HMODULE::default();
    let address = DllRegisterServer as *const u16;
    if GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
        PCWSTR(address),
        &mut module,
    )
    .is_err()
    {
        return String::new();
    }
    let mut buffer = vec![0u16; 1024];
    let length = GetModuleFileNameW(module, &mut buffer) as usize;
    String::from_utf16_lossy(&buffer[..length])
}

unsafe fn write_value_on(handle: HKEY, name: &str, text: &str) -> Result<()> {
    let name_wide = to_wide(name);
    let data = value_bytes(text);
    let status = RegSetValueExW(handle, PCWSTR(name_wide.as_ptr()), 0, REG_SZ, Some(&data));
    if status != ERROR_SUCCESS {
        return Err(Error::from(E_FAIL));
    }
    Ok(())
}

unsafe fn write_value(root: HKEY, key: &str, name: &str, text: &str) -> Result<()> {
    let key_wide = to_wide(key);
    let mut handle = HKEY::default();
    let status = RegCreateKeyExW(
        root,
        PCWSTR(key_wide.as_ptr()),
        0,
        PCWSTR::null(),
        REG_OPTION_NON_VOLATILE,
        KEY_WRITE,
        None,
        &mut handle,
        None,
    );
    if status != ERROR_SUCCESS {
        return Err(Error::from(E_FAIL));
    }
    let result = write_value_on(handle, name, text);
    let _ = RegCloseKey(handle);
    result
}

/// Read one string value. `Ok(None)` means the value does not exist; a value
/// of a non-string type is reported as an empty string so callers checking
/// for a specific string leave it alone.
unsafe fn query_value(handle: HKEY, name: &str) -> Result<Option<String>> {
    let name_wide = to_wide(name);
    let mut kind = REG_SZ;
    let mut size = 0u32;
    let status = RegQueryValueExW(
        handle,
        PCWSTR(name_wide.as_ptr()),
        None,
        Some(&mut kind),
        None,
        Some(&mut size),
    );
    if status == ERROR_FILE_NOT_FOUND {
        return Ok(None);
    }
    if status != ERROR_SUCCESS {
        return Err(Error::from(E_FAIL));
    }
    let mut data = vec![0u8; size as usize];
    let mut written = size;
    let status = RegQueryValueExW(
        handle,
        PCWSTR(name_wide.as_ptr()),
        None,
        Some(&mut kind),
        if data.is_empty() {
            None
        } else {
            Some(data.as_mut_ptr())
        },
        Some(&mut written),
    );
    if status == ERROR_FILE_NOT_FOUND {
        return Ok(None);
    }
    if status != ERROR_SUCCESS {
        return Err(Error::from(E_FAIL));
    }
    data.truncate(written as usize);
    if kind != REG_SZ {
        return Ok(Some(String::new()));
    }
    let units: Vec<u16> = data
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let length = units
        .iter()
        .position(|&unit| unit == 0)
        .unwrap_or(units.len());
    Ok(Some(String::from_utf16_lossy(&units[..length])))
}

/// Add a Preferred entry for every subtype that has none. Existing system
/// choices (for example the inbox H.264 decoder) are left untouched.
unsafe fn add_preferred(root: HKEY, key: &str, subtypes: &[GUID], clsid: &GUID) -> Result<()> {
    let key_wide = to_wide(key);
    let mut handle = HKEY::default();
    let status = RegCreateKeyExW(
        root,
        PCWSTR(key_wide.as_ptr()),
        0,
        PCWSTR::null(),
        REG_OPTION_NON_VOLATILE,
        KEY_READ | KEY_WRITE,
        None,
        &mut handle,
        None,
    );
    if status != ERROR_SUCCESS {
        return Err(Error::from(E_FAIL));
    }
    let value = guid_string(clsid);
    let mut result = Ok(());
    for subtype in subtypes {
        let name = guid_string(subtype);
        match query_value(handle, &name) {
            Ok(None) => {
                if let Err(error) = write_value_on(handle, &name, &value) {
                    result = Err(error);
                    break;
                }
            }
            Ok(Some(_)) => {}
            Err(error) => {
                result = Err(error);
                break;
            }
        }
    }
    let _ = RegCloseKey(handle);
    result
}

/// Remove Preferred entries that point at our class id. Values installed by
/// Windows or another decoder (including one for the same subtype) stay.
unsafe fn remove_preferred(root: HKEY, key: &str, subtypes: &[GUID], clsid: &GUID) -> Result<()> {
    let key_wide = to_wide(key);
    let mut handle = HKEY::default();
    let status = RegOpenKeyExW(
        root,
        PCWSTR(key_wide.as_ptr()),
        0,
        KEY_READ | KEY_WRITE,
        &mut handle,
    );
    if status == ERROR_FILE_NOT_FOUND || status == ERROR_PATH_NOT_FOUND {
        return Ok(());
    }
    if status != ERROR_SUCCESS {
        return Err(Error::from(E_FAIL));
    }
    let ours = guid_string(clsid);
    let mut result = Ok(());
    for subtype in subtypes {
        let name = guid_string(subtype);
        match query_value(handle, &name) {
            Ok(Some(text)) if text.eq_ignore_ascii_case(&ours) => {
                let name_wide = to_wide(&name);
                let status = RegDeleteValueW(handle, PCWSTR(name_wide.as_ptr()));
                if status != ERROR_SUCCESS && status != ERROR_FILE_NOT_FOUND {
                    result = Err(Error::from(E_FAIL));
                    break;
                }
            }
            Ok(_) => {}
            Err(error) => {
                result = Err(error);
                break;
            }
        }
    }
    let _ = RegCloseKey(handle);
    result
}

unsafe fn register_codec(codec: &'static dyn Codec, module: &str) -> Result<()> {
    let clsid = class_id(codec);
    let clsid_key = format!("CLSID\\{}", guid_string(&clsid));
    write_value(HKEY_CLASSES_ROOT, &clsid_key, "", codec.info().name)?;
    write_value(
        HKEY_CLASSES_ROOT,
        &format!("{clsid_key}\\InprocServer32"),
        "",
        module,
    )?;
    write_value(
        HKEY_CLASSES_ROOT,
        &format!("{clsid_key}\\InprocServer32"),
        "ThreadingModel",
        "Both",
    )?;
    let subtypes: Vec<GUID> = codec
        .info()
        .fourccs
        .iter()
        .map(|&fourcc| media::subtype_of(fourcc))
        .collect();
    let inputs: Vec<MFT_REGISTER_TYPE_INFO> = subtypes
        .iter()
        .map(|&subtype| MFT_REGISTER_TYPE_INFO {
            guidMajorType: MFMediaType_Video,
            guidSubtype: subtype,
        })
        .collect();
    let outputs = [
        MFT_REGISTER_TYPE_INFO {
            guidMajorType: MFMediaType_Video,
            guidSubtype: MFVideoFormat_NV12,
        },
        MFT_REGISTER_TYPE_INFO {
            guidMajorType: MFMediaType_Video,
            guidSubtype: MFVideoFormat_P010,
        },
    ];
    let name = to_wide(codec.info().name);
    if let Err(error) = MFTRegister(
        clsid,
        MFT_CATEGORY_VIDEO_DECODER,
        PCWSTR(name.as_ptr()),
        MFT_ENUM_FLAG_SYNCMFT.0 as u32,
        Some(&inputs),
        Some(&outputs),
        None::<&IMFAttributes>,
    ) {
        // A failed machine-wide registration (no elevation) must not leave a
        // half written per-user class behind.
        delete_class_keys(&clsid_key);
        return Err(error);
    }
    if codec.info().preferred {
        if let Err(error) = add_preferred(HKEY_CLASSES_ROOT, PREFERRED_KEY, &subtypes, &clsid) {
            log_line(&format!("preferred {} failed: {error:?}", codec.info().id));
            let _ = remove_preferred(HKEY_CLASSES_ROOT, PREFERRED_KEY, &subtypes, &clsid);
            let _ = MFTUnregister(clsid);
            delete_class_keys(&clsid_key);
            return Err(error);
        }
    }
    log_line(&format!("registered {}", codec.info().id));
    Ok(())
}

/// Delete the class keys from both the machine hive and the per-user one. The
/// explicit HKCU delete matters because a non-elevated write through
/// HKEY_CLASSES_ROOT is redirected there and cannot always be removed again
/// through the merged view.
unsafe fn delete_class_keys(clsid_key: &str) {
    let key = to_wide(clsid_key);
    let _ = RegDeleteTreeW(HKEY_CLASSES_ROOT, PCWSTR(key.as_ptr()));
    let user_key = to_wide(&format!(
        "{}{}",
        USER_CLASSES,
        String::from_utf16_lossy(&key[..key.len() - 1])
    ));
    let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(user_key.as_ptr()));
}

unsafe fn register(codecs: &[&'static dyn Codec]) -> Result<()> {
    let module = module_path();
    if module.is_empty() {
        return Err(Error::from(E_FAIL));
    }
    let mut failure = None;
    for codec in codecs {
        if let Err(error) = register_codec(*codec, &module) {
            log_line(&format!("register {} failed: {error:?}", codec.info().id));
            if failure.is_none() {
                failure = Some(error);
            }
        }
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

unsafe fn unregister() -> Result<()> {
    let mut failure = None;
    for codec in oc_codecs::all() {
        let clsid = class_id(*codec);
        if let Err(error) = MFTUnregister(clsid) {
            log_line(&format!("unregister {} failed: {error:?}", codec.info().id));
            if failure.is_none() {
                failure = Some(error);
            }
        }
        let subtypes: Vec<GUID> = codec
            .info()
            .fourccs
            .iter()
            .map(|&fourcc| media::subtype_of(fourcc))
            .collect();
        if let Err(error) = remove_preferred(HKEY_CLASSES_ROOT, PREFERRED_KEY, &subtypes, &clsid) {
            log_line(&format!(
                "unregister preferred {} failed: {error:?}",
                codec.info().id
            ));
            if failure.is_none() {
                failure = Some(error);
            }
        }
        let key = to_wide(&format!("CLSID\\{}", guid_string(&clsid)));
        let _ = RegDeleteTreeW(HKEY_CLASSES_ROOT, PCWSTR(key.as_ptr()));
        let user_key = to_wide(&format!(
            "{}{}",
            USER_CLASSES,
            String::from_utf16_lossy(&key[..key.len() - 1])
        ));
        let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(user_key.as_ptr()));
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempKey(String);

    impl Drop for TempKey {
        fn drop(&mut self) {
            unsafe {
                let key = to_wide(&self.0);
                let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(key.as_ptr()));
            }
        }
    }

    #[test]
    fn preferred_registration_keeps_existing_and_removes_only_ours() {
        unsafe {
            let path = format!("Software\\oc-mft-test-{}", std::process::id());
            let _cleanup = TempKey(path.clone());
            let wide_path = to_wide(&path);
            let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(wide_path.as_ptr()));

            let subtypes = [
                media::subtype_of(oc_media::fourcc(b"HEVC")),
                media::subtype_of(oc_media::fourcc(b"hvc1")),
            ];
            let clsid = GUID::from_u128(0x7a1c5d0e_9b2f_4a63_ebe8_4f0d3c6a9b84);
            let ours = guid_string(&clsid);
            let other = "{11111111-1111-1111-1111-111111111111}";
            let system = "{62CE7E72-4C71-4D20-B15D-452831A87D9D}";
            let unrelated = "{00000000-0000-0000-0000-000000000000}";

            // An existing choice for one of our subtypes and an unrelated
            // entry must both survive registration and unregistration.
            write_value(HKEY_CURRENT_USER, &path, &guid_string(&subtypes[0]), system).unwrap();
            write_value(HKEY_CURRENT_USER, &path, unrelated, other).unwrap();

            add_preferred(HKEY_CURRENT_USER, &path, &subtypes, &clsid).unwrap();
            add_preferred(HKEY_CURRENT_USER, &path, &subtypes, &clsid).unwrap();

            let mut handle = HKEY::default();
            assert_eq!(
                RegOpenKeyExW(
                    HKEY_CURRENT_USER,
                    PCWSTR(wide_path.as_ptr()),
                    0,
                    KEY_READ,
                    &mut handle,
                ),
                ERROR_SUCCESS
            );
            assert_eq!(
                query_value(handle, &guid_string(&subtypes[0]))
                    .unwrap()
                    .as_deref(),
                Some(system)
            );
            assert_eq!(
                query_value(handle, &guid_string(&subtypes[1]))
                    .unwrap()
                    .as_deref(),
                Some(ours.as_str())
            );
            assert_eq!(
                query_value(handle, unrelated).unwrap().as_deref(),
                Some(other)
            );
            let _ = RegCloseKey(handle);

            remove_preferred(HKEY_CURRENT_USER, &path, &subtypes, &clsid).unwrap();

            let mut handle = HKEY::default();
            assert_eq!(
                RegOpenKeyExW(
                    HKEY_CURRENT_USER,
                    PCWSTR(wide_path.as_ptr()),
                    0,
                    KEY_READ,
                    &mut handle,
                ),
                ERROR_SUCCESS
            );
            assert_eq!(
                query_value(handle, &guid_string(&subtypes[0]))
                    .unwrap()
                    .as_deref(),
                Some(system)
            );
            assert!(query_value(handle, &guid_string(&subtypes[1]))
                .unwrap()
                .is_none());
            assert_eq!(
                query_value(handle, unrelated).unwrap().as_deref(),
                Some(other)
            );
            let _ = RegCloseKey(handle);

            // Repeating the removal and removing from a missing key are no-ops.
            remove_preferred(HKEY_CURRENT_USER, &path, &subtypes, &clsid).unwrap();
            remove_preferred(
                HKEY_CURRENT_USER,
                "Software\\oc-mft-test-missing",
                &subtypes,
                &clsid,
            )
            .unwrap();
        }
    }
}
