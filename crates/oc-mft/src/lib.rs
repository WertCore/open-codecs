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
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::core::{implement, Error, IUnknown, Interface, Result, GUID, HRESULT, PCWSTR};
use windows::Win32::Foundation::{
    BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_NOINTERFACE, E_POINTER,
    HMODULE, S_FALSE, S_OK,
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
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CLASSES_ROOT,
    HKEY_CURRENT_USER, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ,
};

use oc_media::Codec;

pub use crate::transform::create_transform;

static OBJECTS: AtomicUsize = AtomicUsize::new(0);
static LOCKS: AtomicUsize = AtomicUsize::new(0);

/// Per-user class hive, the fallback when HKEY_CLASSES_ROOT is redirected.
const USER_CLASSES: &str = "Software\\Classes\\";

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
    match std::panic::catch_unwind(|| unsafe { register() }) {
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

unsafe fn write_value(root: HKEY, key: &str, name: &str, text: &str) -> Result<()> {
    let key_wide = to_wide(key);
    let name_wide = to_wide(name);
    let data = value_bytes(text);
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
    if status.0 != 0 {
        return Err(Error::from(E_FAIL));
    }
    let status = RegSetValueExW(handle, PCWSTR(name_wide.as_ptr()), 0, REG_SZ, Some(&data));
    let _ = RegCloseKey(handle);
    if status.0 != 0 {
        return Err(Error::from(E_FAIL));
    }
    Ok(())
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
    let inputs: Vec<MFT_REGISTER_TYPE_INFO> = codec
        .info()
        .fourccs
        .iter()
        .map(|fourcc| MFT_REGISTER_TYPE_INFO {
            guidMajorType: MFMediaType_Video,
            guidSubtype: media::subtype_of(*fourcc),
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

unsafe fn register() -> Result<()> {
    let module = module_path();
    if module.is_empty() {
        return Err(Error::from(E_FAIL));
    }
    let mut failure = None;
    for codec in oc_codecs::all() {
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