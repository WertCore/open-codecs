//! DirectShow decoder filters for every codec of `oc-codecs`, with per-user
//! and machine-wide registration.

pub mod alloc;
pub mod filter;
pub mod media;

use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::core::{implement, Error, GUID, HRESULT, Interface, IUnknown, PCWSTR, Result};
use windows::Win32::Foundation::{
    BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER,
    HMODULE, S_FALSE, S_OK,
};
use windows::Win32::Media::DirectShow::{
    IBaseFilter, IFilterMapper2, IMediaFilter, REGFILTER2, REGFILTER2_0, REGFILTER2_0_1,
    REGFILTERPINS2, REGPINTYPES, REG_PINFLAG_B_OUTPUT,
};
use windows::Win32::Media::MediaFoundation::{
    CLSID_FilterMapper2, CLSID_LegacyAmFilterCategory, MEDIASUBTYPE_NV12, MEDIASUBTYPE_P010,
    MEDIATYPE_Video,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CLSCTX_INPROC_SERVER, IClassFactory, IClassFactory_Impl, IPersist,
};
use windows::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
};
use windows::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CLASSES_ROOT,
    HKEY_CURRENT_USER, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ,
};

use oc_media::Codec;

use crate::media::subtype_of;

const MERIT_NORMAL: u32 = 0x0060_0000;
const MERIT_UNLIKELY: u32 = 0x0040_0000;
const USER_CLASSES: &str = "Software\\Classes\\";

static OBJECTS: AtomicUsize = AtomicUsize::new(0);
static LOCKS: AtomicUsize = AtomicUsize::new(0);

/// The COM class id of a codec, derived from its stable uid in GUID wire order
/// (`data1..data3` big endian, `data4` raw). Every integration derives its class
/// ids from the same uid, so no integration owns a codec.
pub fn class_id(codec: &dyn Codec) -> GUID {
    let uid = codec.info().uid;
    GUID::from_values(
        u32::from_be_bytes([uid[0], uid[1], uid[2], uid[3]]),
        u16::from_be_bytes([uid[4], uid[5]]),
        u16::from_be_bytes([uid[6], uid[7]]),
        [uid[8], uid[9], uid[10], uid[11], uid[12], uid[13], uid[14], uid[15]],
    )
}

/// Diagnostics: when OC_DSHOW_LOG names a file, append one line per event.
pub fn log_line(text: &str) {
    use std::io::Write;
    use std::sync::OnceLock;
    static LOG: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let path = LOG.get_or_init(|| std::env::var_os("OC_DSHOW_LOG").map(std::path::PathBuf::from));
    if let Some(path) = path {
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(file, "{}", text);
        }
    }
}

/// Create the filter for the interface the caller asked for.
unsafe fn query_filter(filter: &IBaseFilter, iid: &GUID) -> Result<*mut c_void> {
    if *iid == IBaseFilter::IID {
        Ok(filter.cast::<IBaseFilter>()?.into_raw())
    } else if *iid == IMediaFilter::IID {
        Ok(filter.cast::<IMediaFilter>()?.into_raw())
    } else if *iid == IPersist::IID {
        Ok(filter.cast::<IPersist>()?.into_raw())
    } else if *iid == IUnknown::IID {
        Ok(filter.cast::<IUnknown>()?.into_raw())
    } else {
        Err(E_NOINTERFACE.into())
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
        let filter = filter::create_filter(self.this.codec);
        let raw = unsafe { query_filter(&filter, &*riid)? };
        OBJECTS.fetch_add(1, Ordering::Relaxed);
        unsafe { *ppvobject = raw };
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
        factory.cast::<IClassFactory>().map(|value| value.into_raw())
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
        _ => E_FAIL,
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
        guid.data1, guid.data2, guid.data3, guid.data4[0], guid.data4[1], guid.data4[2],
        guid.data4[3], guid.data4[4], guid.data4[5], guid.data4[6], guid.data4[7]
    )
}

unsafe fn module_path() -> String {
    let mut module = HMODULE::default();
    let address = DllRegisterServer as *const u16;
    if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, PCWSTR(address), &mut module)
        .is_err()
    {
        return String::new();
    }
    let mut buffer = vec![0u16; 1024];
    let length = GetModuleFileNameW(module, &mut buffer) as usize;
    String::from_utf16_lossy(&buffer[..length])
}

/// Write a string value, first machine wide, then per user when the machine
/// hive is not writable (regsvr32 without elevation, portable installs).
unsafe fn set_value(key: &str, name: &str, text: &str) -> Result<()> {
    match write_value(HKEY_CLASSES_ROOT, key, name, text) {
        Ok(()) => Ok(()),
        Err(machine_error) => {
            let user_key = format!("{}{}", USER_CLASSES, key);
            match write_value(HKEY_CURRENT_USER, &user_key, name, text) {
                Ok(()) => Ok(()),
                Err(_) => Err(machine_error),
            }
        }
    }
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

unsafe fn register(codecs: &[&'static dyn Codec]) -> Result<()> {
    let path = module_path();
    if path.is_empty() {
        return Err(Error::from(E_FAIL));
    }
    log_line(&format!("register {path}"));
    let mut failure = None;
    for codec in codecs {
        if let Err(error) = register_codec(*codec, &path) {
            log_line(&format!("register {} failed: {error:?}", codec.info().id));
            failure = Some(error);
        }
    }
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

unsafe fn register_codec(codec: &'static dyn Codec, path: &str) -> Result<()> {
    let info = codec.info();
    let clsid = class_id(codec);
    let clsid_key = format!("CLSID\\{}", guid_string(&clsid));
    let inproc_key = format!("{}\\InprocServer32", clsid_key);
    set_value(&clsid_key, "", info.name)?;
    set_value(&clsid_key, "FriendlyName", info.name)?;
    set_value(&inproc_key, "", path)?;
    set_value(&inproc_key, "ThreadingModel", "Both")?;
    if let Err(error) = register_filter_mapper(codec, &clsid) {
        log_line(&format!("filter mapper registration failed for {}: {error:?}", info.id));
    }
    Ok(())
}

/// A decoder that is not complete must not come before one that is: those of
/// Windows are just below normal.
fn merit(codec: &dyn Codec) -> u32 {
    if codec.info().preferred {
        MERIT_NORMAL
    } else {
        MERIT_UNLIKELY
    }
}

unsafe fn register_filter_mapper(codec: &'static dyn Codec, clsid: &GUID) -> Result<()> {
    let mapper: IFilterMapper2 = CoCreateInstance(&CLSID_FilterMapper2, None, CLSCTX_INPROC_SERVER)?;
    let input_subtypes: Vec<GUID> = codec.info().fourccs.iter().map(|&value| subtype_of(value)).collect();
    let input_types: Vec<REGPINTYPES> = input_subtypes.iter().map(pin_type).collect();
    let output_subtypes = [MEDIASUBTYPE_NV12, MEDIASUBTYPE_P010];
    let output_types: Vec<REGPINTYPES> = output_subtypes.iter().map(pin_type).collect();
    let pins = [
        REGFILTERPINS2 {
            dwFlags: 0,
            cInstances: 1,
            nMediaTypes: input_types.len() as u32,
            lpMediaType: input_types.as_ptr(),
            nMediums: 0,
            lpMedium: std::ptr::null(),
            clsPinCategory: std::ptr::null(),
        },
        REGFILTERPINS2 {
            dwFlags: REG_PINFLAG_B_OUTPUT.0 as u32,
            cInstances: 1,
            nMediaTypes: output_types.len() as u32,
            lpMediaType: output_types.as_ptr(),
            nMediums: 0,
            lpMedium: std::ptr::null(),
            clsPinCategory: std::ptr::null(),
        },
    ];
    let registration = REGFILTER2 {
        dwVersion: 2,
        dwMerit: merit(codec),
        Anonymous: REGFILTER2_0 {
            Anonymous2: REGFILTER2_0_1 {
                cPins2: pins.len() as u32,
                rgPins2: pins.as_ptr(),
            },
        },
    };
    let name = to_wide(codec.info().name);
    mapper.RegisterFilter(
        clsid,
        PCWSTR(name.as_ptr()),
        None,
        &CLSID_LegacyAmFilterCategory,
        PCWSTR(name.as_ptr()),
        &registration,
    )?;
    Ok(())
}

fn pin_type(subtype: &GUID) -> REGPINTYPES {
    REGPINTYPES {
        clsMajorType: &MEDIATYPE_Video,
        clsMinorType: subtype,
    }
}

unsafe fn unregister() -> Result<()> {
    let mapper: Result<IFilterMapper2> =
        CoCreateInstance(&CLSID_FilterMapper2, None, CLSCTX_INPROC_SERVER);
    for codec in oc_codecs::all() {
        let info = codec.info();
        let clsid = class_id(*codec);
        if let Ok(mapper) = &mapper {
            let name = to_wide(info.name);
            let _ = mapper.UnregisterFilter(
                &CLSID_LegacyAmFilterCategory,
                PCWSTR(name.as_ptr()),
                &clsid,
            );
        }
        let clsid_key = to_wide(&format!("CLSID\\{}", guid_string(&clsid)));
        let _ = RegDeleteTreeW(HKEY_CLASSES_ROOT, PCWSTR(clsid_key.as_ptr()));
        let user_prefix = format!("{}{}", USER_CLASSES, String::from_utf16_lossy(&clsid_key[..clsid_key.len() - 1]));
        let user_key = to_wide(&user_prefix);
        let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(user_key.as_ptr()));
    }
    Ok(())
}
