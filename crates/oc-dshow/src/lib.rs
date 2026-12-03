//! Per-user and machine-wide filter registration.

pub mod alloc;
pub mod conv;
pub mod filter;
pub mod media;

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::core::{implement, Error, GUID, HRESULT, Interface, IUnknown, PCWSTR, Result};
use windows::Win32::Foundation::{
    BOOL, CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_FAIL, E_NOINTERFACE, E_POINTER,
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

use crate::media::{
    CLSID_DECODER, MEDIASUBTYPE_HEVC, MEDIASUBTYPE_HEV1, MEDIASUBTYPE_HVC1, MEDIASUBTYPE_H265,
};

const FILTER_NAME: &str = "OC HEVC Decoder";
const MERIT_NORMAL: u32 = 0x0060_0000;
const USER_CLASSES: &str = "Software\\Classes\\";

static OBJECTS: AtomicUsize = AtomicUsize::new(0);
static LOCKS: AtomicUsize = AtomicUsize::new(0);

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
struct Factory;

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
        let filter = filter::create_filter();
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
    if *rclsid != CLSID_DECODER {
        return CLASS_E_CLASSNOTAVAILABLE;
    }
    let factory: IClassFactory = Factory.into();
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
        _ => E_FAIL,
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
        guid.data1, guid.data2, guid.data3, guid.data4[0], guid.data4[1], guid.data4[2],
        guid.data4[3], guid.data4[4], guid.data4[5], guid.data4[6], guid.data4[7]
    )
}

unsafe fn module_path() -> String {
    let mut module = HMODULE::default();
    let address = DllRegisterServer as *const u16;
    if GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, PCWSTR(address), &mut module).is_err() {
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

unsafe fn register() -> Result<()> {
    let path = module_path();
    if path.is_empty() {
        return Err(Error::from(E_FAIL));
    }
    log_line(&format!("register {path}"));
    let clsid = guid_string(&CLSID_DECODER);
    let clsid_key = format!("CLSID\\{}", clsid);
    let inproc_key = format!("{}\\InprocServer32", clsid_key);
    set_value(&clsid_key, "", FILTER_NAME)?;
    set_value(&clsid_key, "FriendlyName", FILTER_NAME)?;
    set_value(&inproc_key, "", &path)?;
    set_value(&inproc_key, "ThreadingModel", "Both")?;
    if let Err(error) = register_filter_mapper() {
        log_line(&format!("filter mapper registration failed: {error:?}"));
    }
    Ok(())
}

unsafe fn register_filter_mapper() -> Result<()> {
    let mapper: IFilterMapper2 = CoCreateInstance(&CLSID_FilterMapper2, None, CLSCTX_INPROC_SERVER)?;
    let input_types = [
        pin_type(MEDIASUBTYPE_HEVC),
        pin_type(MEDIASUBTYPE_H265),
        pin_type(MEDIASUBTYPE_HVC1),
        pin_type(MEDIASUBTYPE_HEV1),
    ];
    let output_types = [pin_type(MEDIASUBTYPE_NV12), pin_type(MEDIASUBTYPE_P010)];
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
        dwMerit: MERIT_NORMAL,
        Anonymous: REGFILTER2_0 {
            Anonymous2: REGFILTER2_0_1 {
                cPins2: pins.len() as u32,
                rgPins2: pins.as_ptr(),
            },
        },
    };
    let name = to_wide(FILTER_NAME);
    mapper.RegisterFilter(
        &CLSID_DECODER,
        PCWSTR(name.as_ptr()),
        None,
        &CLSID_LegacyAmFilterCategory,
        PCWSTR(name.as_ptr()),
        &registration,
    )?;
    Ok(())
}

fn pin_type(subtype: GUID) -> REGPINTYPES {
    REGPINTYPES {
        clsMajorType: &MEDIATYPE_Video,
        clsMinorType: &subtype,
    }
}

unsafe fn unregister() -> Result<()> {
    let name = to_wide(FILTER_NAME);
    let mapper: Result<IFilterMapper2> =
        CoCreateInstance(&CLSID_FilterMapper2, None, CLSCTX_INPROC_SERVER);
    if let Ok(mapper) = mapper {
        let _ = mapper.UnregisterFilter(
            &CLSID_LegacyAmFilterCategory,
            PCWSTR(name.as_ptr()),
            &CLSID_DECODER,
        );
    }
    let clsid = to_wide(&format!("CLSID\\{}", guid_string(&CLSID_DECODER)));
    let _ = RegDeleteTreeW(HKEY_CLASSES_ROOT, PCWSTR(clsid.as_ptr()));
    let user_clsid = to_wide(&format!("{}{}", USER_CLASSES, String::from_utf16_lossy(&clsid[..clsid.len() - 1])));
    let _ = RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(user_clsid.as_ptr()));
    Ok(())
}

