//! The few registry calls the setup needs, all below `HKEY_LOCAL_MACHINE`.

use windows::core::{HSTRING, PCWSTR};
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
use windows::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegGetValueW, RegSetValueExW, HKEY,
    HKEY_LOCAL_MACHINE, KEY_WRITE, REG_DWORD, REG_OPTION_NON_VOLATILE, REG_SZ, RRF_RT_REG_SZ,
};

pub enum Value<'a> {
    Text(&'a str),
    Number(u32),
}

pub fn write(key: &str, values: &[(&str, Value)]) -> Result<(), String> {
    let path = HSTRING::from(key);
    let mut handle = HKEY::default();
    let status = unsafe {
        RegCreateKeyExW(
            HKEY_LOCAL_MACHINE,
            &path,
            0,
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut handle,
            None,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(format!("cannot write the registry key {key}: {}", status.to_hresult().message()));
    }
    let mut result = Ok(());
    for (name, value) in values {
        let (kind, data): (_, Vec<u8>) = match value {
            Value::Text(text) => {
                (REG_SZ, text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect())
            }
            Value::Number(number) => (REG_DWORD, number.to_le_bytes().to_vec()),
        };
        let status = unsafe { RegSetValueExW(handle, &HSTRING::from(*name), 0, kind, Some(&data)) };
        if status != ERROR_SUCCESS {
            result = Err(format!("cannot write {name} in {key}: {}", status.to_hresult().message()));
        }
    }
    let _ = unsafe { RegCloseKey(handle) };
    result
}

pub fn read(key: &str, name: &str) -> Option<String> {
    let mut buffer = [0u16; 1024];
    let mut size = std::mem::size_of_val(&buffer) as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            &HSTRING::from(key),
            &HSTRING::from(name),
            RRF_RT_REG_SZ,
            None,
            Some(buffer.as_mut_ptr().cast()),
            Some(&mut size),
        )
    };
    let end = buffer.iter().position(|&unit| unit == 0).unwrap_or(buffer.len());
    (status == ERROR_SUCCESS).then(|| String::from_utf16_lossy(&buffer[..end]))
}

/// Deletes a key with all below it. It is fine if there is none.
pub fn delete(key: &str) -> Result<(), String> {
    match unsafe { RegDeleteTreeW(HKEY_LOCAL_MACHINE, &HSTRING::from(key)) } {
        ERROR_SUCCESS | ERROR_FILE_NOT_FOUND => Ok(()),
        status => Err(format!("cannot remove the registry key {key}: {}", status.to_hresult().message())),
    }
}
