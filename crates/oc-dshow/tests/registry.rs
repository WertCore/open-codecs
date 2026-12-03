//! Prove that the filter a player would find is the filter we built: read the
//! COM registration back out of the registry, create the class through COM and
//! inspect the pins. Skips when the DLL has not been registered on this
//! machine, so a clean checkout can still run the suite.

use oc_codecs::all;
use oc_media::Codec;
use windows::core::{GUID, PCWSTR};
use windows::Win32::Foundation::ERROR_SUCCESS;
use windows::Win32::Media::DirectShow::{IBaseFilter, PINDIR_INPUT, PINDIR_OUTPUT};
use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
use windows::Win32::System::Registry::{RegCloseKey, RegGetValueW, HKEY, HKEY_CLASSES_ROOT, RRF_RT_REG_SZ};

fn registered_server(clsid: &GUID) -> Option<String> {
    let key = format!(
        "CLSID\\{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}\\InprocServer32",
        clsid.data1, clsid.data2, clsid.data3,
        clsid.data4[0], clsid.data4[1], clsid.data4[2], clsid.data4[3],
        clsid.data4[4], clsid.data4[5], clsid.data4[6], clsid.data4[7]
    );
    let key: Vec<u16> = key.encode_utf16().chain(Some(0)).collect();
    let mut buffer = vec![0u16; 1024];
    let mut size = (buffer.len() * 2) as u32;
    let mut key_handle = HKEY::default();
    let status = unsafe {
        windows::Win32::System::Registry::RegOpenKeyExW(
            HKEY_CLASSES_ROOT,
            PCWSTR(key.as_ptr()),
            0,
            windows::Win32::System::Registry::KEY_READ,
            &mut key_handle,
        )
    };
    if status != ERROR_SUCCESS {
        return None;
    }
    let status = unsafe {
        RegGetValueW(
            key_handle,
            PCWSTR::null(),
            PCWSTR::null(),
            RRF_RT_REG_SZ,
            None,
            Some(buffer.as_mut_ptr() as *mut _),
            Some(&mut size),
        )
    };
    let _ = unsafe { RegCloseKey(key_handle) };
    if status != ERROR_SUCCESS || size < 2 {
        return None;
    }
    let text = String::from_utf16_lossy(&buffer[..(size as usize / 2).saturating_sub(1)]);
    Some(text.trim_end_matches('\0').to_string())
}

/// Every registered codec class can be created by a player and exposes one
/// input and one output pin.
#[test]
fn registered_filters_create_through_com() {
    let _ = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    for codec in all() {
        let clsid = oc_dshow::class_id(*codec);
        let Some(server) = registered_server(&clsid) else {
            println!("skip: {} is not registered on this machine", codec.info().id);
            continue;
        };
        assert!(
            std::path::Path::new(&server).exists(),
            "registered server {server} is missing"
        );
        let filter: IBaseFilter = unsafe { CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER) }
            .expect("CoCreateInstance on the registered class");
        let class = unsafe { filter.GetClassID().unwrap() };
        assert_eq!(class, clsid);
        let mut info = windows::Win32::Media::DirectShow::FILTER_INFO::default();
        unsafe { filter.QueryFilterInfo(&mut info).unwrap() };
        let name = String::from_utf16_lossy(
            &info
                .achName
                .iter()
                .copied()
                .take_while(|c| *c != 0)
                .collect::<Vec<_>>(),
        );
        assert_eq!(name, codec.info().name);
        // The filter is not in a graph, so QueryFilterInfo must report no graph.
        assert!(info.pGraph.is_none());
        let pins = unsafe { filter.EnumPins().unwrap() };
        let mut found = Vec::new();
        loop {
            let mut pin = [None; 1];
            let mut returned = 0;
            let status = unsafe { pins.Next(&mut pin, Some(&mut returned)) };
            if status.is_err() || returned == 0 {
                break;
            }
            let pin = pin[0].take().unwrap();
            let direction = unsafe { pin.QueryDirection().unwrap() };
            let mut info = windows::Win32::Media::DirectShow::PIN_INFO::default();
            unsafe { pin.QueryPinInfo(&mut info).unwrap() };
            let pin_name = String::from_utf16_lossy(
                &info
                    .achName
                    .iter()
                    .copied()
                    .take_while(|c| *c != 0)
                    .collect::<Vec<_>>(),
            );
            if direction == PINDIR_INPUT {
                assert!(!pin_name.is_empty());
            }
            found.push((direction, pin_name));
        }
        assert_eq!(found.len(), 2, "pins: {found:?}");
        assert!(found.iter().any(|(d, _)| *d == PINDIR_INPUT));
        assert!(found.iter().any(|(d, _)| *d == PINDIR_OUTPUT));
    }
}
