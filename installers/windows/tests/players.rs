//! Looks for the installed codecs the way players do, and checks that they
//! find those that were chosen and no others. Build it for 32 bits, too, for
//! what 32-bit players see. Nothing is checked if nothing is installed.
#![cfg(windows)]

use oc_media::Codec;
use windows::core::{w, PCWSTR};
use windows::Win32::Media::DirectShow::{IBaseFilter, IFilterMapper2};
use windows::Win32::Media::MediaFoundation::{
    CLSID_FilterMapper2, IMFActivate, IMFTransform, MFMediaType_Video, MFStartup, MFTEnumEx,
    MFT_TRANSFORM_CLSID_Attribute, MEDIATYPE_Video, MFSTARTUP_LITE, MFT_CATEGORY_VIDEO_DECODER,
    MFT_ENUM_FLAG_SYNCMFT, MFT_REGISTER_TYPE_INFO, MF_VERSION,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, IEnumMoniker, CLSCTX_INPROC_SERVER,
    COINIT_MULTITHREADED,
};
use windows::Win32::System::Registry::{
    RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RRF_SUBKEY_WOW6464KEY,
};

/// `MERIT_UNLIKELY`. Players connect no filter below it on their own.
const LOWEST_MERIT: u32 = 0x0040_0000;

/// The codecs that the setup says are installed.
fn installed() -> Option<Vec<String>> {
    let mut text = [0u16; 512];
    let mut size = std::mem::size_of_val(&text) as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            w!("Software\\open-codecs"),
            w!("Codecs"),
            RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY,
            None,
            Some(text.as_mut_ptr().cast()),
            Some(&mut size),
        )
    };
    status.is_ok().then(|| {
        let text = unsafe { PCWSTR(text.as_ptr()).to_string() }.expect("UTF-16");
        text.split(',').map(str::to_string).collect()
    })
}

fn media_foundation_finds(codec: &'static dyn Codec, fourcc: u32) -> bool {
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: oc_mft::media::subtype_of(fourcc),
    };
    let mut list: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0;
    unsafe {
        let category = MFT_CATEGORY_VIDEO_DECODER;
        MFTEnumEx(category, MFT_ENUM_FLAG_SYNCMFT, Some(&input), None, &mut list, &mut count)
            .expect("MFTEnumEx");
        let ours = oc_mft::class_id(codec);
        let mut found = false;
        for index in 0..count as usize {
            let activate = list.add(index).read().expect("an activation object");
            found |= activate.GetGUID(&MFT_TRANSFORM_CLSID_Attribute).is_ok_and(|id| id == ours);
        }
        CoTaskMemFree(Some(list as *const _));
        found
    }
}

fn direct_show_finds(codec: &'static dyn Codec, fourcc: u32) -> bool {
    let types = [MEDIATYPE_Video, oc_dshow::media::subtype_of(fourcc)];
    let ours = oc_dshow::class_id(codec);
    unsafe {
        let mapper: IFilterMapper2 =
            CoCreateInstance(&CLSID_FilterMapper2, None, CLSCTX_INPROC_SERVER).expect("mapper");
        let mut list: Option<IEnumMoniker> = None;
        mapper
            .EnumMatchingFilters(
                &mut list,
                0,
                true,
                LOWEST_MERIT,
                true,
                1,
                Some(types.as_ptr()),
                None,
                None,
                false,
                false,
                0,
                None,
                None,
                None,
            )
            .expect("EnumMatchingFilters");
        let Some(list) = list else { return false };
        let mut next = [None];
        while list.Next(&mut next, None).is_ok() {
            let Some(moniker) = next[0].take() else { break };
            let filter = moniker.BindToObject::<_, _, IBaseFilter>(None, None);
            if filter.is_ok_and(|filter| filter.GetClassID().is_ok_and(|id| id == ours)) {
                return true;
            }
        }
        false
    }
}

#[test]
fn players_find_the_chosen_codecs() {
    let Some(installed) = installed() else {
        println!("skip: open-codecs is not installed");
        return;
    };
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED).ok().expect("COM");
        MFStartup(MF_VERSION, MFSTARTUP_LITE).expect("Media Foundation");
    }
    let mut wrong = Vec::new();
    for &codec in oc_codecs::all() {
        let info = codec.info();
        let expected = installed.iter().any(|id| id == info.id);
        println!("{}: {}", info.id, if expected { "installed" } else { "not installed" });
        let mut check = |what: String, found: bool| {
            if found != expected {
                wrong.push(format!("{}: {what} is {found}", info.id));
            }
        };
        unsafe {
            let class = oc_mft::class_id(codec);
            let made = CoCreateInstance::<_, IMFTransform>(&class, None, CLSCTX_INPROC_SERVER);
            check(format!("transform {class:?}"), made.is_ok());
            let class = oc_dshow::class_id(codec);
            let made = CoCreateInstance::<_, IBaseFilter>(&class, None, CLSCTX_INPROC_SERVER);
            check(format!("filter {class:?}"), made.is_ok());
        }
        for &fourcc in info.fourccs {
            let name = oc_media::fourcc_text(fourcc);
            check(format!("Media Foundation, {name}"), media_foundation_finds(codec, fourcc));
            check(format!("DirectShow, {name}"), direct_show_finds(codec, fourcc));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
