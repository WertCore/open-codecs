//! End-to-end check: register the transform for this process only, then let
//! the Media Foundation source reader demux and decode a real MP4 through it.

use std::sync::Once;

use oc_codecs::HEVC;
use windows::core::PCWSTR;
use windows::Win32::Media::MediaFoundation::{
    IMFActivate, IMFAttributes, IMFMediaType, IMFTransform, MFCreateAttributes, MFCreateMediaType,
    MFCreateSourceReaderFromURL, MFMediaType_Video, MFStartup, MFTEnumEx, MFTRegisterLocal,
    MFTUnregisterLocal, MFVideoFormat_HEVC, MFVideoFormat_NV12, MFVideoFormat_P010, MFSTARTUP_FULL,
    MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL, MFT_REGISTER_TYPE_INFO, MF_MT_MAJOR_TYPE,
    MF_MT_SUBTYPE, MF_SOURCE_READER_ALL_STREAMS, MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING,
    MF_VERSION,
};
use windows::Win32::System::Com::{CoInitializeEx, CoTaskMemFree, COINIT_MULTITHREADED};

const FIRST_VIDEO: u32 = 0xFFFF_FFFC;

fn startup() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _ = MFStartup(MF_VERSION, MFSTARTUP_FULL);
    });
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn clip_path() -> Option<std::path::PathBuf> {
    let clips = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/clips");
    let mut names: Vec<_> = std::fs::read_dir(&clips)
        .ok()?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension().and_then(|extension| extension.to_str()) == Some("mp4"))
                .then_some(path)
        })
        .collect();
    names.sort();
    if let Some(name) = std::env::var_os("OC_TEST_CLIP") {
        names.retain(|path| {
            path.file_name()
                .map(|value| value == &name)
                .unwrap_or(false)
        });
    }
    names.into_iter().find(|path| {
        let movie = path.to_str().and_then(|path| oc_mp4::open(path).ok());
        let entry = movie.and_then(|movie| movie.video_track()?.sample_entry.clone());
        entry.is_some_and(|entry| entry.hvc_c.is_some())
    })
}

#[test]
fn source_reader_decodes_through_the_local_transform() {
    startup();
    let Some(path) = clip_path() else {
        eprintln!("no clip");
        return;
    };
    let input = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: MFVideoFormat_HEVC,
    };
    let output = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: MFVideoFormat_NV12,
    };
    let output_p010 = MFT_REGISTER_TYPE_INFO {
        guidMajorType: MFMediaType_Video,
        guidSubtype: MFVideoFormat_P010,
    };
    let factory = oc_mft::create_class_factory(&HEVC);
    let name = wide("OC HEVC Decoder MFT");
    unsafe {
        MFTRegisterLocal(
            &factory,
            &MFT_CATEGORY_VIDEO_DECODER,
            PCWSTR(name.as_ptr()),
            1,
            Some(&[input]),
            Some(&[output, output_p010]),
        )
        .unwrap();
    }
    // The transform must now be enumerated by Media Foundation.
    let mut activations: *mut Option<IMFActivate> = std::ptr::null_mut();
    let mut count = 0u32;
    unsafe {
        MFTEnumEx(
            MFT_CATEGORY_VIDEO_DECODER,
            MFT_ENUM_FLAG_ALL,
            Some(&input),
            Some(&output),
            &mut activations,
            &mut count,
        )
        .unwrap();
    }
    assert!(count >= 1, "locally registered MFT was not enumerated");
    let mut found = false;
    unsafe {
        for index in 0..count as usize {
            let activation = std::ptr::read(activations.add(index));
            if let Some(activation) = activation.clone() {
                if let Ok(transform) = activation.ActivateObject::<IMFTransform>() {
                    let mut inputs = 0u32;
                    let mut outputs = 0u32;
                    if transform.GetStreamCount(&mut inputs, &mut outputs).is_ok()
                        && (inputs, outputs) == (1, 1)
                    {
                        found = true;
                    }
                }
            }
        }
        CoTaskMemFree(Some(activations as *const _));
    }
    assert!(found, "enumerated transform could not be activated");

    let url = wide(path.to_str().unwrap());
    unsafe {
        let mut attributes: Option<IMFAttributes> = None;
        MFCreateAttributes(&mut attributes, 1).unwrap();
        let attributes = attributes.unwrap();
        attributes
            .SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)
            .unwrap();
        let reader = MFCreateSourceReaderFromURL(PCWSTR(url.as_ptr()), &attributes).unwrap();
        reader
            .SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)
            .unwrap();
        reader.SetStreamSelection(FIRST_VIDEO, true).unwrap();
        let media_type: IMFMediaType = MFCreateMediaType().unwrap();
        media_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)
            .unwrap();
        media_type
            .SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12)
            .unwrap();
        reader
            .SetCurrentMediaType(FIRST_VIDEO, None, &media_type)
            .unwrap();
        let mut frames = 0u32;
        loop {
            let mut actual_stream = 0u32;
            let mut flags = 0u32;
            let mut timestamp = 0i64;
            let mut sample: Option<windows::Win32::Media::MediaFoundation::IMFSample> = None;
            let result = reader.ReadSample(
                FIRST_VIDEO,
                0,
                Some(&mut actual_stream),
                Some(&mut flags),
                Some(&mut timestamp),
                Some(&mut sample),
            );
            if result.is_err() {
                break;
            }
            if flags & 0x2 != 0 {
                break;
            }
            if sample.is_some() {
                frames += 1;
            }
            if frames >= 5 {
                break;
            }
        }
        assert!(frames > 0, "source reader delivered no decoded frames");
    }
    unsafe {
        let _ = MFTUnregisterLocal(&factory);
    }
}
