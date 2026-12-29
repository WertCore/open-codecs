//! Drive the Media Foundation transform exactly the way the Media Foundation
//! pipeline does and check every delivered frame against a direct decode.

use std::mem::ManuallyDrop;
use std::sync::Once;

use oc_codecs::HEVC;
use oc_media::convert::{to_nv12, to_p010};
use oc_media::{Codec, Frame};
use windows::core::PCWSTR;
use windows::core::{Interface, GUID, HRESULT};
use windows::Win32::Foundation::FreeLibrary;
use windows::Win32::Foundation::S_OK;
use windows::Win32::Media::MediaFoundation::{
    IMFMediaBuffer, IMFSample, IMFTransform, MFCreateMemoryBuffer, MFCreateSample, MFStartup,
    MFVideoFormat_NV12, MFVideoFormat_P010, MFSTARTUP_FULL, MFSTARTUP_NOSOCKET,
    MFT_MESSAGE_NOTIFY_END_OF_STREAM, MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE,
    MF_VERSION,
};
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

fn startup() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _ = MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET | MFSTARTUP_FULL);
    });
}

struct Clip {
    name: String,
    width: u32,
    height: u32,
    samples: Vec<Vec<u8>>,
    entry: oc_mp4::hvcc::SampleEntry,
}

impl Clip {
    fn annex_b(&self) -> Vec<u8> {
        let hvcc = self.entry.hvc_c.as_ref().unwrap();
        let mut data = Vec::new();
        for nal_type in [32u8, 33, 34] {
            for nal in hvcc.nal_units(nal_type) {
                data.extend_from_slice(&[0, 0, 0, 1]);
                data.extend_from_slice(nal);
            }
        }
        data
    }
}

fn load(prefer_ten_bit: bool) -> Option<Clip> {
    let clips = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/clips");
    let mut candidates: Vec<std::path::PathBuf> = std::fs::read_dir(&clips)
        .ok()?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension().and_then(|extension| extension.to_str()) == Some("mp4"))
                .then_some(path)
        })
        .collect();
    candidates.sort();
    if let Some(name) = std::env::var_os("OC_TEST_CLIP") {
        candidates.retain(|path| path.file_name().map(|n| n == &name).unwrap_or(false));
    }
    let mut chosen = None;
    for path in candidates {
        let Ok(movie) = oc_mp4::open(path.to_str()?) else {
            continue;
        };
        let Some(track) = movie.video_track() else {
            continue;
        };
        let Some(entry) = &track.sample_entry else {
            continue;
        };
        let Some(hvcc) = &entry.hvc_c else {
            continue;
        };
        let count = track.sample_count();
        if count < 2 || count > 40 {
            continue;
        }
        let ten_bit = hvcc.bit_depth_luma_minus8 > 0;
        if ten_bit != prefer_ten_bit {
            continue;
        }
        let mut file = std::fs::File::open(&path).ok()?;
        let samples: Vec<Vec<u8>> = track
            .sample_table()
            .iter()
            .map(|&(offset, size)| oc_mp4::read_at(&mut file, offset, size as usize).ok())
            .collect::<Option<_>>()?;
        chosen = Some(Clip {
            name: path.file_name()?.to_string_lossy().to_string(),
            width: entry.width as u32,
            height: entry.height as u32,
            samples,
            entry: entry.clone(),
        });
        break;
    }
    chosen
}

fn make_input_sample(data: &[u8], time: i64) -> IMFSample {
    unsafe {
        let sample = MFCreateSample().unwrap();
        let buffer = MFCreateMemoryBuffer(data.len() as u32).unwrap();
        let mut pointer = std::ptr::null_mut();
        let mut maximum = 0u32;
        buffer.Lock(&mut pointer, Some(&mut maximum), None).unwrap();
        std::ptr::copy_nonoverlapping(data.as_ptr(), pointer, data.len());
        buffer.SetCurrentLength(data.len() as u32).unwrap();
        buffer.Unlock().unwrap();
        sample.AddBuffer(&buffer).unwrap();
        sample.SetSampleTime(time).unwrap();
        sample.SetSampleDuration(333_667).unwrap();
        sample
    }
}

fn read_sample(sample: &IMFSample) -> Vec<u8> {
    unsafe {
        let buffer: IMFMediaBuffer = sample.ConvertToContiguousBuffer().unwrap();
        let mut pointer = std::ptr::null_mut();
        let mut maximum = 0u32;
        let mut current = 0u32;
        buffer
            .Lock(&mut pointer, Some(&mut maximum), Some(&mut current))
            .unwrap();
        let data = std::slice::from_raw_parts(pointer, current as usize).to_vec();
        buffer.Unlock().unwrap();
        data
    }
}

fn output_sample(size: usize) -> IMFSample {
    unsafe {
        let sample = MFCreateSample().unwrap();
        let buffer = MFCreateMemoryBuffer(size as u32).unwrap();
        sample.AddBuffer(&buffer).unwrap();
        sample
    }
}

fn drain(
    transform: &IMFTransform,
    width: u32,
    height: u32,
    ten_bit: bool,
    frames: &mut Vec<Vec<u8>>,
) {
    let subtype = if ten_bit {
        MFVideoFormat_P010
    } else {
        MFVideoFormat_NV12
    };
    loop {
        let size = oc_mft::media::frame_bytes(width, height, ten_bit);
        let sample = output_sample(size);
        let mut buffer = windows::Win32::Media::MediaFoundation::MFT_OUTPUT_DATA_BUFFER {
            dwStreamID: 0,
            pSample: ManuallyDrop::new(Some(sample.clone())),
            dwStatus: 0,
            pEvents: ManuallyDrop::new(None),
        };
        let mut status = 0u32;
        match unsafe { transform.ProcessOutput(0, std::slice::from_mut(&mut buffer), &mut status) }
        {
            Ok(()) => frames.push(read_sample(&sample)),
            Err(error) if error.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => break,
            Err(error) if error.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                let out = unsafe { transform.GetOutputAvailableType(0, 0) }.unwrap();
                let (new_width, new_height) = oc_mft::media::frame_size(&out).unwrap();
                let rate = oc_mft::media::frame_rate(&out).unwrap_or((30, 1));
                let output_type =
                    oc_mft::media::video_type(subtype, new_width, new_height, rate).unwrap();
                unsafe { transform.SetOutputType(0, Some(&output_type), 0) }.unwrap();
            }
            Err(error) => panic!("ProcessOutput failed: {error:?}"),
        }
    }
}

fn expected(clip: &Clip, ten_bit: bool) -> Vec<Vec<u8>> {
    let mut decoder = HEVC.create();
    let hvcc = clip.entry.hvc_c.as_ref().unwrap();
    for nal_type in [32u8, 33, 34] {
        for nal in hvcc.nal_units(nal_type) {
            decoder.decode(nal).unwrap();
        }
    }
    let mut frames = Vec::new();
    for sample in &clip.samples {
        for nal in oc_mp4::sample_nals(sample, &clip.entry) {
            if let Some(picture) = decoder.decode(&nal).unwrap() {
                frames.push(pack(&picture, ten_bit));
            }
        }
    }
    for picture in decoder.flush() {
        let picture = picture.expect("decode");
        frames.push(pack(&picture, ten_bit));
    }
    frames
}

fn pack(picture: &Frame, ten_bit: bool) -> Vec<u8> {
    if ten_bit {
        to_p010(picture).data
    } else {
        to_nv12(picture).data
    }
}

fn decode_through_mft(clip: &Clip, ten_bit: bool) -> (Vec<Vec<u8>>, Vec<i64>) {
    let transform = oc_mft::create_transform(&HEVC);
    let rate = (30u32, 1u32);
    let input_type =
        oc_mft::media::input_type(&HEVC, clip.width, clip.height, rate, &clip.annex_b()).unwrap();
    unsafe { transform.SetInputType(0, Some(&input_type), 0) }.unwrap();
    let subtype = if ten_bit {
        MFVideoFormat_P010
    } else {
        MFVideoFormat_NV12
    };
    let output_type = oc_mft::media::video_type(subtype, clip.width, clip.height, rate).unwrap();
    unsafe { transform.SetOutputType(0, Some(&output_type), 0) }.unwrap();
    let info = unsafe { transform.GetOutputStreamInfo(0) }.unwrap();
    assert_eq!(
        info.cbSize as usize,
        oc_mft::media::frame_bytes(clip.width, clip.height, ten_bit)
    );

    let mut frames = Vec::new();
    let mut times = Vec::new();
    let mut time = 0i64;
    for sample in &clip.samples {
        let media_sample = make_input_sample(sample, time);
        unsafe { transform.ProcessInput(0, Some(&media_sample), 0) }.unwrap();
        let before = frames.len();
        drain(&transform, clip.width, clip.height, ten_bit, &mut frames);
        // Record one output timestamp per newly delivered frame.
        for _ in before..frames.len() {
            times.push(time);
        }
        time += 333_667;
    }
    unsafe { transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0) }.unwrap();
    drain(&transform, clip.width, clip.height, ten_bit, &mut frames);
    (frames, times)
}

#[test]
fn nv12_frames_match_a_direct_decode() {
    startup();
    let Some(clip) = load(false) else {
        eprintln!("no 8-bit HEVC clip in tests/clips");
        return;
    };
    let expected = expected(&clip, false);
    let (actual, _) = decode_through_mft(&clip, false);
    assert_eq!(
        actual.len(),
        expected.len(),
        "frame count for {}",
        clip.name
    );
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(actual, expected, "frame {index} of {}", clip.name);
    }
}

#[test]
fn p010_frames_match_a_direct_decode() {
    startup();
    let Some(clip) = load(true) else {
        eprintln!("no 10-bit HEVC clip in tests/clips");
        return;
    };
    let expected = expected(&clip, true);
    let (actual, _) = decode_through_mft(&clip, true);
    assert_eq!(
        actual.len(),
        expected.len(),
        "frame count for {}",
        clip.name
    );
    for (index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(actual, expected, "frame {index} of {}", clip.name);
    }
}

/// Activate the transform the way COM does, from the built DLL, to prove the
/// class factory and DllGetClassObject wiring.
#[test]
fn dll_get_class_object_returns_a_transform() {
    startup();
    let exe = std::env::current_exe().unwrap();
    let dll = exe.parent().unwrap().parent().unwrap().join("oc_mft.dll");
    if !dll.exists() {
        eprintln!("oc_mft.dll not built next to the test binary; run cargo build -p oc-mft --release first");
        return;
    }
    let wide: Vec<u16> = dll
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    unsafe {
        let module = LoadLibraryW(PCWSTR(wide.as_ptr())).unwrap();
        let proc = GetProcAddress(
            module,
            windows::core::PCSTR(b"DllGetClassObject\0".as_ptr()),
        );
        let Some(proc) = proc else {
            panic!("DllGetClassObject not exported");
        };
        let get_class_object: unsafe extern "system" fn(
            *const GUID,
            *const GUID,
            *mut *mut std::ffi::c_void,
        ) -> HRESULT = std::mem::transmute(proc);
        let clsid = oc_mft::class_id(&HEVC);
        let mut pointer = std::ptr::null_mut();
        let result = get_class_object(
            &clsid,
            &windows::Win32::System::Com::IClassFactory::IID,
            &mut pointer,
        );
        assert_eq!(result, S_OK);
        let factory = windows::Win32::System::Com::IClassFactory::from_raw(pointer);
        let transform: IMFTransform = factory.CreateInstance(None).unwrap();
        let mut inputs = 0u32;
        let mut outputs = 0u32;
        transform.GetStreamCount(&mut inputs, &mut outputs).unwrap();
        assert_eq!((inputs, outputs), (1u32, 1u32));
        drop(transform);
        drop(factory);
        let _ = FreeLibrary(module);
    }
}
