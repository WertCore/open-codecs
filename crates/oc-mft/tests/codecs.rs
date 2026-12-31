//! Decodes a clip of every codec through its transform, as a player would,
//! and compares the frames with a direct decode. The clips are
//! `tests/clips/codec-<id>.mp4`, 8-bit 4:2:0; one that is missing is skipped.

use std::mem::ManuallyDrop;

use oc_media::convert::to_nv12;
use oc_media::Codec;
use oc_mft::media;
use windows::Win32::Media::MediaFoundation::{
    IMFSample, IMFTransform, MFCreateMemoryBuffer, MFCreateSample, MFStartup, MFVideoFormat_NV12,
    MFSTARTUP_LITE, MFT_MESSAGE_COMMAND_DRAIN, MFT_OUTPUT_DATA_BUFFER,
    MF_E_TRANSFORM_NEED_MORE_INPUT, MF_E_TRANSFORM_STREAM_CHANGE, MF_VERSION,
};

fn sample(data: &[u8], size: usize) -> IMFSample {
    unsafe {
        let sample = MFCreateSample().unwrap();
        let buffer = MFCreateMemoryBuffer(size as u32).unwrap();
        let mut pointer = std::ptr::null_mut();
        buffer.Lock(&mut pointer, None, None).unwrap();
        std::ptr::copy_nonoverlapping(data.as_ptr(), pointer, data.len());
        buffer.Unlock().unwrap();
        buffer.SetCurrentLength(data.len() as u32).unwrap();
        sample.AddBuffer(&buffer).unwrap();
        sample
    }
}

fn take_frames(transform: &IMFTransform, frames: &mut Vec<Vec<u8>>) {
    loop {
        let size = unsafe { transform.GetOutputStreamInfo(0) }.unwrap().cbSize as usize;
        let output = sample(&[], size);
        let mut buffer = MFT_OUTPUT_DATA_BUFFER {
            pSample: ManuallyDrop::new(Some(output.clone())),
            ..Default::default()
        };
        let mut status = 0;
        let result = unsafe {
            transform.ProcessOutput(0, std::slice::from_mut(&mut buffer), &mut status)
        };
        drop(ManuallyDrop::into_inner(buffer.pSample));
        match result {
            Ok(()) => unsafe {
                let buffer = output.ConvertToContiguousBuffer().unwrap();
                let (mut pointer, mut length) = (std::ptr::null_mut(), 0);
                buffer.Lock(&mut pointer, None, Some(&mut length)).unwrap();
                frames.push(std::slice::from_raw_parts(pointer, length as usize).to_vec());
                buffer.Unlock().unwrap();
            },
            Err(error) if error.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return,
            Err(error) if error.code() == MF_E_TRANSFORM_STREAM_CHANGE => unsafe {
                let offered = transform.GetOutputAvailableType(0, 0).unwrap();
                transform.SetOutputType(0, &offered, 0).unwrap();
            },
            Err(error) => panic!("ProcessOutput: {error:?}"),
        }
    }
}

fn check(codec: &'static dyn Codec, path: &str) {
    let id = codec.info().id;
    let movie = oc_mp4::open(path).unwrap();
    let track = movie.video_track().unwrap();
    let entry = track.sample_entry.as_ref().unwrap();
    let mut file = std::fs::File::open(path).unwrap();
    let samples: Vec<Vec<u8>> = track
        .sample_table()
        .iter()
        .map(|&(offset, size)| oc_mp4::read_at(&mut file, offset, size as usize).unwrap())
        .collect();
    let private = match id {
        "hevc" => entry.hvc_c.as_ref().map(|hvcc| hvcc.to_bytes()),
        "avc" => entry.avc_c.clone(),
        _ => None,
    }
    .unwrap_or_default();

    let config = codec.parse_config(&private).unwrap_or_default();
    let mut decoder = codec.create();
    let mut expected = Vec::new();
    for unit in &config.parameter_sets {
        assert!(decoder.decode(unit).unwrap().is_none());
    }
    for data in &samples {
        for unit in codec.split(data, config.length_size.max(1)).unwrap() {
            expected.extend(decoder.decode(unit).unwrap().map(|frame| to_nv12(&frame).data));
        }
    }
    expected.extend(decoder.flush().into_iter().map(|frame| to_nv12(&frame.unwrap()).data));
    assert!(expected.len() > 1, "{id}: {} frames", expected.len());

    // Under each name that a source may have for the format.
    for &fourcc in codec.info().fourccs {
        let transform = oc_mft::create_transform(codec);
        let (width, height) = (entry.width as u32, entry.height as u32);
        let input = media::video_type(media::subtype_of(fourcc), width, height, (30, 1)).unwrap();
        if !private.is_empty() {
            media::set_sequence_header(&input, &private).unwrap();
        }
        let output = media::video_type(MFVideoFormat_NV12, width, height, (30, 1)).unwrap();
        let mut frames = Vec::new();
        unsafe {
            transform.SetInputType(0, &input, 0).unwrap();
            transform.SetOutputType(0, &output, 0).unwrap();
            for (index, data) in samples.iter().enumerate() {
                let sample = sample(data, data.len());
                sample.SetSampleTime(index as i64 * 333_333).unwrap();
                transform.ProcessInput(0, &sample, 0).unwrap();
                take_frames(&transform, &mut frames);
            }
            transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0).unwrap();
        }
        take_frames(&transform, &mut frames);
        let name = oc_media::fourcc_text(fourcc);
        assert_eq!(frames.len(), expected.len(), "{id} as {name}");
        assert!(frames == expected, "{id} as {name}: the frames differ");
    }
    println!("{id}: {} frames", expected.len());
}

#[test]
fn every_codec_decodes_through_its_transform() {
    unsafe { MFStartup(MF_VERSION, MFSTARTUP_LITE) }.unwrap();
    for &codec in oc_codecs::all() {
        let id = codec.info().id;
        let path = format!("{}/../../tests/clips/codec-{id}.mp4", env!("CARGO_MANIFEST_DIR"));
        if std::path::Path::new(&path).exists() {
            check(codec, &path);
        } else {
            println!("skip: no {path}");
        }
    }
}
