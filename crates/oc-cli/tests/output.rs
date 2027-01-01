//! What becomes of files that are there when a tool fails.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const AVC: &str = env!("CARGO_BIN_EXE_ocavcdecode");
const HEVC: &str = env!("CARGO_BIN_EXE_ocdecode");

/// Every tool that writes, and the name of an output that it takes.
const TOOLS: [(&str, &str); 14] = [
    (env!("CARGO_BIN_EXE_ocannexb"), "out.hevc"),
    (env!("CARGO_BIN_EXE_ocaudio"), "out.wav"),
    (env!("CARGO_BIN_EXE_ocav1decode"), "out.yuv"),
    (AVC, "out.yuv"),
    (HEVC, "out.yuv"),
    (HEVC, "out.avi"),
    (env!("CARGO_BIN_EXE_ocheic"), "out.png"),
    (env!("CARGO_BIN_EXE_ocmp3decode"), "out.wav"),
    (env!("CARGO_BIN_EXE_ocproresdecode"), "out.yuv"),
    (env!("CARGO_BIN_EXE_ocslpatch"), "out.hevc"),
    (env!("CARGO_BIN_EXE_ocvorbisdecode"), "out.wav"),
    (env!("CARGO_BIN_EXE_ocvp8decode"), "out.yuv"),
    (env!("CARGO_BIN_EXE_ocvp9decode"), "out.yuv"),
    (env!("CARGO_BIN_EXE_ocvvcdecode"), "out.yuv"),
];

/// A directory of its own.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Folder(path)
    }

    fn file(&self, name: &str, data: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, data).unwrap();
        path
    }

    fn names(&self) -> Vec<String> {
        let files = fs::read_dir(&self.0).unwrap();
        let names = files.map(|file| file.unwrap().file_name().into_string().unwrap());
        let mut names: Vec<_> = names.collect();
        names.sort();
        names
    }
}

fn run(tool: &str, input: &Path, output: &Path) -> Output {
    Command::new(tool).args([input, output]).output().unwrap()
}

#[test]
fn a_file_survives_a_run_that_fails() {
    let folder = Folder::new("survives");
    // No format at all, and a Matroska file without anything in it.
    let inputs = [
        folder.file("noise", &[0x5A; 5000]),
        folder.file(
            "matroska",
            &[0x1A, 0x45, 0xDF, 0xA3, 0x80, 0, 0, 0, 0, 0, 0, 0],
        ),
    ];
    for (tool, name) in TOOLS {
        let output = folder.file(name, b"before");
        let names = folder.names();
        for input in &inputs {
            let result = run(tool, input, &output);
            assert!(!result.status.success(), "{tool}: {result:?}");
            assert_eq!(fs::read(&output).unwrap(), b"before", "{tool}");
            assert_eq!(folder.names(), names, "{tool}");
        }
        fs::remove_file(&output).unwrap();
        assert!(!run(tool, &inputs[0], &output).status.success());
        assert_eq!(folder.names(), ["matroska", "noise"], "{tool}");
    }
}

#[test]
fn the_input_is_not_overwritten() {
    let folder = Folder::new("input");
    for (tool, name) in TOOLS {
        let input = folder.file(name, &[0x5A; 5000]);
        let other = folder.0.join("..").join("input").join(name);
        let link = folder.0.join("link");
        let _ = fs::remove_file(&link);
        let mut outputs = vec![&input, &other];
        if cfg!(unix) {
            fs::hard_link(&input, &link).unwrap();
            outputs.push(&link);
        }
        for output in outputs {
            let result = run(tool, &input, output);
            let message = String::from_utf8_lossy(&result.stderr).into_owned();
            assert!(message.contains("overwrite the input"), "{tool}: {message}");
            assert!(!result.status.success());
            assert_eq!(fs::read(&input).unwrap(), [0x5A; 5000], "{tool}");
        }
    }
}

fn data(name: &str) -> Vec<u8> {
    fs::read(format!("{}/../{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// What was decoded before the damage is kept, and the run fails.
#[test]
fn a_part_is_kept() {
    let folder = Folder::new("part");
    let avc = "oc-avc/tests/data/main_cabac_b.264";
    let hevc = "oc-hevc/tests/data/wpp_slices.265";
    let hevc_damage = &[0x42, 1, 0xFF][..];
    let streams = [
        (AVC, avc, &[0x67, 0xFF][..], "out.yuv"),
        (HEVC, hevc, hevc_damage, "out.yuv"),
        (HEVC, hevc, hevc_damage, "out.avi"),
    ];
    for (tool, stream, damage, name) in streams {
        let whole = data(stream);
        let input = folder.file("whole", &whole);
        let output = folder.0.join(name);
        assert!(run(tool, &input, &output).status.success());
        let pictures = fs::read(&output).unwrap();

        let parts = [&whole[..], &whole, &[0, 0, 0, 1], damage];
        let input = folder.file("damaged", &parts.concat());
        let result = run(tool, &input, &output);
        assert!(!result.status.success());
        let message = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(message.contains("before the error"), "{tool}: {message}");
        let part = fs::read(&output).unwrap();
        if name.ends_with("avi") {
            // With its index, and the right length.
            let length = u32::from_le_bytes(part[4..8].try_into().unwrap());
            assert_eq!(length as usize, part.len() - 8);
        } else {
            assert!(
                part.len() > 1000 && part[..1000] == pictures[..1000],
                "{tool}"
            );
        }
    }
}

/// The system keeps what belongs to a file that is written again.
#[cfg(unix)]
#[test]
fn a_file_keeps_its_mode_and_links() {
    use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
    let folder = Folder::new("mode");
    let video = folder.file("video", &data("oc-avc/tests/data/gray.264"));
    let sound = folder.file("sound", &data("oc-alac/tests/data/coreaudio_16_stereo.caf"));
    for (tool, input) in [(AVC, &video), (env!("CARGO_BIN_EXE_ocaudio"), &sound)] {
        let output = folder.file("out", b"before");
        fs::set_permissions(&output, fs::Permissions::from_mode(0o600)).unwrap();
        let before = fs::metadata(&output).unwrap();
        let link = folder.0.join("link");
        let _ = fs::remove_file(&link);
        symlink(&output, &link).unwrap();
        assert!(run(tool, input, &link).status.success());
        let after = fs::metadata(&output).unwrap();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!((before.ino(), before.mode()), (after.ino(), after.mode()));
        assert!(after.len() > 1000);
    }
}

#[cfg(unix)]
#[test]
fn a_pipe_can_be_the_output() {
    let folder = Folder::new("pipe");
    let output = folder.0.join("out");
    let video = folder.file("video", &data("oc-avc/tests/data/gray.264"));
    assert!(run(AVC, &video, &output).status.success());
    let pictures = fs::read(&output).unwrap();
    let piped = run(AVC, &video, Path::new("/dev/stdout"));
    assert!(piped.status.success() && piped.stdout.starts_with(&pictures));

    // The header of a WAVE file cannot be corrected there.
    let tool = env!("CARGO_BIN_EXE_ocaudio");
    let sound = folder.file("sound", &data("oc-alac/tests/data/coreaudio_16_stereo.caf"));
    assert!(run(tool, &sound, &output).status.success());
    let wave = fs::read(&output).unwrap();
    let piped = run(tool, &sound, Path::new("/dev/stdout"));
    assert!(piped.status.success() && piped.stdout[44..] == wave[44..]);
    assert_eq!(piped.stdout[40..44], 0xFFFF_0000u32.to_le_bytes());
}
