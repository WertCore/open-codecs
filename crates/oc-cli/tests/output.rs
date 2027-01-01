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
        folder.file("matroska", &[0x1A, 0x45, 0xDF, 0xA3, 0x80, 0, 0, 0, 0, 0, 0, 0]),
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
        for output in [&input, &other] {
            let result = run(tool, &input, output);
            let message = String::from_utf8_lossy(&result.stderr).into_owned();
            assert!(message.contains("overwrite the input"), "{tool}: {message}");
            assert!(!result.status.success());
            assert_eq!(fs::read(&input).unwrap(), [0x5A; 5000], "{tool}");
        }
    }
}

#[cfg(unix)]
#[test]
fn a_pipe_is_written_to_directly() {
    let folder = Folder::new("pipe");
    let stream = "oc-avc/tests/data/gray.264";
    let input = PathBuf::from(format!("{}/../{stream}", env!("CARGO_MANIFEST_DIR")));
    let output = folder.0.join("out.yuv");
    assert!(run(AVC, &input, &output).status.success());
    let pictures = fs::read(&output).unwrap();
    let piped = run(AVC, &input, Path::new("/dev/stdout"));
    assert!(piped.status.success() && piped.stdout.starts_with(&pictures));
}

/// Pictures before the damage are kept, but not in place of another file.
#[test]
fn a_part_of_a_video_replaces_nothing() {
    let folder = Folder::new("part");
    let streams = [
        (AVC, "oc-avc/tests/data/main_cabac_b.264", &[0x67, 0xFF][..]),
        (HEVC, "oc-hevc/tests/data/wpp_slices.265", &[0x42, 1, 0xFF]),
    ];
    for (tool, stream, damage) in streams {
        let stream = format!("{}/../{stream}", env!("CARGO_MANIFEST_DIR"));
        let whole = fs::read(stream).unwrap();
        let input = folder.file("whole", &whole);
        let output = folder.file("out.yuv", b"before");
        assert!(run(tool, &input, &output).status.success());
        let pictures = fs::read(&output).unwrap();
        assert!(pictures.len() > 1000);

        let parts = [&whole[..], &whole, &[0, 0, 0, 1], damage];
        let input = folder.file("damaged", &parts.concat());
        assert!(!run(tool, &input, &output).status.success());
        assert!(fs::read(&output).unwrap() == pictures, "{tool}");
        fs::remove_file(&output).unwrap();
        assert!(!run(tool, &input, &output).status.success());
        let part = fs::read(&output).unwrap();
        assert!(part.len() >= 1000 && part[..1000] == pictures[..1000], "{tool}");
        assert_eq!(folder.names(), ["damaged", "out.yuv", "whole"]);
    }
}
