//! ocpackage: builds the installer, one file with the decoders of every codec
//! in the registry for 64-bit and 32-bit players.
//!
//! It needs Rust with the targets `x86_64-pc-windows-msvc` and
//! `i686-pc-windows-msvc` and the linker of Visual Studio.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use oc_setup::Entry;

const USAGE: &str = "\
usage: ocpackage [--abi ABI] [--sign PROGRAM]

  --abi ABI       which targets to build for: msvc (the default), or gnullvm to
                  build on another system with the linkers of llvm-mingw
  --sign PROGRAM  run PROGRAM with the path of each DLL, and then of the setup,
                  to sign it";

const FOLDERS: [(&str, &str); 2] = [("x64", "x86_64"), ("x86", "i686")];
const LIBRARIES: [&str; 2] = ["oc_dshow.dll", "oc_mft.dll"];

fn main() -> ExitCode {
    let mut abi = "msvc".to_string();
    let mut sign = None;
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match (argument.as_str(), arguments.next()) {
            ("--abi", Some(value)) => abi = value,
            ("--sign", Some(value)) => sign = Some(value),
            _ => {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    match package(&abi, sign.as_deref()) {
        Ok(setup) => {
            println!("{}", setup.display());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("ocpackage: {error}");
            ExitCode::FAILURE
        }
    }
}

fn package(abi: &str, sign: Option<&str>) -> Result<PathBuf, String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    // Without the prefix `\\?\`, which not every tool understands.
    let root = PathBuf::from(root.to_string_lossy().trim_start_matches(r"\\?\"));
    let target = env::var_os("CARGO_TARGET_DIR").map_or(root.join("target"), |dir| root.join(dir));
    let out = target.join("installer");
    let payload = out.join("payload");
    if payload.exists() {
        fs::remove_dir_all(&payload).map_err(|e| format!("{}: {e}", payload.display()))?;
    }

    for (folder, architecture) in FOLDERS {
        let triple = format!("{architecture}-pc-windows-{abi}");
        let arguments = ["-p", "oc-dshow", "-p", "oc-mft", "--lib"];
        cargo(&root, &target, &triple, &arguments, None)?;
        let folder = payload.join(folder);
        fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
        for name in LIBRARIES {
            let file = folder.join(name);
            copy(&target.join(&triple).join("release").join(name), &file)?;
            signed(sign, &file)?;
        }
    }
    let catalogue: String = oc_codecs::all()
        .iter()
        .map(|codec| {
            let info = codec.info();
            Entry {
                id: info.id.to_string(),
                format: info.format.to_string(),
                limits: info.limits.to_string(),
            }
            .to_line()
        })
        .collect();
    fs::write(payload.join("codecs.txt"), catalogue).map_err(|e| e.to_string())?;

    let triple = format!("x86_64-pc-windows-{abi}");
    let arguments = ["-p", "oc-setup", "--no-default-features", "--bin", "open-codecs-setup"];
    cargo(&root, &target, &triple, &arguments, Some(&payload))?;
    let setup = out.join(format!("open-codecs-{}-setup.exe", env!("CARGO_PKG_VERSION")));
    copy(&target.join(&triple).join("release/open-codecs-setup.exe"), &setup)?;
    signed(sign, &setup)?;
    Ok(setup)
}

fn cargo(
    root: &Path,
    target: &Path,
    triple: &str,
    arguments: &[&str],
    payload: Option<&Path>,
) -> Result<(), String> {
    // Without the first, a computer that lacks the Visual C++ runtime cannot
    // load the DLLs. With the second, theirs come from System32 only.
    let mut flags = "-C target-feature=+crt-static".to_string();
    if triple.ends_with("msvc") {
        flags += " -C link-arg=/DEPENDENTLOADFLAG:0x800";
    }
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command
        .current_dir(root)
        .args(["build", "--release", "--target", triple, "--target-dir"])
        .arg(target)
        .args(arguments)
        .env("RUSTFLAGS", flags)
        .env("CARGO_PROFILE_RELEASE_STRIP", "symbols");
    if let Some(payload) = payload {
        command.env("OC_SETUP_PAYLOAD", payload);
    }
    run(&mut command)
}

fn signed(program: Option<&str>, file: &Path) -> Result<(), String> {
    program.map_or(Ok(()), |program| run(Command::new(program).arg(file)))
}

fn run(command: &mut Command) -> Result<(), String> {
    match command.status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("{}: {status}", command.get_program().to_string_lossy())),
        Err(error) => Err(format!("{}: {error}", command.get_program().to_string_lossy())),
    }
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    fs::copy(from, to).map(drop).map_err(|e| format!("{}: {e}", from.display()))
}
