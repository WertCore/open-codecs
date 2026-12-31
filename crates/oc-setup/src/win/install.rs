//! Copies the DLLs, has them register the chosen codecs, and undoes both.
//!
//! Everything is for the whole computer. Media Foundation and the filter
//! mapper of DirectShow look nowhere else, and the packaged Media Player can
//! load a DLL from `Program Files`, but not from a user's profile.

use std::fs::{self, File};
use std::io::{self, Read, Seek};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use windows::core::{GUID, HSTRING, PCWSTR};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    MoveFileExW, FILE_SHARE_READ, MOVEFILE_DELAY_UNTIL_REBOOT,
};
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::System::Threading::CREATE_NO_WINDOW;
use windows::Win32::UI::Shell::{
    FOLDERID_ProgramFiles, FOLDERID_System, FOLDERID_SystemX86, FOLDERID_Windows,
    SHGetKnownFolderPath, KF_FLAG_DEFAULT,
};

use super::registry::{self, Value};
use super::Outcome;
use crate::payload::FILES;

const STATE: &str = "Software\\open-codecs";
const CODECS: &str = "Codecs";
const APPS: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\open-codecs";
const SETUP: &str = "setup.exe";
const X86: &str = "x86/";

/// The file of this program, open from the start.
static THIS: Mutex<Option<File>> = Mutex::new(None);

/// Keeps others from replacing the file of this program. A copy of it will run
/// as an administrator, and it may lie where any program can write.
pub fn hold_setup() -> io::Result<()> {
    let path = std::env::current_exe()?;
    let file = File::options().read(true).share_mode(FILE_SHARE_READ.0).open(path)?;
    *THIS.lock().unwrap_or_else(|error| error.into_inner()) = Some(file);
    Ok(())
}

/// The ids of the installed codecs.
pub fn installed() -> Vec<String> {
    let list = registry::read(STATE, CODECS).unwrap_or_default();
    list.split(',').filter(|id| !id.is_empty()).map(str::to_string).collect()
}

/// Makes these the installed codecs, whatever was installed before.
pub fn install(codecs: &[String]) -> Result<Outcome, String> {
    let dir = directory()?;
    let list = codecs.join(",");
    let mut size = 0;
    for (name, data) in libraries() {
        put(&library(&dir, name), data)?;
        size += data.len();
    }
    size += keep_setup(&dir)?;
    let mut problems = Vec::new();
    // Program Files usually allows this already. The packaged Media Player
    // cannot load the decoders without it.
    let packages = ["*S-1-15-2-1:(OI)(CI)RX", "*S-1-15-2-2:(OI)(CI)RX"];
    let mut icacls = system_program(&FOLDERID_System, "icacls.exe")?;
    icacls.arg(&dir).arg("/grant").args(packages);
    if let Err(error) = finish(&mut icacls) {
        problems.push(format!("Store apps may not be able to use the codecs ({error})"));
    }

    // Before the registration, so that whatever that leaves can be removed.
    let setup = dir.join(SETUP).display().to_string();
    let version = env!("CARGO_PKG_VERSION");
    let text = Value::Text;
    registry::write(STATE, &[(CODECS, text(&list)), ("Version", text(version))])?;
    registry::write(
        APPS,
        &[
            ("DisplayName", text("open-codecs")),
            ("DisplayVersion", text(version)),
            ("DisplayIcon", text(&setup)),
            ("Publisher", text("open-codecs contributors")),
            ("URLInfoAbout", text("https://github.com/WertCore/open-codecs")),
            ("InstallLocation", text(&dir.display().to_string())),
            ("ModifyPath", text(&format!("\"{setup}\""))),
            ("UninstallString", text(&format!("\"{setup}\" --uninstall"))),
            ("QuietUninstallString", text(&format!("\"{setup}\" --uninstall --quiet"))),
            ("EstimatedSize", Value::Number((size / 1024) as u32)),
            ("NoRepair", Value::Number(1)),
        ],
    )?;

    let mut registered = 0;
    for (name, _) in libraries() {
        match register(&library(&dir, name), &["/n", &format!("/i:{list}")], name) {
            Ok(()) => registered += 1,
            Err(error) => problems.push(format!("{} ({error})", without(name))),
        }
    }
    match (registered, problems.is_empty()) {
        (0, _) => Err(format!("No codec could be registered.\n{}", problems.join("\n"))),
        (_, true) => Ok(Outcome::Done),
        (_, false) => Ok(Outcome::Partly(problems)),
    }
}

pub fn uninstall() -> Result<Outcome, String> {
    // It may be the installed copy, which is to go.
    *THIS.lock().unwrap_or_else(|error| error.into_inner()) = None;
    let dir = directory()?;
    let mut problems = Vec::new();
    for (name, _) in libraries() {
        let path = library(&dir, name);
        if path.exists() {
            // Media Foundation reports codecs that were not registered as an
            // error, and there may well be some.
            let _ = register(&path, &["/u"], name);
        }
    }
    let files = libraries().map(|(name, _)| name).chain([SETUP]);
    for path in files.map(|name| library(&dir, name)) {
        if let Err(error) = displace(&path) {
            problems.push(format!("{} is still there ({error})", path.display()));
        }
    }
    // These fail when something else is in them, which is then not ours.
    for name in ["x64", "x86", ""] {
        let _ = fs::remove_dir(dir.join(name));
    }
    registry::delete(STATE)?;
    registry::delete(APPS)?;
    Ok(if problems.is_empty() { Outcome::Done } else { Outcome::Partly(problems) })
}

/// What does not work without this DLL.
fn without(name: &str) -> String {
    let bits = if name.starts_with(X86) { "32-bit" } else { "64-bit" };
    if name.contains("mft") {
        format!("{bits} Media Foundation players such as Media Player cannot use the codecs; an N edition of Windows needs the Media Feature Pack")
    } else {
        format!("{bits} DirectShow players cannot use the codecs")
    }
}

fn libraries() -> impl Iterator<Item = (&'static str, &'static [u8])> {
    FILES.iter().copied().filter(|(name, _)| name.ends_with(".dll"))
}

/// Where a file of the payload goes. Its name has slashes, but the path ends
/// up in the registry, for all kinds of programs to read.
fn library(dir: &Path, name: &str) -> PathBuf {
    name.split('/').fold(dir.to_path_buf(), |path, part| path.join(part))
}

/// Runs the `regsvr32` for the DLL's kind of process. Each writes to its own
/// view of the registry.
fn register(path: &Path, options: &[&str], name: &str) -> Result<(), String> {
    let system = if name.starts_with(X86) { &FOLDERID_SystemX86 } else { &FOLDERID_System };
    let mut command = system_program(system, "regsvr32.exe")?;
    finish(command.arg("/s").args(options).arg(path))
}

/// A program of Windows. It runs as an administrator, so it must not look for
/// libraries in the folder or the `PATH` that the setup was started with.
fn system_program(system: &GUID, name: &str) -> Result<Command, String> {
    let system = folder(system)?;
    let mut command = Command::new(system.join(name));
    command.env("PATH", &system).current_dir(system);
    // Nor may the DLLs write a log to wherever these say.
    command.env_remove("OC_MFT_LOG").env_remove("OC_DSHOW_LOG");
    Ok(command)
}

fn finish(command: &mut Command) -> Result<(), String> {
    let status = command.creation_flags(CREATE_NO_WINDOW.0).output().map_err(|e| e.to_string())?.status;
    match status.code() {
        Some(0) => Ok(()),
        code => Err(format!("error {}", code.unwrap_or(-1))),
    }
}

fn directory() -> Result<PathBuf, String> {
    Ok(folder(&FOLDERID_ProgramFiles)?.join("open-codecs"))
}

/// A folder of the system, from the system: environment variables could come
/// from whoever started the setup.
fn folder(id: &GUID) -> Result<PathBuf, String> {
    unsafe {
        let text = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, HANDLE::default())
            .map_err(|error| error.message())?;
        let path = text.to_string().map_err(|error| error.to_string());
        CoTaskMemFree(Some(text.0 as *const _));
        path.map(PathBuf::from)
    }
}

/// Writes a file in place of one that a player may have loaded.
fn put(path: &Path, data: &[u8]) -> Result<(), String> {
    let write = || -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::read(path).is_ok_and(|old| old == data) {
            return Ok(());
        }
        // Complete before the old one goes.
        let new = path.with_extension("new");
        fs::write(&new, data)?;
        displace(path)?;
        fs::rename(&new, path)
    };
    write().map_err(|error| format!("Cannot write {}: {error}", path.display()))
}

/// Windows does not delete a program or DLL in use, but moves it. So it goes
/// to the system's folder for temporary files, until the next start.
fn displace(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => {}
        _ => return Ok(()),
    }
    let temporary = folder(&FOLDERID_Windows).map_err(io::Error::other)?.join("Temp");
    let id = std::process::id();
    let free = (0..100)
        .map(|n| temporary.join(format!("open-codecs-{id}-{n}.tmp")))
        .find(|candidate| !candidate.exists())
        .ok_or_else(|| io::Error::other("no free name for a temporary file"))?;
    fs::rename(path, &free)?;
    let name = HSTRING::from(free.as_os_str());
    // If that fails, a file is left in a folder that is there to be cleaned.
    let _ = unsafe { MoveFileExW(&name, PCWSTR::null(), MOVEFILE_DELAY_UNTIL_REBOOT) };
    Ok(())
}

/// Leaves a copy of the setup, to change the choice and to uninstall.
fn keep_setup(dir: &Path) -> Result<usize, String> {
    let error = |e: io::Error| format!("Cannot copy the setup: {e}");
    let mut this = THIS.lock().unwrap_or_else(|error| error.into_inner());
    let file = this.as_mut().ok_or_else(|| error(io::ErrorKind::NotFound.into()))?;
    let mut data = Vec::new();
    file.rewind().and_then(|()| file.read_to_end(&mut data)).map_err(error)?;
    put(&dir.join(SETUP), &data)?;
    Ok(data.len())
}
