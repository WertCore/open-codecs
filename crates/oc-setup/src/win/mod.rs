//! The setup on Windows.

mod install;
mod registry;
mod window;

use windows::core::{w, HSTRING, PCWSTR};
use windows::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS};
use windows::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
use windows::Win32::System::LibraryLoader::{SetDefaultDllDirectories, LOAD_LIBRARY_SEARCH_SYSTEM32};
use windows::Win32::System::SystemInformation::IMAGE_FILE_MACHINE_ARM64;
use windows::Win32::System::Threading::{CreateMutexW, GetCurrentProcess, IsWow64Process2};
use windows::Win32::UI::WindowsAndMessaging::{
    MessageBoxW, IDYES, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION, MB_ICONWARNING, MB_OK,
    MB_YESNO, MESSAGEBOX_RESULT, MESSAGEBOX_STYLE,
};

use oc_setup::{parse_catalogue, parse_options, select, Action, Entry, USAGE};

pub const TITLE: &str = "open-codecs setup";

/// How an installation went.
pub enum Outcome {
    Done,
    /// Done but for these, which some players need.
    Partly(Vec<String>),
}

const DONE: i32 = 0;
const FAILED: i32 = 1;
const WRONG_USAGE: i32 = 2;
const PARTLY: i32 = 3;

pub fn run() -> i32 {
    // First of all, to leave no time for replacing the file.
    let held = install::hold_setup();
    unsafe {
        // The setup runs as an administrator, often from the download folder,
        // where anything may lie next to it.
        let _ = SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
        // Text goes to the console it was started from, if any.
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
    let options = match parse_options(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("open-codecs-setup: {error}\n\n{USAGE}");
            return WRONG_USAGE;
        }
    };
    let catalogue = catalogue();
    let choice = match &options.action {
        Action::Install(Some(list)) => match select(&catalogue, list) {
            Ok(ids) => Some(ids),
            Err(error) => {
                eprintln!("open-codecs-setup: {error}");
                return WRONG_USAGE;
            }
        },
        _ => None,
    };
    match options.action {
        Action::Help => {
            println!("{USAGE}");
            return DONE;
        }
        Action::List => {
            let installed = install::installed();
            for entry in &catalogue {
                let mark = if installed.contains(&entry.id) { "installed" } else { "" };
                println!("{:<6} {:<10} {}", entry.id, mark, entry.label());
            }
            return DONE;
        }
        _ => {}
    }

    let quiet = options.quiet;
    // Lives until the process ends.
    let _mutex = match unsafe { CreateMutexW(None, false, w!("Global\\open-codecs-setup")) } {
        Ok(_) if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS => {
            return tell(quiet, Err("The setup is already running.".to_string()), "");
        }
        mutex => mutex,
    };
    if let Err(error) = held {
        return tell(quiet, Err(format!("The setup cannot read its own file: {error}")), "");
    }
    if on_arm() {
        let error = "Windows on ARM needs decoders of its own, which this setup does not have yet.";
        return tell(quiet, Err(error.to_string()), "");
    }
    match options.action {
        Action::Uninstall => {
            let question = "Remove all open-codecs decoders from this computer?";
            if !quiet && ask(question) != IDYES {
                return DONE;
            }
            tell(quiet, install::uninstall(), REMOVED)
        }
        _ if catalogue.is_empty() => {
            let error = "This setup was built without codecs. Build it with ocpackage.";
            tell(quiet, Err(error.to_string()), "")
        }
        _ if quiet => {
            let every = || catalogue.iter().map(|entry| entry.id.clone()).collect();
            tell(quiet, install::install(&choice.unwrap_or_else(every)), INSTALLED)
        }
        _ => window::show(&catalogue, choice),
    }
}

/// Whether this is an ARM computer that only emulates x86-64.
fn on_arm() -> bool {
    let (mut process, mut native) = Default::default();
    let known = unsafe { IsWow64Process2(GetCurrentProcess(), &mut process, Some(&mut native)) };
    known.is_ok() && native == IMAGE_FILE_MACHINE_ARM64
}

pub const INSTALLED: &str =
    "The codecs are installed. Players that are open now can use them after a restart.";
pub const REMOVED: &str = "The codecs are removed.";

fn catalogue() -> Vec<Entry> {
    crate::payload::FILES
        .iter()
        .find(|(name, _)| *name == "codecs.txt")
        .and_then(|(_, text)| std::str::from_utf8(text).ok())
        .map(parse_catalogue)
        .unwrap_or_default()
}

/// Reports the result, and returns the exit code for it.
fn tell(quiet: bool, result: Result<Outcome, String>, done: &str) -> i32 {
    let (code, icon, text) = match result {
        Ok(Outcome::Done) => (DONE, MB_ICONINFORMATION, done.to_string()),
        Ok(Outcome::Partly(problems)) => {
            (PARTLY, MB_ICONWARNING, format!("{done}\n\nBut:\n{}", problems.join("\n")))
        }
        Err(error) => (FAILED, MB_ICONERROR, error),
    };
    if !quiet {
        message(&text, MB_OK | icon);
    } else if code == DONE {
        println!("{text}");
    } else {
        eprintln!("open-codecs-setup: {text}");
    }
    code
}

fn ask(question: &str) -> MESSAGEBOX_RESULT {
    message(question, MB_YESNO | MB_ICONQUESTION)
}

fn message(text: &str, style: MESSAGEBOX_STYLE) -> MESSAGEBOX_RESULT {
    let (text, title) = (HSTRING::from(text), HSTRING::from(TITLE));
    unsafe { MessageBoxW(None, PCWSTR(text.as_ptr()), PCWSTR(title.as_ptr()), style) }
}
