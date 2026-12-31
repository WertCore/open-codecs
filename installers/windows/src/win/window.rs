//! The window that shows the codecs to choose from.

use std::sync::mpsc::{self, Receiver};

use windows::core::{HSTRING, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, TRUE, FALSE, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::{CheckDlgButton, IsDlgButtonChecked, BST_CHECKED, BST_UNCHECKED};
use windows::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    DialogBoxIndirectParamW, EndDialog, GetDlgItem, GetWindowLongPtrW, LoadIconW, PostMessageW,
    SendMessageW, SetDlgItemTextW, SetWindowLongPtrW, DLGTEMPLATE, GWLP_USERDATA, ICON_BIG,
    ICON_SMALL, WM_APP, WM_CLOSE, WM_COMMAND, WM_INITDIALOG, WM_SETICON,
};

use oc_setup::dialog::{template, ALL, CHOOSE, CLOSE, FIRST_CODEC, INSTALL, REMOVE, STATUS};
use oc_setup::Entry;

use super::{ask, install, tell, Outcome, FAILED, IDYES, INSTALLED, REMOVED, TITLE};

/// The work is done.
const FINISHED: u32 = WM_APP;

type Work = Result<Outcome, String>;

struct State<'a> {
    catalogue: &'a [Entry],
    /// The codecs to show as chosen.
    chosen: Vec<String>,
    installed: bool,
    /// Where the result of the work comes from, and what to say when it is
    /// done.
    work: Option<(Receiver<Work>, &'static str)>,
    code: i32,
}

/// Shows the window until the user is done, and returns the exit code.
pub fn show(catalogue: &[Entry], choice: Option<Vec<String>>) -> i32 {
    let present = install::installed();
    let installed = !present.is_empty();
    let every = || catalogue.iter().map(|entry| entry.id.clone()).collect();
    let chosen = choice.unwrap_or_else(|| if installed { present } else { every() });
    let mut state = State { catalogue, chosen, installed, work: None, code: 0 };
    let bytes = template(TITLE, catalogue, installed);
    // The template has to be aligned to four bytes.
    let words: Vec<u32> = bytes
        .chunks(4)
        .map(|chunk| {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(word)
        })
        .collect();
    let result = unsafe {
        DialogBoxIndirectParamW(
            GetModuleHandleW(None).unwrap_or_default(),
            words.as_ptr().cast::<DLGTEMPLATE>(),
            None,
            Some(procedure),
            LPARAM(&mut state as *mut State as isize),
        )
    };
    if result == -1 {
        let error = windows::core::Error::from_win32().message();
        return tell(false, Err(format!("The window cannot be shown: {error}")), "");
    }
    state.code
}

unsafe extern "system" fn procedure(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> isize {
    if message == WM_INITDIALOG {
        SetWindowLongPtrW(window, GWLP_USERDATA, lparam.0 as _);
    }
    // Set for as long as `show` waits for the window. Messages can come while
    // another is handled, as a message box has a loop of its own, so nothing
    // keeps a reference across one.
    let state = GetWindowLongPtrW(window, GWLP_USERDATA) as *mut State;
    if state.is_null() {
        return 0;
    }
    match message {
        WM_INITDIALOG => {
            fill(window, &*state);
            return 1;
        }
        WM_COMMAND => command(window, state, (wparam.0 & 0xffff) as u16),
        WM_CLOSE => command(window, state, CLOSE),
        FINISHED => {
            let work = (*state).work.take();
            if let Some((result, done)) = work {
                let failed = Err("The setup stopped unexpectedly.".to_string());
                let code = tell(false, result.recv().unwrap_or(failed), done);
                (*state).code = code;
                if code == FAILED {
                    enable(window, &*state, true);
                } else {
                    let _ = EndDialog(window, 0);
                }
            }
        }
        _ => return 0,
    }
    1
}

unsafe fn fill(window: HWND, state: &State) {
    if let Ok(icon) = LoadIconW(GetModuleHandleW(None).unwrap_or_default(), PCWSTR(1 as *const u16)) {
        for size in [ICON_BIG, ICON_SMALL] {
            let _: LRESULT =
                SendMessageW(window, WM_SETICON, WPARAM(size as usize), LPARAM(icon.0 as isize));
        }
    }
    let all = state.catalogue.iter().all(|entry| state.chosen.contains(&entry.id));
    check(window, if all { ALL } else { CHOOSE }, true);
    for (id, entry) in (FIRST_CODEC..).zip(state.catalogue) {
        check(window, id, state.chosen.contains(&entry.id));
    }
    enable(window, state, true);
}

unsafe fn command(window: HWND, state: *mut State, id: u16) {
    if (*state).work.is_some() {
        return;
    }
    match id {
        CLOSE => {
            let _ = EndDialog(window, 0);
        }
        INSTALL => {
            let codecs = chosen(window, (*state).catalogue);
            if !codecs.is_empty() {
                start(window, state, "Installing...", INSTALLED, move || install::install(&codecs));
            }
        }
        REMOVE => {
            if ask("Remove all open-codecs decoders from this computer?") == IDYES {
                start(window, state, "Removing...", REMOVED, install::uninstall);
            }
        }
        _ => enable(window, &*state, true),
    }
}

/// Does the work on a thread, so that the window stays alive.
unsafe fn start(
    window: HWND,
    state: *mut State,
    status: &str,
    done: &'static str,
    work: impl FnOnce() -> Work + Send + 'static,
) {
    let (sender, receiver) = mpsc::channel();
    (*state).work = Some((receiver, done));
    enable(window, &*state, false);
    let _ = SetDlgItemTextW(window, i32::from(STATUS), &HSTRING::from(status));
    let handle = window.0 as isize;
    std::thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        if let Ok(result) = result {
            let _ = sender.send(result);
        }
        drop(sender);
        let _ = PostMessageW(HWND(handle as *mut _), FINISHED, WPARAM(0), LPARAM(0));
    });
}

/// The codecs with a tick, or all if that is chosen.
unsafe fn chosen(window: HWND, catalogue: &[Entry]) -> Vec<String> {
    let all = checked(window, ALL);
    (FIRST_CODEC..)
        .zip(catalogue)
        .filter(|(id, _)| all || checked(window, *id))
        .map(|(_, entry)| entry.id.clone())
        .collect()
}

/// Allows what makes sense now. `idle` is false while the work goes on.
unsafe fn enable(window: HWND, state: &State, idle: bool) {
    let set = |id: u16, on: bool| {
        if let Ok(control) = GetDlgItem(window, i32::from(id)) {
            let _ = EnableWindow(control, if on { TRUE } else { FALSE });
        }
    };
    for (id, _) in (FIRST_CODEC..).zip(state.catalogue) {
        set(id, idle && checked(window, CHOOSE));
    }
    let any = !chosen(window, state.catalogue).is_empty();
    set(ALL, idle);
    set(CHOOSE, idle);
    set(INSTALL, idle && any);
    set(REMOVE, idle && state.installed);
    set(CLOSE, idle);
    let hint = if any { "" } else { "Choose at least one codec." };
    let _ = SetDlgItemTextW(window, i32::from(STATUS), &HSTRING::from(hint));
}

unsafe fn check(window: HWND, id: u16, on: bool) {
    let state = if on { BST_CHECKED } else { BST_UNCHECKED };
    let _ = CheckDlgButton(window, i32::from(id), state);
}

unsafe fn checked(window: HWND, id: u16) -> bool {
    IsDlgButtonChecked(window, i32::from(id)) == BST_CHECKED.0
}
