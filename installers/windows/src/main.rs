//! open-codecs-setup: installs the decoders of this distribution, all or a
//! choice of them, for every player that uses Media Foundation or DirectShow,
//! and removes them again. It installs no player and takes over no file type.
#![windows_subsystem = "windows"]

#[cfg(windows)]
mod win;

#[cfg(windows)]
mod payload {
    include!(concat!(env!("OUT_DIR"), "/payload.rs"));
}

#[cfg(windows)]
fn main() {
    std::process::exit(win::run());
}

#[cfg(not(windows))]
fn main() {
    eprintln!("open-codecs-setup is the installer for Windows");
    std::process::exit(1);
}
