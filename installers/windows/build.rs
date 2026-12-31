//! Puts the files that `ocpackage` collected into the setup, and gives the
//! program its icon, version and manifest.

use std::env;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

const PAYLOAD: &str = "OC_SETUP_PAYLOAD";

const RT_ICON: u16 = 3;
const RT_GROUP_ICON: u16 = 14;
const RT_VERSION: u16 = 16;
const RT_MANIFEST: u16 = 24;

fn main() {
    println!("cargo:rerun-if-env-changed={PAYLOAD}");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=setup.manifest");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let payload = env::var_os(PAYLOAD).filter(|dir| !dir.is_empty()).map(PathBuf::from);
    fs::write(out.join("payload.rs"), embed(payload.as_deref())).expect("payload.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    // GNU ld does not take .res files; such a build works, but shows no icon
    // and has to be started as an administrator.
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let llvm = env::var("CARGO_CFG_TARGET_ABI").as_deref() == Ok("llvm")
        || env::var("TARGET").is_ok_and(|target| target.ends_with("llvm"));
    if msvc || llvm {
        let resources = out.join("setup.res");
        fs::write(&resources, resource_file()).expect("setup.res");
        println!("cargo:rustc-link-arg-bin=open-codecs-setup={}", resources.display());
    }
    if msvc {
        println!("cargo:rustc-link-arg-bin=open-codecs-setup=/MANIFEST:NO");
        // Libraries come from System32, not from the folder of the download.
        println!("cargo:rustc-link-arg-bin=open-codecs-setup=/DEPENDENTLOADFLAG:0x800");
    }
}

/// The source of a table with the relative path and content of each file.
fn embed(payload: Option<&Path>) -> String {
    let mut files = Vec::new();
    if let Some(root) = payload {
        println!("cargo:rerun-if-changed={}", root.display());
        collect(root, root, &mut files);
        files.sort();
    }
    let mut source = String::from("pub static FILES: &[(&str, &[u8])] = &[\n");
    for (name, path) in files {
        writeln!(source, "    ({name:?}, include_bytes!({path:?})),").expect("a string");
    }
    source.push_str("];\n");
    source
}

fn collect(root: &Path, dir: &Path, files: &mut Vec<(String, PathBuf)>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            collect(root, &path, files);
        } else {
            let relative = path.strip_prefix(root).expect("below the root");
            let parts: Vec<_> = relative.iter().map(|part| part.to_string_lossy()).collect();
            files.push((parts.join("/"), path));
        }
    }
}

/// A compiled resource file, as `rc.exe` writes it.
fn resource_file() -> Vec<u8> {
    let mut out = Vec::new();
    // It starts with an empty resource.
    resource(&mut out, 0, 0, &[]);

    let icon_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../favicon.ico");
    println!("cargo:rerun-if-changed={}", icon_path.display());
    let icon = fs::read(&icon_path).expect("favicon.ico");
    let images = usize::from(u16::from_le_bytes([icon[4], icon[5]]));
    let mut group = icon[..6].to_vec();
    for index in 0..images {
        let entry = &icon[6 + 16 * index..][..16];
        let number = |at: usize| {
            u32::from_le_bytes(entry[at..at + 4].try_into().expect("four bytes")) as usize
        };
        let id = index as u16 + 1;
        resource(&mut out, RT_ICON, id, &icon[number(12)..][..number(8)]);
        group.extend(&entry[..12]);
        group.extend(id.to_le_bytes());
    }
    resource(&mut out, RT_GROUP_ICON, 1, &group);
    resource(&mut out, RT_VERSION, 1, &version_info());
    let manifest = fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("setup.manifest"));
    resource(&mut out, RT_MANIFEST, 1, &manifest.expect("setup.manifest"));
    out
}

fn resource(out: &mut Vec<u8>, kind: u16, name: u16, data: &[u8]) {
    let language: u16 = if kind == 0 { 0 } else { 0x0409 };
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(32u32.to_le_bytes());
    for id in [kind, name] {
        out.extend(0xffffu16.to_le_bytes());
        out.extend(id.to_le_bytes());
    }
    out.extend([0; 4]); // data version
    out.extend(if kind == 0 { 0u16 } else { 0x1030 }.to_le_bytes());
    out.extend(language.to_le_bytes());
    out.extend([0; 8]); // version and characteristics
    out.extend(data);
    align(out);
}

fn align(out: &mut Vec<u8>) {
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

fn version_info() -> Vec<u8> {
    let number = |name: &str| env::var(name).ok().and_then(|n| n.parse().ok()).unwrap_or(0u32);
    let high = number("CARGO_PKG_VERSION_MAJOR") << 16 | number("CARGO_PKG_VERSION_MINOR");
    let low = number("CARGO_PKG_VERSION_PATCH") << 16;
    let version = env::var("CARGO_PKG_VERSION").expect("a version");
    let mut fixed = Vec::new();
    // Signature, structure version, file and product version, flags mask,
    // flags, Windows NT, application, and no subtype or date.
    for value in [0xfeef_04bd, 0x1_0000, high, low, high, low, 0x3f, 0, 0x4_0004, 1, 0, 0, 0] {
        fixed.extend(u32::to_le_bytes(value));
    }
    let strings: Vec<Vec<u8>> = [
        ("CompanyName", "open-codecs contributors"),
        ("FileDescription", "open-codecs setup"),
        ("FileVersion", &version),
        ("LegalCopyright", "MIT OR Apache-2.0"),
        ("OriginalFilename", "open-codecs-setup.exe"),
        ("ProductName", "open-codecs"),
        ("ProductVersion", &version),
    ]
    .iter()
    .map(|(key, value)| {
        let text: Vec<u8> = wide(value);
        block(key, 1, (text.len() / 2) as u16, &text, &[])
    })
    .collect();
    let table = block("040904b0", 1, 0, &[], &strings);
    let translation = block("Translation", 0, 4, &[0x09, 0x04, 0xb0, 0x04], &[]);
    let children = [
        block("StringFileInfo", 1, 0, &[], &[table]),
        block("VarFileInfo", 1, 0, &[], &[translation]),
    ];
    block("VS_VERSION_INFO", 0, fixed.len() as u16, &fixed, &children)
}

fn wide(text: &str) -> Vec<u8> {
    text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
}

/// One node of the version tree; its own length comes first.
fn block(key: &str, kind: u16, length: u16, value: &[u8], children: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0, 0];
    out.extend(length.to_le_bytes());
    out.extend(kind.to_le_bytes());
    out.extend(wide(key));
    align(&mut out);
    out.extend(value);
    for child in children {
        align(&mut out);
        out.extend(child);
    }
    let size = out.len() as u16;
    out[..2].copy_from_slice(&size.to_le_bytes());
    out
}
