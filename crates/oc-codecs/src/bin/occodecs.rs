//! List the codecs this build ships, for humans and for installers.
//!
//! `occodecs --json` is the loose coupling between the installers and the
//! codec set: install.ps1 never names a codec itself, it asks this tool (which
//! reads the same registry the filter registers from) which codecs and file
//! extensions exist.

use oc_codecs::all;
use oc_media::fourcc_text;

fn clsid(uid: &[u8; 16]) -> String {
    let data1 = u32::from_be_bytes([uid[0], uid[1], uid[2], uid[3]]);
    let data2 = u16::from_be_bytes([uid[4], uid[5]]);
    let data3 = u16::from_be_bytes([uid[6], uid[7]]);
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        data1,
        data2,
        data3,
        uid[8],
        uid[9],
        uid[10],
        uid[11],
        uid[12],
        uid[13],
        uid[14],
        uid[15]
    )
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn quote_list(items: &[String]) -> String {
    let quoted: Vec<String> = items
        .iter()
        .map(|item| format!("\"{}\"", escape(item)))
        .collect();
    format!("[{}]", quoted.join(","))
}

fn main() {
    let mut json = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--json" => json = true,
            "--help" | "-h" => {
                println!("usage: ocodecs [--json]");
                println!();
                println!("Lists the codecs this build ships. --json is for installers.");
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    if json {
        let codecs: Vec<String> = all()
            .iter()
            .map(|codec| {
                let info = codec.info();
                let fourccs: Vec<String> =
                    info.fourccs.iter().map(|&v| fourcc_text(v)).collect();
                let extensions: Vec<String> =
                    info.extensions.iter().map(|value| value.to_string()).collect();
                format!(
                    "{{\"id\":\"{}\",\"name\":\"{}\",\"clsid\":\"{}\",\"fourccs\":{},\"extensions\":{}}}",
                    escape(info.id),
                    escape(info.name),
                    clsid(&info.uid),
                    quote_list(&fourccs),
                    quote_list(&extensions)
                )
            })
            .collect();
        println!("{{\"codecs\":[{}]}}", codecs.join(","));
        return;
    }
    println!(
        "{:<8} {:<20} {:<40} {:<20} {}",
        "id", "name", "class", "subtypes", "extensions"
    );
    for codec in all() {
        let info = codec.info();
        let fourccs: Vec<String> = info.fourccs.iter().map(|&v| fourcc_text(v)).collect();
        println!(
            "{:<8} {:<20} {:<40} {:<20} {}",
            info.id,
            info.name,
            clsid(&info.uid),
            fourccs.join(" "),
            info.extensions.join(" ")
        );
    }
}
