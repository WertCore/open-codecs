//! A build for one codec must not pull in another.
//!
//! What a crate depends on decides what can be linked, so this asks cargo for
//! the dependency tree of each single-feature build. A shared crate growing a
//! dependency on a codec, or a codec on another codec, fails here.

use std::collections::BTreeSet;
use std::process::Command;

const CODECS: [&str; 7] = ["av1", "avc", "hevc", "mjpeg", "vp8", "vp9", "vvc"];

/// The `oc-*` crates in the normal dependency tree of `package`, itself
/// excluded.
fn tree(package: &str, features: &str) -> BTreeSet<String> {
    let output = Command::new(env!("CARGO"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["tree", "--edges", "normal", "--prefix", "none", "--format", "{p}"])
        .args(["--package", package, "--no-default-features", "--features", features])
        .output()
        .expect("cargo runs");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let names: BTreeSet<String> = text
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| name.starts_with("oc-"))
        .map(str::to_string)
        .collect();
    assert!(names.contains(package), "unexpected cargo tree output:\n{text}");
    names.into_iter().filter(|name| name != package).collect()
}

fn codecs_in(tree: &BTreeSet<String>) -> Vec<&str> {
    CODECS.into_iter().filter(|codec| tree.contains(&format!("oc-{codec}"))).collect()
}

#[test]
fn each_feature_links_only_its_codec() {
    for codec in CODECS {
        assert_eq!(codecs_in(&tree("oc-codecs", codec)), [codec], "feature {codec}");
    }
    assert_eq!(codecs_in(&tree("oc-codecs", &CODECS.join(","))), CODECS);
}

#[test]
fn codec_and_shared_crates_reach_no_other_codec() {
    for codec in CODECS {
        let package = format!("oc-{codec}");
        assert!(codecs_in(&tree(&package, "")).is_empty(), "{package}");
    }
    assert!(tree("oc-bitstream", "").is_empty());
    assert!(tree("oc-threads", "").is_empty());
    assert!(codecs_in(&tree("oc-mp4", "")).is_empty());
    assert_eq!(codecs_in(&tree("oc-heif", "")), ["hevc"]);
}

/// The Windows integrations hand their features on to `oc-codecs`.
#[test]
fn a_platform_build_links_only_the_codecs_it_names() {
    for package in ["oc-dshow", "oc-mft"] {
        for codec in CODECS {
            assert_eq!(codecs_in(&tree(package, codec)), [codec], "{package} with {codec}");
        }
        assert!(codecs_in(&tree(package, "")).is_empty(), "{package}");
    }
    // The installer carries the DLLs and needs no decoder itself.
    assert!(codecs_in(&tree("oc-setup", "")).is_empty());
}
