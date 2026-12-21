//! Builds pinned permissive AFF3CT v4.8.0 + MIPP polar SC/SCL comparison bridge.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pinned commit for `aff3ct/aff3ct` tag `v4.8.0` (MIT license).
const AFF3CT_REVISION: &str = "0b10f5cc8931c4b8deacdeade303a6bc522260bf";
/// Pinned `aff3ct/MIPP` submodule commit for AFF3CT `v4.8.0` (MIT license).
const MIPP_REVISION: &str = "9582f844b2b111829d3aa52f97ebd1efcec66ac7";

fn run(command: &mut Command) {
    let output = command.output().expect("execute native source checkout");
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn checkout(root: &Path, name: &str, repository: &str, revision: &str) -> PathBuf {
    let path = root.join(name);
    if !path.exists() {
        run(Command::new("git")
            .args(["clone", "--filter=blob:none", "--no-checkout", repository])
            .arg(&path));
        run(Command::new("git")
            .arg("-C")
            .arg(&path)
            .args(["fetch", "--depth", "1", "origin", revision]));
        run(Command::new("git")
            .arg("-C")
            .arg(&path)
            .args(["checkout", "--detach", revision]));
    }
    let output = Command::new("git")
        .arg("-C")
        .arg(&path)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("read pinned revision");
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        revision,
        "native checkout must retain its pin"
    );
    path
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=native/aff3ct_bridge.cpp");
    println!("cargo::rerun-if-changed=native/shim/streampu.hpp");
    println!("cargo::rerun-if-changed=native/shim/Module/Decoder/Decoder_SIHO.hpp");

    println!("cargo::rustc-env=AFF3CT_REVISION={AFF3CT_REVISION}");
    println!("cargo::rustc-env=MIPP_REVISION={MIPP_REVISION}");

    let root = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let aff3ct = checkout(
        &root,
        "aff3ct",
        "https://github.com/aff3ct/aff3ct.git",
        AFF3CT_REVISION,
    );
    let mipp = checkout(
        &root,
        "MIPP",
        "https://github.com/aff3ct/MIPP.git",
        MIPP_REVISION,
    );

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .warnings(false)
        .include("native/shim")
        .include(aff3ct.join("include"))
        .include(mipp.join("include"))
        .file(aff3ct.join("src/Tools/Code/Polar/Pattern_polar_parser.cpp"))
        .file(aff3ct.join("src/Tools/Code/Polar/fb_assert.cpp"))
        .file("native/aff3ct_bridge.cpp");

    // Compile AFF3CT with host-native ISA flags so MIPP uses the node's SIMD width fairly.
    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        build.flag_if_supported("-march=native");
    }

    build.compile("sc_engine_aff3ct_bridge");
}
