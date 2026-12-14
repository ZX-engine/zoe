use std::path::{Path, PathBuf};

fn main() {
    slint_build::compile("ui/admin.slint").expect("Failed to compile Slint UI definition");

    println!("cargo:rustc-check-cfg=cfg(zoe_native_available)");
    println!("cargo:rerun-if-changed=native/zoe_llama_shim.c");
    println!("cargo:rerun-if-changed=native/zoe_stream_shim.c");
    println!("cargo:rerun-if-env-changed=ZOE_LLAMA_DIR");
    println!("cargo:rerun-if-env-changed=ZOE_SKIP_NATIVE");

    if std::env::var_os("ZOE_SKIP_NATIVE").is_some() {
        println!(
            "cargo:warning=ZOE_SKIP_NATIVE set; building without the native llama.cpp backend"
        );
        return;
    }

    let root = std::env::var_os("ZOE_LLAMA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("third_party/llama.cpp"));
    let build = root.join("build");
    let ggml_release = build.join("ggml").join("src").join("Release");
    let llama_release = build.join("src").join("Release");

    let required_libs = [
        ggml_release.join("ggml.lib"),
        ggml_release.join("ggml-base.lib"),
        ggml_release.join("ggml-cpu.lib"),
        llama_release.join("llama.lib"),
    ];

    // Declare the library paths unconditionally, before the existence
    // check: without this, Cargo caches the "no native backend" result and
    // never reruns this script when the libraries appear later (e.g. after
    // scripts/build-native.ps1), leaving cfg(zoe_native_available) unset.
    for lib in &required_libs {
        println!("cargo:rerun-if-changed={}", lib.display());
    }

    if !required_libs.iter().all(|p| p.exists()) {
        println!(
            "cargo:warning=native llama.cpp libraries not found under {}; \
             building without the native backend. Run scripts/build-native.ps1 to enable it.",
            build.display()
        );
        return;
    }

    let include = root.join("include");
    let ggml_include = root.join("ggml").join("include");
    if !include.join("llama.h").exists() || !ggml_include.join("ggml.h").exists() {
        println!(
            "cargo:warning=llama.cpp headers not found under {}; native backend disabled",
            root.display()
        );
        return;
    }

    cc::Build::new()
        .file("native/zoe_llama_shim.c")
        .file("native/zoe_stream_shim.c")
        .include(&include)
        .include(&ggml_include)
        .warnings(false)
        .compile("zoe_llama_shim");

    emit_link_search(&ggml_release);
    emit_link_search(&llama_release);

    println!("cargo:rustc-link-lib=static=llama");
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-base");
    println!("cargo:rustc-link-lib=static=ggml-cpu");

    // Windows system libraries required by the static ggml/llama build.
    for lib in ["advapi32", "ole32", "shell32", "user32", "bcrypt", "ws2_32"] {
        println!("cargo:rustc-link-lib={lib}");
    }

    println!("cargo:rustc-cfg=zoe_native_available");
}

fn emit_link_search(path: &Path) {
    println!("cargo:rustc-link-search=native={}", path.display());
}
