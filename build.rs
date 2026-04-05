use std::env;
use std::path::PathBuf;

fn main() {
    let llama_dir = PathBuf::from(
        env::var("LLAMA_CPP_DIR").unwrap_or_else(|_| "../../ggml-org/llama.cpp".to_string()),
    );

    if !llama_dir.join("CMakeLists.txt").exists() {
        panic!(
            "llama.cpp が見つかりません。LLAMA_CPP_DIR 環境変数でパスを指定するか、\n\
             デフォルトの ../../ggml-org/llama.cpp にリポジトリを配置してください。"
        );
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let is_apple = target_os == "macos" || target_os == "ios";

    // ── 1. cmake で llama.cpp をビルド ──
    let mut cmake_cfg = cmake::Config::new(&llama_dir);
    cmake_cfg
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("LLAMA_BUILD_TESTS", "OFF")
        .define("LLAMA_BUILD_EXAMPLES", "OFF")
        .define("LLAMA_BUILD_TOOLS", "OFF")
        .define("LLAMA_BUILD_SERVER", "OFF")
        .define("GGML_OPENMP", "OFF");

    if is_apple {
        cmake_cfg.define("GGML_METAL", "ON");
    }

    let dst = cmake_cfg.build();

    // ── 2. 静的ライブラリをリンク ──
    // cmake の出力先から .a ファイルを自動検出
    for lib_dir in &["lib", "lib64"] {
        let dir = dst.join(lib_dir);
        if dir.is_dir() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().map_or(false, |e| e == "a") {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            let name = stem.strip_prefix("lib").unwrap_or(stem);
                            println!("cargo:rustc-link-lib=static={name}");
                        }
                    }
                }
            }
        }
    }

    // C++ 標準ライブラリ
    if is_apple {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }

    // Apple フレームワーク
    if is_apple {
        for fw in &["Foundation", "Metal", "MetalKit", "Accelerate"] {
            println!("cargo:rustc-link-lib=framework={fw}");
        }
    }

    // ── 3. bindgen で llama.h から FFI バインディングを生成 ──
    let bindings = bindgen::Builder::default()
        .header(llama_dir.join("include/llama.h").to_str().unwrap())
        .clang_arg(format!("-I{}", llama_dir.join("ggml/include").display()))
        .clang_arg(format!("-I{}", llama_dir.join("include").display()))
        // llama_* と ggml_* のみ公開
        .allowlist_function("llama_.*")
        .allowlist_function("ggml_.*")
        .allowlist_type("llama_.*")
        .allowlist_type("ggml_.*")
        .allowlist_var("LLAMA_.*")
        .allowlist_var("GGML_.*")
        // C の enum 型名と同名の関数を除外 (名前衝突を回避)
        .blocklist_function("ggml_backend_dev_type")
        .blocklist_function("llama_vocab_type")
        .blocklist_function("llama_pooling_type")
        // サイズの大きい enum は Rust enum にしない
        .default_enum_style(bindgen::EnumVariation::NewType {
            is_bitfield: false,
            is_global: false,
        })
        .derive_default(true)
        .generate()
        .expect("bindgen: バインディングの生成に失敗");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("bindgen: ファイルの書き込みに失敗");

    // ── 4. 再ビルドの条件 ──
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo:rerun-if-changed={}", llama_dir.join("include/llama.h").display());
    println!("cargo:rerun-if-changed={}", llama_dir.join("ggml/include/ggml.h").display());
}
