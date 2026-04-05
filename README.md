# localai-rs

llama.cpp を直接ビルドして GGUF モデルの推論を行う、最小構成の Rust プロジェクトです。
外部 Rust クレートへの依存はビルド時の `cmake` と `bindgen` のみです。

## ディレクトリ構成

```
localai-rs/
├── Cargo.toml
├── build.rs        # llama.cpp を cmake でビルド + bindgen で FFI 生成
├── src/
│   ├── lib.rs      # safe ラッパー (~200行)
│   └── main.rs     # 推論 CLI
└── llama.cpp/      # git submodule (llama.cpp 本体)
```

## 前提条件

- Rust 1.75+
- CMake 3.16+
- macOS: Xcode Command Line Tools (`xcode-select --install`)
- Linux: clang, cmake, libstdc++

## セットアップ

```bash
# 1. llama.cpp を submodule として追加
git submodule add https://github.com/ggml-org/llama.cpp llama.cpp
git submodule update --init

# 2. モデルをダウンロード (huggingface-cli が便利)
pip install huggingface-cli
huggingface-cli download unsloth/gemma-4-E2B-it-GGUF \
  gemma-4-E2B-it-Q4_K_M.gguf \
  --local-dir models/

# 3. ビルド & 実行
cargo run --release -- models/gemma-4-E2B-it-Q4_K_M.gguf "日本の首都はどこですか？"
```

初回ビルドは llama.cpp の C++ コンパイルに数分かかります。

## モデルの選択

| モデル | サイズ | 用途 |
|--------|--------|------|
| `gemma-4-E2B-it-Q4_K_M.gguf` | ~1.5 GB | iPhone / 軽量環境向け |
| `gemma-4-E4B-it-Q4_K_M.gguf` | ~2.8 GB | より高品質 |

## iOS 向けビルド

```bash
# ターゲット追加
rustup target add aarch64-apple-ios

# lib.rs の crate-type を staticlib に変更して
cargo build --target aarch64-apple-ios --release
```

Metal GPU アクセラレーションは Apple ターゲットで自動的に有効になります。

## 設計方針

- **外部依存ゼロ** (ランタイム): llama.cpp の C API (`llama.h`) のみに依存
- **build.rs**: cmake で llama.cpp をビルド、bindgen で FFI を自動生成
- **safe ラッパー**: ~200 行の最小限の Rust ラッパー (Backend, Model, Context, Batch, Sampler)
- **llama.cpp のバージョン管理**: git submodule なので好きなコミットに固定可能

## トラブルシューティング

### `unknown model architecture: 'gemma4'`

llama.cpp の submodule が古いです。更新してください:

```bash
cd llama.cpp && git pull origin master && cd ..
cargo clean && cargo run --release -- ...
```

### `llama_batch` の `logits` フィールドが見つからない

llama.cpp の最近のバージョンで `logits` が `output` にリネームされた可能性があります。
`src/lib.rs` の `Batch::add` 内の `.logits` を `.output` に変更してください。
