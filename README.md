# localai-rs

llama.cpp を直接ビルドして GGUF モデルの推論を行う Rust プロジェクトです。
モデルパスを省略すると HuggingFace から自動ダウンロードします。

## ディレクトリ構成

```
localai-rs/
├── Cargo.toml
├── build.rs        # llama.cpp を cmake でビルド + bindgen で FFI 生成
├── src/
│   ├── lib.rs      # safe ラッパー (~200行)
│   └── main.rs     # 推論 CLI
```

## 前提条件

- Rust 1.75+
- CMake 3.16+
- macOS: Xcode Command Line Tools (`xcode-select --install`)
- Linux: clang, cmake, libstdc++

## セットアップ

```bash
# 1. llama.cpp を任意の場所に clone
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp

# 2. LLAMA_CPP_DIR を指定してビルド & 実行 (モデルは自動ダウンロード)
LLAMA_CPP_DIR=~/llama.cpp cargo run --release -- "日本の首都はどこですか？"
```

デフォルトでは `../../ggml-org/llama.cpp` を参照します。
別の場所に配置する場合は `LLAMA_CPP_DIR` 環境変数でパスを指定してください。

モデルを手動で指定する場合:

```bash
LLAMA_CPP_DIR=~/llama.cpp cargo run --release -- models/gemma-4-E2B-it-Q4_K_M.gguf "日本の首都はどこですか？"
```

初回ビルドは llama.cpp の C++ コンパイルに数分かかります。
モデルは `~/.cache/localai/models/` にキャッシュされます。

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

- **build.rs**: cmake で llama.cpp をビルド、bindgen で FFI を自動生成
- **safe ラッパー**: ~200 行の最小限の Rust ラッパー (Backend, Model, Context, Batch, Sampler)
- **モデル自動ダウンロード**: `hf-hub` クレートで HuggingFace から取得・キャッシュ
- **llama.cpp の配置**: `LLAMA_CPP_DIR` 環境変数で任意のパスを指定可能

## トラブルシューティング

### `unknown model architecture: 'gemma4'`

llama.cpp のバージョンが古いです。更新してください:

```bash
cd ~/llama.cpp && git pull origin master && cd -
cargo clean && cargo run --release -- ...
```

### `llama_batch` の `logits` フィールドが見つからない

llama.cpp の最近のバージョンで `logits` が `output` にリネームされた可能性があります。
`src/lib.rs` の `Batch::add` 内の `.logits` を `.output` に変更してください。
