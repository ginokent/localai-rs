# デフォルトモデルの自動ダウンロード機能

## Context
ユーザーがモデルパスを指定せずに `localai "プロンプト"` と実行した場合、`unsloth/gemma-4-E2B-it-GGUF` の `gemma-4-E2B-it-Q4_K_M.gguf` を自動ダウンロードして使用する。

## 変更対象ファイル

### 1. `Cargo.toml` — `hf-hub` 依存追加
```toml
[dependencies]
hf-hub = "0.4"
```

### 2. `src/main.rs` — 引数パース変更 + ダウンロードロジック追加

**定数定義** (ファイル先頭):
```rust
const DEFAULT_HF_REPO: &str = "unsloth/gemma-4-E2B-it-GGUF";
const DEFAULT_MODEL_FILE: &str = "gemma-4-E2B-it-Q4_K_M.gguf";
```

**引数パース変更**:
- `args.len() == 2` → プロンプトのみ、デフォルトモデル自動ダウンロード
- `args.len() == 3` → モデルパス + プロンプト（従来通り）
- それ以外 → 使い方表示 + exit

**`resolve_default_model()` 関数追加**:
- `hf_hub::api::sync::ApiBuilder` で `~/.cache/localai/models` をキャッシュディレクトリに設定
- `repo.get(DEFAULT_MODEL_FILE)` でダウンロード（キャッシュ済みなら即座に返る）
- hf-hub がキャッシュ管理・リトライ・レジュームを自動処理

```rust
fn resolve_default_model() -> String {
    let home = std::env::var("HOME").expect("HOME が設定されていません");
    let cache_dir = std::path::PathBuf::from(&home).join(".cache/localai/models");

    eprintln!("デフォルトモデルを準備中: {DEFAULT_MODEL_FILE}");

    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_cache_dir(cache_dir)
        .build()
        .unwrap_or_else(|e| { eprintln!("エラー: {e}"); std::process::exit(1); });

    let repo = api.model(DEFAULT_HF_REPO.to_string());
    let path = repo.get(DEFAULT_MODEL_FILE)
        .unwrap_or_else(|e| { eprintln!("モデルのダウンロードに失敗: {e}"); std::process::exit(1); });

    path.to_string_lossy().into_owned()
}
```

### 3. `.gitignore` — モデルファイル除外追加
```
/models/
*.gguf
```

### 4. `build.rs` — llama.cpp パスを環境変数で切替可能に

現在 `PathBuf::from("llama.cpp")` でハードコードされている。環境変数 `LLAMA_CPP_DIR` で指定可能にし、デフォルトを `../../ggml-org/llama.cpp` に変更。

```rust
let llama_dir = PathBuf::from(
    env::var("LLAMA_CPP_DIR").unwrap_or_else(|_| "../../ggml-org/llama.cpp".to_string())
);
```

エラーメッセージも更新:
```
llama.cpp が見つかりません。LLAMA_CPP_DIR 環境変数でパスを指定するか、
デフォルトの ../../ggml-org/llama.cpp にリポジトリを配置してください。
```

`rerun-if-changed` も `llama_dir` を使うように修正:
```rust
println!("cargo:rerun-if-changed=build.rs");
println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
println!("cargo:rerun-if-changed={}", llama_dir.join("include/llama.h").display());
println!("cargo:rerun-if-changed={}", llama_dir.join("ggml/include/ggml.h").display());
```

## 変更しないもの
- `src/lib.rs` — ライブラリ層はモデル非依存のまま

## 検証
1. `cargo build` が成功すること
2. `cargo run -- "テスト"` でデフォルトモデルが `~/.cache/localai/models/` にダウンロードされること
3. 2回目の `cargo run -- "テスト"` で再ダウンロードされないこと（キャッシュ利用）
4. `cargo run -- ./models/gemma-4-E2B-it-Q4_K_M.gguf "テスト"` で従来通り動作すること
5. `LLAMA_CPP_DIR=./llama.cpp cargo build` でカスタムパスが使えること
