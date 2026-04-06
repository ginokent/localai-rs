# --model で HuggingFace リポジトリからの自動ダウンロードに対応

## Context

現在 `--model` はローカルファイルパスのみ受け付ける。HuggingFace リポジトリ名を `repo:file` 形式で指定した場合に自動ダウンロードする機能を追加する。

## 変更対象ファイル

### `src/main.rs` のみ

`--model` の値を解釈するロジックを `resolve_model` に統一:
1. ローカルファイルとして存在するか → そのパスを使用
2. `repo/name:filename.gguf` 形式（`:` と `/` を含む）→ HuggingFace からダウンロード
3. どちらでもない → エラー（ヒント付き）

```rust
fn resolve_model(spec: &str) -> Result<String, BoxError> {
    // 1. ローカルファイルとして存在するか
    if std::path::Path::new(spec).exists() {
        return Ok(spec.to_string());
    }

    // 2. repo:file 形式なら HuggingFace からダウンロード
    if let Some((repo, file)) = spec.split_once(':') {
        if repo.contains('/') {
            eprintln!("モデルを準備中: {repo} / {file}");
            let home = std::env::var("HOME")?;
            let cache_dir = PathBuf::from(&home).join(".local/share/localai/models");
            let api = hf_hub::api::sync::ApiBuilder::new()
                .with_cache_dir(cache_dir)
                .build()?;
            let path = api.model(repo.to_string()).get(file)?;
            return Ok(path.to_string_lossy().into_owned());
        }
    }

    // 3. どちらでもない
    Err(format!(
        "モデルが見つかりません: {spec}\n\
         ローカルファイルパスまたは repo:file 形式で指定してください\n\
         例: --model unsloth/gemma-4-27B-it-GGUF:gemma-4-27B-it-Q4_K_M.gguf"
    ).into())
}
```

`resolve_default_model` は削除し、`resolve_model` に統合:
```rust
const DEFAULT_MODEL_SPEC: &str = "unsloth/gemma-4-E4B-it-GGUF:gemma-4-E4B-it-Q4_K_M.gguf";

// --model 未指定時: resolve_model(DEFAULT_MODEL_SPEC)
// --model 指定時:   resolve_model(&user_specified_value)
```

使用例:
```
localai --model unsloth/gemma-4-27B-it-GGUF:gemma-4-27B-it-Q4_K_M.gguf
localai --model /path/to/local/model.gguf
localai  # デフォルトモデルを自動ダウンロード
```

## 変更しないもの
- `src/agent.rs` — 変更なし
- `src/lib.rs` — 変更なし

## 検証
1. `cargo build` が成功すること
2. `localai --model unsloth/gemma-4-27B-it-GGUF:gemma-4-27B-it-Q4_K_M.gguf` でダウンロード + 起動されること
3. `localai --model /path/to/local.gguf` が従来通り動作すること
4. `localai` でデフォルトモデルが自動ダウンロードされること
5. `localai --model nonexistent.gguf` でヒント付きエラーが表示されること
