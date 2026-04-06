# --model repo のみ指定時に .gguf ファイル一覧を表示して終了

## Context

`--model unsloth/gemma-4-27B-it-GGUF` のように repo のみ（`:file` なし）で指定された場合、リポジトリ内の .gguf ファイル一覧を表示してコマンドを終了する。ユーザーはそこからファイル名を確認し `repo:file` 形式で再実行する。

## 変更対象ファイル

### `src/main.rs` のみ

`resolve_model` のステップ 2 を拡張:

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

    // 3. repo のみ（/ を含むが : を含まない）→ .gguf ファイル一覧を表示して終了
    if spec.contains('/') && !spec.contains(':') {
        let home = std::env::var("HOME")?;
        let cache_dir = PathBuf::from(&home).join(".local/share/localai/models");
        let api = hf_hub::api::sync::ApiBuilder::new()
            .with_cache_dir(cache_dir)
            .build()?;
        let repo = api.model(spec.to_string());
        let info = repo.info()?;
        let gguf_files: Vec<_> = info.siblings
            .iter()
            .filter(|s| s.rfilename.ends_with(".gguf"))
            .collect();

        if gguf_files.is_empty() {
            return Err(format!("{spec} に .gguf ファイルが見つかりません").into());
        }

        // ファイル一覧は stdout（パイプで使えるように）
        println!("{spec} 内の .gguf ファイル:\n");
        for f in &gguf_files {
            println!("  {}", f.rfilename);
        }
        // ヒントは stderr
        eprintln!("\n使用例:");
        eprintln!("  localai --model {spec}:{}", gguf_files[0].rfilename);
        std::process::exit(0);
    }

    // 4. どちらでもない
    Err(format!(
        "モデルが見つかりません: {spec}\n\
         ローカルファイルパスまたは repo:file 形式で指定してください\n\
         例: --model unsloth/gemma-4-27B-it-GGUF:gemma-4-27B-it-Q4_K_M.gguf"
    ).into())
}
```

## 変更しないもの
- `src/agent.rs` — 変更なし
- `src/lib.rs` — 変更なし

## 検証
1. `cargo build` が成功すること
2. `localai --model unsloth/gemma-4-27B-it-GGUF` で .gguf ファイル一覧が表示されて終了すること
3. `localai --model unsloth/gemma-4-27B-it-GGUF:gemma-4-27B-it-Q4_K_M.gguf` でダウンロード + 起動されること
4. 既存の動作に影響がないこと
