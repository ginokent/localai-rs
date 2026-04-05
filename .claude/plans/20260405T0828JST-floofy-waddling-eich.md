# プロジェクト名変更: gemma4-rs → localai-rs

## Context
プロジェクト名を `gemma4-rs` から `localai-rs` に変更する。クレート名は `localai`（`-rs` はリポジトリ名のみ）。将来的にモデルを切り替え可能にする前提で、Gemma 固有の記述も汎用化する。

## 変更対象

### 1. `Cargo.toml`
- `name = "gemma4-rs"` → `name = "localai"`

### 2. `src/main.rs`
- `gemma4_rs::` → `localai::` (全5箇所: Backend, Model, Context, Batch, Sampler)
- L7: 使用例の `gemma-4-E2B-it-Q4_K_M.gguf` → `model.gguf` のような汎用的な例に変更
- L34: コメント `// Gemma 4 チャットテンプレート` → `// チャットテンプレート` に変更
- L63: コメント `// ── 6. サンプラー設定 (Gemma 4 推奨パラメータ) ──` → `// ── 6. サンプラー設定 ──` に変更

### 3. `src/lib.rs`
- L326: コメント `/// Gemma 4 推奨: top_k=64, top_p=0.95, temp=1.0` → `/// デフォルト: top_k=64, top_p=0.95, temp=1.0` に変更

### 4. `README.md`
- L1: `# gemma4-rs` → `# localai-rs`
- L3: 説明文を汎用化: `Gemma 4 の推論を行う` → `GGUF モデルの推論を行う`
- L9: ディレクトリツリー `gemma4-rs/` → `localai-rs/`
- L28: コメント `Gemma 4 対応済み` → 削除または汎用化
- L34-36, L39: Gemma モデルのダウンロード例はそのまま残す（具体的な使用例として有用）
- L48-49: モデル表は具体例として残す
- L72: トラブルシューティング `unknown model architecture: 'gemma4'` はそのまま残す（実用的な情報）

## 変更しないもの
- `build.rs` — gemma/localai への参照なし
- 使用例としてのモデルファイル名（`gemma-4-E2B-it-Q4_K_M.gguf` 等）— 具体例として有用
- トラブルシューティングの Gemma 固有エラーメッセージ — 実用的な情報
- huggingface-cli のダウンロードコマンド

## 検証
- `cargo build` が成功すること
