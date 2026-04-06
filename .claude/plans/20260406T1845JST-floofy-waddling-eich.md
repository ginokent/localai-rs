# エージェントループの3点修正

## Context

E4B モデルでのテスト結果から、以下の3つの問題が判明:
1. モデルが `<tool_call|>` の後に `<turn|>` を生成せず `<|tool_response>` を生成する → 偽の検索結果を捏造
2. n_ctx=2048 がエージェントモードでは不足 → コンテキスト長超過エラー
3. `std::process::exit` が Drop を正しく実行しない → llama.cpp の Metal デバイス解放でクラッシュ

## 変更対象ファイル

### 1. `src/agent.rs` — 停止条件の拡張

**`ChatFormat` trait に EOG トークンリスト返却メソッドを追加:**
```rust
/// 生成停止すべき全てのトークン ID を返す
fn stop_tokens(&self) -> Vec<i32>;
```

`turn_end_token()` は削除し、`stop_tokens()` に置き換える。

**`Gemma4Format`:**
```rust
pub fn new(eos_token: i32, tool_response_token: i32) -> Self
```
- `eos_token`: 106 (`<turn|>`)
- `tool_response_token`: 50 (`<|tool_response>`)
- `stop_tokens()` → `vec![self.eos_token, self.tool_response_token]`

**`generate_until_turn_end` を修正:**
```rust
let stop_tokens = self.format.stop_tokens();
// ...
if stop_tokens.contains(&new_token) {
    break;
}
```

### 2. `src/main.rs` — n_ctx 増加 + Gemma4Format コンストラクタ変更 + process::exit 排除

**n_ctx:**
- エージェントモード: `n_ctx = 32768`（ツール宣言 + 検索結果 + ページ本文 + 複数ラウンドに対応。KV キャッシュ ~1.8 GB）
- 通常モード: `n_ctx = 2048`（従来通り）

**Gemma4Format コンストラクタ:**
```rust
// token 50 = <|tool_response> (llama.cpp の EOG トークンリストから確認済み)
let format = localai::agent::Gemma4Format::new(vocab.eos(), 50);
```

**process::exit の排除:**
`run_agent` と `run_simple` を `Result` を返す関数に変更し、`main` で match してエラー表示。これにより Drop が正しく呼ばれ、Metal デバイスの解放が安全に行われる。

```rust
fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1); // ここだけ process::exit（Drop 対象なし）
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    // ... Model, Agent 等は全てここのスコープ内で Drop される
}
```

## 変更しないもの
- `src/lib.rs` — 変更なし
- `build.rs` — 変更なし
- `Cargo.toml` — 変更なし

## 検証
1. `cargo build` が成功すること
2. `cargo run -- --agent "2026年 日本で人口が最も多い都市は？"` で:
   - `<tool_call|>` の後にモデルの偽応答が生成されずに停止
   - SearXNG 検索結果が正しく注入される
   - コンテキスト長超過なし（n_ctx=8192）
   - 終了時にクラッシュしない
