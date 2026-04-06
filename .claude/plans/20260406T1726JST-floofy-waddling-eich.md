# 検索ツール付きエージェントループの追加

## Context

ローカル LLM にツール呼び出し機能を持たせ、Web 検索などの外部ツールを実行できるエージェントループを実装する。
Gemma 4 のネイティブ tool calling 形式を使うが、将来モデルを差し替えられるよう trait で抽象化する。
検索にはローカル SearXNG (`localhost:8080`) を使用。検索プロバイダはコールバックで差し替え可能な設計とする。

## Gemma 4 Tool Calling 形式（調査結果）

```
# システムプロンプト内でツール宣言
<bos><|turn>system
You are a helpful assistant.
<|tool>declaration:web_search{description:<|"|>Search the web<|"|>,parameters:{properties:{query:{description:<|"|>Search query<|"|>,type:<|"|>STRING<|"|>}},required:[<|"|>query<|"|>]}}<tool|>
<turn|>

# ユーザー質問
<|turn>user
2026年4月の最新AIニュースは？<turn|>

# モデルがツール呼び出しを生成
<|turn>model
<|tool_call>call:web_search{query:<|"|>AI news April 2026<|"|>}<tool_call|><turn|>

# ツール結果を注入（model ターンの続きとして）
<|turn>user
<|tool_response>response:web_search{value:<|"|>検索結果...<|"|>}<tool_response|><turn|>

# モデルが最終回答を生成
<|turn>model
2026年4月のAIニュースとして...<turn|>
```

## 技術的に可能な理由

- KV キャッシュは `Context` 内に自動保持される（decode 間で消えない）
- `batch.clear()` → `batch.add(token, pos, true)` → `ctx.decode(&batch)` のパターンで途中にトークンを注入可能
- `cur_pos` を追跡すれば、ツール結果のトークンを正しい位置に挿入して生成を再開できる

## 変更対象ファイル

### 1. `src/agent.rs`（新規）— Agent 層

`lib.rs` は ~350 行の FFI ラッパーのまま維持。Agent ロジックは `src/agent.rs` に分離し、`lib.rs` で `pub mod agent;` する。

**新規 trait: `ChatFormat`**（モデル形式の抽象化）

メソッドは最小限に絞る:
```rust
pub trait ChatFormat {
    /// ツール宣言を含む初回プロンプト全体を構築（BOS 含む）
    fn format_prompt(&self, system: &str, user: &str, tools: &[ToolDef]) -> String;
    /// ツール結果注入 + 次の model ターン開始のテキストを構築
    /// 停止トークン（turn end）は decode されずに停止するため、先頭に含める
    /// results: Vec<(tool_name, result_text)>
    /// 例 Gemma4: "<turn|>\n<|turn>user\n<|tool_response>...<tool_response|>...<turn|>\n<|turn>model\n"
    fn format_tool_results(&self, results: &[(String, String)]) -> String;
    /// 生成テキストから全ての tool_call を検出
    fn parse_tool_calls(&self, generated: &str) -> Vec<ToolCall>;
    /// ターン終了トークン ID を返す（テキストマッチより確実）
    fn turn_end_token(&self) -> i32;
}
```

**`Gemma4Format` 実装**: 上記 trait の Gemma 4 形式実装。コンストラクタは `Gemma4Format::new(eos_token: i32)`。

`parse_tool_calls` のパース戦略:
- `<|tool_call>call:` と `<tool_call|>` で囲まれた部分を抽出
- 関数名: `call:` の直後から `{` の直前まで
- 引数: Gemma 4 独自 dict 形式 → JSON 変換
  - `<|"|>value<|"|>` → `"value"` に置換
  - key は引用符なし → `"key"` に変換
  - ネストした dict/array はそのまま再帰的に処理
  - 簡易的な実装: `<|"|>` → `"` に一括置換 + key のクオート追加で概ね対応可能
  - 完全な PEG パーサーは不要（llama.cpp の gemma4_to_json 相当を簡易実装）

**データ型**:
```rust
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: Vec<ToolParam>,
}
pub struct ToolParam {
    pub name: String,
    pub description: String,
    pub param_type: String, // "STRING", "NUMBER", etc.
    pub required: bool,
}
pub struct ToolCall {
    pub name: String,
    pub arguments: String, // JSON 文字列
}
```

**`Agent` 構造体**: Model 参照をライフタイムで保持（Vocab は Model 所有のポインタなので Model が先に drop されると UB）
```rust
pub struct Agent<'a, F: ChatFormat> {
    model: &'a Model,
    vocab: Vocab,        // Model から取得した Copy 型。Model が生きている限り安全
    ctx: Context,
    batch: Batch,
    sampler: Sampler,
    format: F,
    cur_pos: i32,
    n_ctx: u32,
    max_tokens_per_round: u32,
}
```

メソッド:
- `Agent::new(model: &'a Model, format, n_ctx, max_tokens_per_round, sampler_params) -> Result<Self>`
  - model の参照を保持し、`Vocab` と `Context` を取得。ライフタイム `'a` により Model が Agent より長生きすることをコンパイラが保証。
- `Agent::run<E, W>(&mut self, system, user, tools, tool_executor, writer) -> Result<String>`
  - `system: &str` — システムプロンプト
  - `user: &str` — ユーザープロンプト
  - `tools: &[ToolDef]` — ツール定義
  - `tool_executor: E where E: FnMut(&ToolCall) -> String` — ツール実行コールバック
  - `writer: W where W: std::io::Write` — ストリーミング出力先（全ラウンドのトークンを逐次書き出す）
  - `max_rounds: usize` — エージェントループの最大ラウンド数（無限ループ防止、例: 5）

`run` の内部フロー:
```
1. format.format_prompt(system, user, tools) をトークナイズ（add_special=false, BOS はテンプレート側で含む）
2. prefill: 全トークンをバッチに入れて一括 decode
3. 生成ループ開始（max_tokens_per_round まで）
4. トークンを1つずつ生成、テキストを蓄積
5. turn_end_token() との一致 or EOS で停止を検出
6. 停止後、蓄積テキストに対して parse_tool_calls() を実行
7. tool_calls が非空の場合:
   a. 各 tool_call に対して tool_executor(&tool_call) で外部ツール実行 → 結果取得
   b. 全結果をまとめて format.format_tool_results() でレスポンステキストを構築
   c. トークナイズ（add_special=false, BOS 不要）
   d. cur_pos + 注入トークン数 が n_ctx を超えないかチェック（超過ならエラー）
   e. 一括 prefill で注入（バッチにまとめて decode、logits は最後のトークンのみ true）
   f. cur_pos を更新
   g. 生成ループに戻る (ステップ3へ)
8. tool_call なし → 最終回答として当該ラウンドの蓄積テキストを返す（各ラウンドで蓄積テキストはリセット）
   ※ 全ラウンドで生成トークンを writer にストリーミング出力する
     （tool_call ラウンドでもユーザーに見える — 思考過程の可視化）
   ※ ラウンド数が max_rounds に達したら tool_call があっても打ち切り、蓄積テキストをそのまま返す
```

### 2. `src/lib.rs` — モジュール宣言追加のみ

```rust
pub mod agent;
```

既存の FFI ラッパー (Backend, Model, Vocab, Context, Batch, Sampler) は変更なし。

### 3. `src/main.rs` — Agent を使うモードの追加

引数パース拡張:
- `localai "プロンプト"` — 従来通り（ツールなし、単純生成）
- `localai --agent "プロンプト"` — エージェントモード（ツール付き）

エージェントモード時:
```rust
let format = localai::agent::Gemma4Format::new(vocab.eos());
let tools = vec![localai::agent::ToolDef { name: "web_search".into(), ... }];
let mut agent = localai::agent::Agent::new(&model, format, n_ctx, 512, (64, 0.95, 1.0, 42))?;
let stdout = std::io::stdout();
let result = agent.run(
    "You are a helpful assistant.",
    &user_prompt,
    &tools,
    |tool_call| { searxng_search(&tool_call.arguments) },  // SearXNG
    stdout.lock(),  // ストリーミング出力先
    5,              // max_rounds
)?;
```

### 4. 検索 API — ローカル SearXNG (`localhost:8080`)

`tool_executor` コールバック内で SearXNG の JSON API を叩く。

```
GET http://localhost:8080/search?q={query}&format=json
```

レスポンス構造:
```json
{
  "query": "...",
  "results": [
    { "url": "https://...", "title": "...", "content": "スニペット...", "score": 4.0 }
  ]
}
```

実装:
- `reqwest::blocking::get` で同期リクエスト（hf-hub の transitive dependency で利用可能）
- 上位 5 件の `title` + `url` + `content` をテキストとして整形し、tool_response として返す
- SearXNG のベース URL は環境変数 `SEARXNG_URL`（デフォルト: `http://localhost:8080`）で設定可能に
- **Cargo.toml に `reqwest` と `serde_json` を明示的に追加**（transitive dependency に頼らない）

### 5. `Cargo.toml` — 依存追加

```toml
[dependencies]
hf-hub = "0.4"
reqwest = { version = "0.12", features = ["blocking", "json"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

## 設計上の注意点

### コンテキスト長管理
- エージェントループでは複数ラウンドのトークンが蓄積される（ツール宣言 + ユーザー + ツール呼び出し + ツール結果 + 最終回答）
- `cur_pos` が `n_ctx` に近づいたらエラーを返す（`run` 内でチェック）
- `max_tokens_per_round` はラウンドごとの上限。全体の位置は `cur_pos` で管理

### tool_call 検出方式
- **主方式**: `turn_end_token()` でターン終了を検出 → 蓄積テキスト全体を `parse_tool_calls()` に渡す
- これにより部分一致問題を回避（ターン終了まで完全に生成してからパース）
- `<|tool_call>` 等の特殊トークンはテキスト内に出現するため文字列検索で十分

### トークナイズ時の add_special
- 初回プロンプト: `add_special=false`（BOS はフォーマット文字列内に `<bos>` として含む）
- ツール結果注入: `add_special=false`（BOS 追加してはいけない）

### 特殊トークンのテキスト化
- 現在の `Vocab::token_to_piece` は `special=false` で呼んでおり、`<|tool_call>` 等の特殊トークンが空文字列になる
- Agent 用に `Vocab::token_to_piece_special(token: i32) -> String`（`special=true`）を `lib.rs` に追加
- または既存メソッドに `special` 引数を追加（後方互換性は不要なので引数追加で可）

## 変更しないもの
- `build.rs` — 変更なし
- 既存の `Backend`, `Model`, `Context`, `Batch`, `Sampler` の公開 API — 変更なし
- `Vocab` は `token_to_piece` に `special` 引数を追加する軽微な変更あり

## 実装順序
1. `src/lib.rs`: `Vocab::token_to_piece` に `special` 引数追加 + `pub mod agent;` 追加
2. `src/main.rs`: `token_to_piece` 呼び出しに `special: false` を追加（コンパイル通す）
3. `src/agent.rs` を作成: `ChatFormat` trait + `Gemma4Format` + データ型
4. `src/agent.rs` に `Agent` 構造体 + `run()` メソッドを実装
5. `Cargo.toml` に `reqwest`, `serde`, `serde_json` を追加
6. `src/main.rs` に `--agent` フラグと Agent 呼び出し + `searxng_search` ヘルパー関数を追加

## 検証
1. `cargo build` が成功すること
2. `cargo run -- "テスト"` が従来通り動作すること（既存機能の回帰なし）
3. `cargo run -- --agent "今日の天気は？"` で:
   - LLM が `<|tool_call>call:web_search{...}<tool_call|>` を生成
   - SearXNG (`localhost:8080`) から検索結果を取得
   - LLM が検索結果を踏まえて回答を生成
4. `cargo build --target aarch64-apple-ios --lib` が通ること
   - `reqwest`/`serde` が iOS クロスコンパイルで問題を起こす場合、optional dependency 化を検討
   - `agent.rs` 自体はこれらに依存しないので、lib としての機能は影響なし
5. 注意: E2B (2B) モデルでは tool calling の精度が低い可能性がある。うまく動かない場合はモデルサイズの問題であり、コードのバグとは限らない
