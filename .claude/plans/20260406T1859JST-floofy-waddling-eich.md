# エージェントループの設計意図をコードコメントとして明記

## Context

エージェントループの「ツール呼び出し → 結果注入 → 生成再開」の仕組みが、コードだけでは理解しにくい。後から見返して技術的背景を理解できるよう、`src/agent.rs` と `src/main.rs` にコメントを追加する。

## 変更対象ファイル

### 1. `src/agent.rs`

以下の箇所にコメントを追加:

**`Agent::run` メソッド冒頭** — エージェントループ全体の設計意図:
- ローカル LLM はテキスト生成のみ行い、HTTP リクエスト等の外部操作はできない
- tool_call はモデルが「テキストとして出力する」だけ
- コード側が tool_call を検出 → `tool_executor` で実際の API 呼び出し → 結果をトークンとして KV キャッシュに注入
- モデルにとっては「最初からプロンプトに含まれていたかのように」見える

**`generate_until_turn_end` の stop_tokens** — なぜ全 EOG トークンを停止条件にするのか:
- llama.cpp はモデルの GGUF メタデータから EOG トークン一覧を読み取り登録する
- 生成ループでは、この EOG トークン全てを停止条件にするのが正しい設計（llama-server 等の公式実装も同様）
- 特定の1トークンだけを停止条件にすると、モデルが別の EOG トークンを生成した場合に停止できず、不要なテキストを生成し続ける

**`prefill` メソッド** — 「注入」の意味:
- トークン列を KV キャッシュに追加する操作
- ツール結果のテキストをトークナイズし、prefill で KV キャッシュに入れることで、モデルにとって「あたかも最初からコンテキストに含まれていたかのように」見せる

**`format_tool_results` の呼び出し箇所** — なぜ `<turn|>` から始めるのか:
- 停止トークンは生成はされるがサンプリング後に break するため、decode (KV キャッシュへの追加) はされない
- そのため注入テキストの先頭に停止トークン `<turn|>` を含め、KV キャッシュの連続性を保つ

### 2. `src/main.rs`

**`run_agent` の `tool_executor` クロージャ** — ツール実行の流れ:
- モデルが出力した tool_call テキストから引数 JSON を抽出し、ここで実際の API 呼び出しを行う
- SearXNG / web_fetch の結果は文字列として返し、agent.rs 側で Gemma 4 形式に整形してモデルに注入される

### 3. EOG トークンの漏れ修正

現在 `stop_tokens()` に `</s>` (token 212) が含まれていない。llama.cpp が EOG として登録している3トークン全てを停止条件にする。

**`Gemma4Format`:**
- コンストラクタ: `Gemma4Format::new(eos_token: i32, tool_response_token: i32, eos_s_token: i32)`
- `stop_tokens()` → `vec![self.eos_token, self.tool_response_token, self.eos_s_token]`
- `stop_tokens()` にコメントを付与:
  ```rust
  /// llama.cpp がモデルの GGUF メタデータから EOG (End of Generation) として
  /// 登録するトークン一覧に基づく（モデルロード時のログに出力される）:
  ///   - 106 `<turn|>`          : ターン終了。通常の生成停止
  ///   - 50  `<|tool_response>` : ツール応答開始。モデルが自力で応答を捏造する前に停止し、
  ///                              コード側が実際のツール実行結果を注入するために必要
  ///   - 212 `</s>`             : 文末。会話全体の終了
  ```

**`main.rs`:**
```rust
// EOG トークン ID は llama.cpp がモデルの GGUF メタデータから読み取る値
// (モデルロード時に "EOG token" として stderr に出力される)
let format = localai::agent::Gemma4Format::new(vocab.eos(), 50, 212);
```

## 変更しないもの
- 上記以外のロジック・動作は変更しない

## 検証
1. `cargo build` が成功すること
2. `cargo run -- --agent "テスト"` で EOG 修正（`</s>` 追加）が正しく動作すること
