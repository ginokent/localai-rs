# 対話モード + セッション保存/再開

## Context

現在は one-shot（コマンドライン引数で1回質問→回答→終了）のみ。対話的に複数ターンの会話ができるようにし、セッションを保存・再開できるようにする。対話モードでは常にツール（web_search / web_fetch）が有効。

## 設計方針

### CLI 体系の変更

`--agent` フラグを廃止。全モードで常にツール有効（n_ctx=32768）。
引数なしで対話モード（デフォルト）、プロンプト指定で one-shot。

```
localai                                  # 対話モード（デフォルト）
localai --resume <session-id>            # セッション再開
localai "プロンプト"                     # one-shot
localai --model <model.gguf>             # モデル指定 対話モード
localai --model <model.gguf> "プロンプト" # モデル指定 one-shot
```

### セッションファイル

- 保存先: `~/.local/share/localai/sessions/<session-id>.json`
- session-id: タイムスタンプベース（`20260406-143052`）
- ファイル形式: JSON

```json
{
  "id": "20260406-143052",
  "model": "/full/path/to/.local/share/localai/models/.../gemma-4-E4B-it-Q4_K_M.gguf",
  "created_at": "20260406-143052",
  "messages": [
    { "role": "system", "content": "You are a helpful assistant..." },
    { "role": "user", "content": "日本の首都は？" },
    { "role": "model", "content": "東京です。" },
    { "role": "user", "content": "人口は？" },
    { "role": "model", "content": "<|tool_call>call:web_search{...}<tool_call|>" },
    { "role": "tool_response", "content": "<|tool_response>response:...<tool_response|>" },
    { "role": "model", "content": "約1400万人です。" }
  ]
}
```

resume 時は全 messages を再構築してプロンプトとし、prefill してから対話を再開。

### モデルキャッシュの移動

`~/.cache/localai/models/` → `~/.local/share/localai/models/`

## 変更対象ファイル

### 1. `src/agent.rs` — `Agent::run` を対話対応に変更

現在の `run` は1回の質問→回答で完結。対話モードでは:
- 既存の `run` は削除し、`init` + `chat` に分解
- 初回プロンプト（system + tools）の構築を `Agent::init` として分離
- ユーザーメッセージの追加 + 応答生成を `Agent::chat` として分離
- one-shot も `init()` → `chat()` を1回呼ぶ形に修正

**`Message` 型** を `agent.rs` に定義（Session の JSON デシリアライズにも使用）:
```rust
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Message {
    pub role: String,    // "system", "user", "model", "tool_response"
    pub content: String,
}
```

```rust
impl Agent {
    /// 新規セッション: system プロンプト + ツール宣言を構築して prefill
    /// ※ format_prompt のシグネチャから user 引数を削除（system + tools のみ）
    pub fn init(&mut self, system: &str, tools: &[ToolDef]) -> Result<()>;

    /// セッション再開: 保存済み messages + ツール宣言から全履歴を再構築して prefill
    /// tools はコード側で定義された現在のツール一覧（セッション JSON には保存しない）
    pub fn resume(&mut self, messages: &[Message], tools: &[ToolDef]) -> Result<()>;

    /// ユーザーメッセージを追加して、モデル応答を生成（ツールラウンド含む）
    /// 戻り値は全メッセージ（tool_call, tool_response 含む）のリスト
    pub fn chat<E, W>(&mut self, user: &str, tool_executor: E, writer: W, max_rounds: usize)
        -> Result<(String, Vec<Message>)>;
}
```

`chat` の戻り値 `Vec<Message>` にはそのターンで発生した全メッセージを含む:
- `{ role: "model", content: "<|tool_call>..." }` （ツール呼び出しテキスト）
- `{ role: "tool_response", content: "..." }` （ツール結果）
- `{ role: "model", content: "最終回答" }`

これをそのまま `Session::add_messages()` に渡してセッションファイルに保存する。

`ChatFormat` trait に追加:
```rust
/// ユーザーメッセージ単体をフォーマット（対話の途中ターン用）
/// needs_turn_end_prefix: 先頭に停止トークンを含めるか
fn format_user_turn(&self, content: &str, needs_turn_end_prefix: bool) -> String;
/// 保存済み messages + ツール宣言からプロンプト全体を再構築（resume 用）
/// Session はテンプレート形式を知らないので、ChatFormat に変換を委譲する
fn format_messages(&self, messages: &[Message], tools: &[ToolDef]) -> String;
```

**停止トークン補完の管理:**

`format_user_turn` の先頭に停止トークンを含めるかは、直前の状態に依存する:
- init/resume 直後の最初の chat → 不要（prefill が `<turn|>` まで含んでいる）
- 2回目以降の chat → 必要（前回の生成が停止トークンを decode せずに終了している）

→ `Agent` 内部に `needs_turn_end_prefix: bool` フラグを持ち、`init`/`resume` 後は `false`、`generate_until_turn_end` で停止した後は `true` に設定。`chat` 内で `format_user_turn` を呼ぶ際にこのフラグを参照し、必要に応じて停止トークンを先頭に付加する。

Gemma 4 の場合:
- `needs_turn_end_prefix == false`: `"\n<|turn>user\n質問<turn|>\n<|turn>model\n"`
- `needs_turn_end_prefix == true`: `"<turn|>\n<|turn>user\n質問<turn|>\n<|turn>model\n"`

### 2. `src/main.rs` — 対話 REPL の追加

**引数パース変更:**

まず `--model <path>` と `--resume <id>` をオプションとして抽出し、残った位置引数でモードを決定:
```
位置引数なし → 対話モード（デフォルト）
位置引数あり → one-shot（位置引数がプロンプト）
```
オプション:
```
--model <path>   → モデルパス指定（省略時はデフォルトモデルを自動ダウンロード）
--resume <id>    → セッション再開（対話モードのみ。--model は無視し、セッション JSON 内のモデルを使用）
```
`--agent` フラグは廃止。`run_simple` も廃止し、全て `Agent` 経由で実行。

**対話ループ:**
```rust
fn run_chat(model, session_path, resume_id) -> Result<()> {
    let agent = Agent::new(...);

    // resume の場合: セッションファイルから messages を読み込み、全体を prefill
    // 新規の場合: init() で system + tools を prefill

    // セッション ID を表示（--resume 時に必要）
    eprintln!("セッション ID: {}", session.id);

    loop {
        // プロンプト表示
        eprint!("> ");
        // stdin から1行読み取り
        let input = read_line()?;
        if input == "/exit" || input == "/quit" { break; }

        // モデルに送信して応答生成
        let (answer, messages) = agent.chat(&input, tool_executor, stderr, 5)?;

        // セッションファイルに追記保存（user, tool_call, tool_response, model 全て）
        session.add_message("user", &input);
        session.add_messages(&messages);
        session.save()?;

        println!("{answer}");
    }
}
```

**セッション管理:**
- `Session` 構造体: `id`, `model`, `messages`, `file_path`
- `Session::new()` — 新規セッション作成、ID 生成
- `Session::load(id)` — ファイルから読み込み
- `Session::save()` — ファイルに書き出し
- `Session::messages()` — 保存済み messages を返す（resume 時に `ChatFormat::format_messages` に渡す）

**モデルキャッシュパス変更:**
```rust
let cache_dir = PathBuf::from(&home).join(".local/share/localai/models");
```

### 3. `Cargo.toml` — 依存追加なし

セッション ID はタイムスタンプベース（`20260406-143052`）。`std::time::SystemTime` で生成可能なため追加クレート不要。

## 変更しないもの
- `src/lib.rs` — FFI ラッパー変更なし
- `build.rs` — 変更なし
- 既存の one-shot モード — 引き続き動作（セッション保存はしない）

## 検証
1. `cargo build` が成功すること
2. `localai` で対話モードが起動し、複数ターンの会話ができること
3. 対話終了後に `~/.local/share/localai/sessions/<id>.json` が保存されること
4. `localai --resume <id>` で過去のセッションが復元され、会話を続けられること
5. `localai "テスト"` が one-shot（ツール有効）で動作すること
6. モデルが `~/.local/share/localai/models/` にダウンロードされること
