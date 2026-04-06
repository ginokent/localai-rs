# web_fetch ツールの追加

## Context

現在のエージェントは `web_search` ツールのみ対応しており、検索結果のスニペット（タイトル + URL + 短い説明文）しか得られない。LLM が検索結果の URL を見て「このページの本文を読みたい」と判断した場合に使える `web_fetch` ツールを追加する。

## 変更対象ファイル

### 1. `src/main.rs` のみ

`agent.rs` や `lib.rs` は変更不要。Agent/ChatFormat の設計はツールの種類に依存せず、`tool_executor` コールバックでツール名に応じた処理を分岐するだけ。

**変更点:**

**a. ツール定義に `web_fetch` を追加:**
```rust
ToolDef {
    name: "web_fetch",
    description: "Fetch the content of a web page by URL. Returns the page text.",
    parameters: vec![ToolParam {
        name: "url",
        description: "URL of the web page to fetch",
        param_type: "STRING",
        required: true,
    }],
}
```

**b. `tool_executor` コールバック内でツール名を分岐:**
```rust
|tool_call| match tool_call.name.as_str() {
    "web_search" => searxng_search(&tool_call.arguments),
    "web_fetch" => web_fetch(&tool_call.arguments),
    _ => format!("未知のツール: {}", tool_call.name),
}
```

**c. `web_fetch` ヘルパー関数を追加:**
- `tool_call.arguments` (JSON) から `url` フィールドを抽出
- `reqwest::blocking::Client` で取得（User-Agent を設定: `"localai-rs/0.1"`）
- レスポンスボディの読み取り上限: 512 KB（巨大ファイルの fetch 防止）
- HTML をプレーンテキストに変換（HTML タグ除去）
- 先頭 2000 文字で切り詰め（n_ctx=2048 でコンテキストを圧迫しないよう控えめに）

**d. HTML → テキスト変換:**
- `regex` クレートで実装（`<script>`/`<style>` ブロック除去 → タグ除去 → 連続空白正規化）

### 2. `Cargo.toml` — `regex` 追加

```toml
regex = "1"
```

## 変更しないもの
- `src/agent.rs` — ツール種類に依存しない設計のため変更不要
- `src/lib.rs` — 変更不要
- `Cargo.toml` — `regex` のみ追加（reqwest は既に依存済み）

**e. システムプロンプトに `web_fetch` の使い方を補足:**

現在: `"You are a helpful assistant with web search capability. Use the web_search tool when you need current information."`

変更後: `"You are a helpful assistant with web search and web fetch capabilities. Use web_search to find information, and web_fetch to read the full content of a specific URL."`

## 検証
1. `cargo build` が成功すること
2. `cargo run -- --agent "https://www.rust-lang.org/ の内容を教えて"` で:
   - LLM が `web_fetch` で直接 URL を取得
   - ページ本文がモデルに渡され、内容を踏まえた回答が生成される
3. `cargo run -- --agent "Rustの最新ニュースを教えて"` で:
   - LLM が `web_search` → 結果を見て `web_fetch` で URL を取得（E2B モデルでは成功しない可能性あり）
