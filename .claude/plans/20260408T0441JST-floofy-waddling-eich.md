# EOG トークン ID のハードコードを廃止し、llama.cpp API から動的取得

## Context

EOG トークン ID (106, 50, 212) をハードコードしていたが、31B モデルではトークン ID が異なり（ID 63 が `<unused50>` として無限生成）停止しなかった。llama.cpp の `llama_vocab_is_eog()` API を使って動的に EOG トークンを判定する。

## 変更対象ファイル

### 1. `src/lib.rs` — `Vocab::is_eog` メソッド追加

```rust
impl Vocab {
    /// トークンが EOG (End of Generation) かどうかを判定
    /// llama.cpp がモデルの GGUF メタデータから読み取った EOG トークン一覧に基づく
    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { ffi::llama_vocab_is_eog(self.ptr, token) }
    }
}
```

### 2. `src/agent.rs` — `ChatFormat` trait から `stop_tokens` を削除

`generate_until_turn_end` で `stop_tokens` リストを使う代わりに、`Vocab::is_eog` を直接呼ぶ。

変更前:
```rust
let stop_tokens = self.format.stop_tokens();
if stop_tokens.contains(&new_token) { break; }
```

変更後:
```rust
if self.vocab.is_eog(new_token) { break; }
```

`ChatFormat` trait から `stop_tokens()` メソッドを削除。`Gemma4Format` からも `eos_token`, `tool_response_token`, `eos_s_token` フィールドを削除。コンストラクタは `Gemma4Format::new()` （引数なし）に簡素化。

### 3. `src/main.rs` — `Gemma4Format::new` の呼び出しを簡素化

変更前:
```rust
let format = Gemma4Format::new(vocab.eos(), 50, 212);
```

変更後:
```rust
let format = Gemma4Format::new();
```

### 4. コメント更新

`generate_until_turn_end` のコメントを `is_eog` ベースに更新:
```rust
/// EOG トークンが生成されるまでトークンを生成する。
///
/// llama.cpp の `llama_vocab_is_eog()` を使い、モデルの GGUF メタデータに
/// 登録された全 EOG トークンを動的に判定する。
/// これにより、モデルごとにトークン ID が異なっても正しく停止できる。
/// （EOG トークン一覧はモデルロード時に "EOG token" として stderr に出力される）
```

## 変更しないもの
- `build.rs` — `llama_vocab_is_eog` は既に allowlist (`llama_.*`) でカバーされており、bindgen で自動生成される

## 検証
1. `cargo build` が成功すること
2. E4B モデルで従来通り動作すること
3. 31B モデルで `<unused50>` の無限生成が停止し、正常に動作すること
