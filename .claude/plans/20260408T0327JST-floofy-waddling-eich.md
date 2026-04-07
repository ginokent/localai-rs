# 31B モデルで `<unused50>` が無限生成される問題の調査

## Context

31B モデル使用時に `<unused50>` が大量に生成され停止しない。stop_tokens にトークン 50 が含まれているのに停止しないことから、実際に生成されているトークン ID が 50 ではない可能性がある。

## 調査方針

### 1. `generate_until_turn_end` にデバッグログを追加

生成された各トークンの ID とテキストを stderr に出力:

```rust
let piece = self.vocab.token_to_piece(new_token, true);
eprintln!("[DEBUG] token_id={new_token} piece={piece:?}");
```

これにより:
- 実際のトークン ID が何か
- `<unused50>` に対応するトークン ID が 50 なのか別の ID なのか
- stop_tokens (106, 50, 212) と一致するか

を確認する。

### 2. 予想される原因と対策

**可能性 A**: トークン ID が 50 ではない別の ID
→ 正しい ID を特定して stop_tokens に追加

**可能性 B**: `<|tool_response>` のトークン ID がモデルによって異なる
→ ハードコードではなく、Vocab から動的に取得すべき

**可能性 C**: モデルがツール宣言を理解せず、意味不明なトークンを繰り返している
→ 31B モデルのチャットテンプレートが E4B と異なる可能性

## 変更対象

`src/agent.rs` の `generate_until_turn_end` にデバッグログを一時追加（調査後に削除）

## 検証

`cargo run --release -- --model unsloth/gemma-4-31B-it-GGUF:gemma-4-31B-it-Q4_K_M.gguf "テスト"` を実行し、デバッグログからトークン ID を確認
