use std::io::Write;

use crate::{err, Batch, Context, Model, Result, Sampler, Vocab};

// ────────────────────────────────────────────
// データ型
// ────────────────────────────────────────────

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

// ────────────────────────────────────────────
// ChatFormat trait
// ────────────────────────────────────────────

pub trait ChatFormat {
    /// ツール宣言を含む初回プロンプト全体を構築（BOS 含む）
    fn format_prompt(&self, system: &str, user: &str, tools: &[ToolDef]) -> String;

    /// ツール結果注入 + 次の model ターン開始のテキストを構築
    /// 停止トークンは decode されずに停止するため、先頭に含める
    fn format_tool_results(&self, results: &[(String, String)]) -> String;

    /// 生成テキストから全ての tool_call を検出
    fn parse_tool_calls(&self, generated: &str) -> Vec<ToolCall>;

    /// 生成停止すべき全てのトークン ID を返す
    fn stop_tokens(&self) -> Vec<i32>;
}

// ────────────────────────────────────────────
// Gemma4Format
// ────────────────────────────────────────────

pub struct Gemma4Format {
    eos_token: i32,
    tool_response_token: i32,
    eos_s_token: i32,
}

impl Gemma4Format {
    pub fn new(eos_token: i32, tool_response_token: i32, eos_s_token: i32) -> Self {
        Self {
            eos_token,
            tool_response_token,
            eos_s_token,
        }
    }

    /// Gemma 4 独自 dict 形式を JSON に変換
    /// `<|"|>value<|"|>` → `"value"`, unquoted keys → `"key"`
    fn gemma4_dict_to_json(dict_str: &str) -> String {
        // 1. <|"|> → " に置換
        let s = dict_str.replace("<|\"|>", "\"");

        // 2. unquoted key にクオートを追加
        // パターン: `{key:` or `,key:` (key は英数字とアンダースコア)
        // ただし既にクオート済みの key や value 内のコロンは除外
        let mut result = String::with_capacity(s.len() * 2);
        let chars: Vec<char> = s.chars().collect();
        let len = chars.len();
        let mut i = 0;

        while i < len {
            if chars[i] == '"' {
                // クオート文字列をスキップ
                result.push('"');
                i += 1;
                while i < len && chars[i] != '"' {
                    if chars[i] == '\\' && i + 1 < len {
                        result.push(chars[i]);
                        result.push(chars[i + 1]);
                        i += 2;
                    } else {
                        result.push(chars[i]);
                        i += 1;
                    }
                }
                if i < len {
                    result.push('"');
                    i += 1;
                }
            } else if (chars[i] == '{' || chars[i] == ',') && i + 1 < len {
                let delim = chars[i];
                // { or , の後にスペースをスキップして key を探す
                result.push(delim);
                i += 1;
                // スペースをスキップ
                while i < len && chars[i] == ' ' {
                    result.push(' ');
                    i += 1;
                }
                // key: パターンかチェック（key は英数字/アンダースコア、次が :）
                let key_start = i;
                while i < len && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                if i < len && chars[i] == ':' && i > key_start {
                    // unquoted key を発見 → クオート追加
                    result.push('"');
                    for &c in &chars[key_start..i] {
                        result.push(c);
                    }
                    result.push('"');
                    result.push(':');
                    i += 1; // ':' をスキップ
                } else {
                    // key ではなかった → 元に戻す
                    i = key_start;
                }
            } else {
                result.push(chars[i]);
                i += 1;
            }
        }

        result
    }
}

impl ChatFormat for Gemma4Format {
    fn format_prompt(&self, system: &str, user: &str, tools: &[ToolDef]) -> String {
        let mut prompt = String::from("<bos><|turn>system\n");
        prompt.push_str(system);

        for tool in tools {
            prompt.push_str("\n<|tool>declaration:");
            prompt.push_str(&tool.name);
            prompt.push_str("{description:<|\"|>");
            prompt.push_str(&tool.description);
            prompt.push_str("<|\"|>,parameters:{properties:{");

            let mut first = true;
            for param in &tool.parameters {
                if !first {
                    prompt.push(',');
                }
                first = false;
                prompt.push_str(&param.name);
                prompt.push_str(":{description:<|\"|>");
                prompt.push_str(&param.description);
                prompt.push_str("<|\"|>,type:<|\"|>");
                prompt.push_str(&param.param_type);
                prompt.push_str("<|\"|>}");
            }

            prompt.push_str("},required:[");
            let required: Vec<&ToolParam> = tool.parameters.iter().filter(|p| p.required).collect();
            for (i, param) in required.iter().enumerate() {
                if i > 0 {
                    prompt.push(',');
                }
                prompt.push_str("<|\"|>");
                prompt.push_str(&param.name);
                prompt.push_str("<|\"|>");
            }
            prompt.push_str("]}}<tool|>");
        }

        prompt.push_str("\n<turn|>\n<|turn>user\n");
        prompt.push_str(user);
        prompt.push_str("<turn|>\n<|turn>model\n");
        prompt
    }

    fn format_tool_results(&self, results: &[(String, String)]) -> String {
        // 停止トークン <turn|> から始める（decode されずに停止したため）
        let mut s = String::from("<turn|>\n<|turn>user\n");
        for (name, result) in results {
            s.push_str("<|tool_response>response:");
            s.push_str(name);
            s.push_str("{value:<|\"|>");
            s.push_str(result);
            s.push_str("<|\"|>}<tool_response|>");
        }
        s.push_str("<turn|>\n<|turn>model\n");
        s
    }

    fn parse_tool_calls(&self, generated: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut search_from = 0;

        while let Some(start) = generated[search_from..].find("<|tool_call>call:") {
            let abs_start = search_from + start + "<|tool_call>call:".len();
            if let Some(end) = generated[abs_start..].find("<tool_call|>") {
                let abs_end = abs_start + end;
                let call_str = &generated[abs_start..abs_end];

                // 関数名: 最初の `{` まで
                if let Some(brace_pos) = call_str.find('{') {
                    let name = call_str[..brace_pos].to_string();
                    let args_dict = &call_str[brace_pos..];
                    let arguments = Self::gemma4_dict_to_json(args_dict);
                    calls.push(ToolCall { name, arguments });
                }

                search_from = abs_end + "<tool_call|>".len();
            } else {
                break;
            }
        }

        calls
    }

    /// llama.cpp がモデルの GGUF メタデータから EOG (End of Generation) として
    /// 登録するトークン一覧に基づく（モデルロード時のログに出力される）:
    ///   - 106 `<turn|>`          : ターン終了。通常の生成停止
    ///   - 50  `<|tool_response>` : ツール応答開始。モデルが自力で応答を捏造する前に停止し、
    ///                              コード側が実際のツール実行結果を注入するために必要
    ///   - 212 `</s>`             : 文末。会話全体の終了
    fn stop_tokens(&self) -> Vec<i32> {
        vec![self.eos_token, self.tool_response_token, self.eos_s_token]
    }
}

// ────────────────────────────────────────────
// Agent
// ────────────────────────────────────────────

pub struct Agent<'a, F: ChatFormat> {
    _model: &'a Model,
    vocab: Vocab,
    ctx: Context,
    batch: Batch,
    sampler: Sampler,
    format: F,
    cur_pos: i32,
    n_ctx: u32,
    max_tokens_per_round: u32,
}

impl<'a, F: ChatFormat> Agent<'a, F> {
    pub fn new(
        model: &'a Model,
        format: F,
        n_ctx: u32,
        max_tokens_per_round: u32,
        sampler_params: (i32, f32, f32, u32), // (top_k, top_p, temp, seed)
    ) -> Result<Self> {
        let vocab = model.vocab();
        let ctx = Context::new(model, n_ctx)?;
        let batch = Batch::new(n_ctx);
        let (top_k, top_p, temp, seed) = sampler_params;
        let sampler = Sampler::new(top_k, top_p, temp, seed);

        Ok(Self {
            _model: model,
            vocab,
            ctx,
            batch,
            sampler,
            format,
            cur_pos: 0,
            n_ctx,
            max_tokens_per_round,
        })
    }

    /// エージェントループを実行する。
    ///
    /// ## 設計意図
    ///
    /// ローカル LLM はテキスト生成のみ行い、HTTP リクエスト等の外部操作はできない。
    /// ツール呼び出し (tool_call) はモデルが「テキストとして出力する」だけであり、
    /// 実際の API 呼び出しはコード側が行う。
    ///
    /// フロー:
    /// 1. モデルが `<|tool_call>call:web_search{...}<tool_call|>` を生成（テキスト出力のみ）
    /// 2. コード側がそのテキストをパースし、`tool_executor` で実際の API を呼ぶ
    /// 3. API の結果をトークナイズし、KV キャッシュに「注入」(prefill) する
    /// 4. モデルにとっては「最初からプロンプトに含まれていたかのように」見える
    /// 5. モデルが検索結果を踏まえて続きを生成する
    pub fn run<E, W>(
        &mut self,
        system: &str,
        user: &str,
        tools: &[ToolDef],
        mut tool_executor: E,
        mut writer: W,
        max_rounds: usize,
    ) -> Result<String>
    where
        E: FnMut(&ToolCall) -> String,
        W: Write,
    {
        // ── 1. 初回プロンプトを構築・トークナイズ ──
        let prompt = self.format.format_prompt(system, user, tools);
        let tokens = self.vocab.tokenize(&prompt, false)?;

        // ── 2. prefill ──
        self.prefill(&tokens)?;

        // ── 3. エージェントループ ──
        for _round in 0..max_rounds {
            let generated = self.generate_until_turn_end(&mut writer)?;
            let tool_calls = self.format.parse_tool_calls(&generated);

            if tool_calls.is_empty() {
                // ツール呼び出しなし → 最終回答
                return Ok(generated);
            }

            // ── ツール実行 ──
            let results: Vec<(String, String)> = tool_calls
                .iter()
                .map(|tc| {
                    let result = tool_executor(tc);
                    (tc.name.clone(), result)
                })
                .collect();

            // ── ツール結果を KV キャッシュに注入 ──
            // format_tool_results は停止トークンから始まるテキストを返す。
            // 理由: 停止トークンはサンプリング後に break するため decode されず、
            // KV キャッシュに入っていない。注入テキストの先頭に含めて連続性を保つ。
            let response_text = self.format.format_tool_results(&results);
            let response_tokens = self.vocab.tokenize(&response_text, false)?;

            // コンテキスト長チェック
            let new_pos = self.cur_pos + response_tokens.len() as i32;
            if new_pos as u32 >= self.n_ctx {
                return Err(err("コンテキスト長を超過しました"));
            }

            self.prefill(&response_tokens)?;
        }

        // max_rounds に達した
        Err(err(format!(
            "エージェントループが最大ラウンド数 ({max_rounds}) に達しました"
        )))
    }

    /// トークン列を一括で decode し、KV キャッシュに追加する (prefill)。
    ///
    /// 「注入」とはこの操作を指す。ツール結果のテキストをトークナイズして prefill すると、
    /// モデルにとっては「あたかも最初からコンテキストに含まれていたかのように」見える。
    fn prefill(&mut self, tokens: &[i32]) -> Result<()> {
        if self.cur_pos as u32 + tokens.len() as u32 > self.n_ctx {
            return Err(err("コンテキスト長を超過しました"));
        }

        self.batch.clear();
        for (i, &token) in tokens.iter().enumerate() {
            let pos = self.cur_pos + i as i32;
            let is_last = i == tokens.len() - 1;
            self.batch.add(token, pos, is_last)?;
        }

        self.ctx.decode(&self.batch)?;
        self.cur_pos += tokens.len() as i32;
        Ok(())
    }

    /// EOG トークンのいずれかが生成されるまでトークンを生成する。
    ///
    /// llama.cpp はモデルの GGUF メタデータから EOG トークン一覧を読み取り登録する。
    /// 生成ループでは、この EOG トークン全てを停止条件にするのが正しい設計
    /// （llama-server 等の公式実装も同様）。
    /// 特定の1トークンだけを停止条件にすると、モデルが別の EOG トークンを生成した場合に
    /// 停止できず、不要なテキスト（架空のツール応答等）を生成し続けてしまう。
    fn generate_until_turn_end<W: Write>(&mut self, writer: &mut W) -> Result<String> {
        let stop_tokens = self.format.stop_tokens();
        let mut output = String::new();

        for _ in 0..self.max_tokens_per_round {
            let new_token = self.sampler.sample(&self.ctx, self.batch.n_tokens() - 1);

            if stop_tokens.contains(&new_token) {
                break;
            }

            let piece = self.vocab.token_to_piece(new_token, true);
            output.push_str(&piece);

            // ストリーミング出力
            let _ = writer.write_all(piece.as_bytes());
            let _ = writer.flush();

            // 次のトークンを decode
            self.batch.clear();
            self.batch.add(new_token, self.cur_pos, true)?;
            self.ctx.decode(&self.batch)?;
            self.cur_pos += 1;
        }

        Ok(output)
    }
}
