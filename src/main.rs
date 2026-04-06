use std::io::Write;
use std::path::PathBuf;

//const DEFAULT_HF_REPO: &str = "unsloth/gemma-4-E2B-it-GGUF";
//const DEFAULT_MODEL_FILE: &str = "gemma-4-E2B-it-Q4_K_M.gguf";
const DEFAULT_HF_REPO: &str = "unsloth/gemma-4-E4B-it-GGUF";
const DEFAULT_MODEL_FILE: &str = "gemma-4-E4B-it-Q4_K_M.gguf";

type BoxError = Box<dyn std::error::Error>;

fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), BoxError> {
    let args: Vec<String> = std::env::args().collect();

    // --agent モードの検出
    let agent_mode = args.get(1).map_or(false, |a| a == "--agent");

    let (model_path, user_prompt) = if agent_mode {
        match args.len() {
            3 => (resolve_default_model()?, args[2].clone()),
            4 => (args[2].clone(), args[3].clone()),
            _ => {
                eprintln!("使い方: {} --agent <プロンプト>", args[0]);
                eprintln!("        {} --agent <model.gguf> <プロンプト>", args[0]);
                return Err("引数が不正です".into());
            }
        }
    } else {
        match args.len() {
            2 => (resolve_default_model()?, args[1].clone()),
            3 => (args[1].clone(), args[2].clone()),
            _ => {
                eprintln!("使い方: {} <プロンプト>", args[0]);
                eprintln!("        {} <model.gguf> <プロンプト>", args[0]);
                eprintln!("        {} --agent <プロンプト>", args[0]);
                return Err("引数が不正です".into());
            }
        }
    };

    // ── バックエンド初期化 ──
    let _backend = localai::Backend::init();

    // ── モデルロード ──
    eprintln!("モデルをロード中: {model_path}");
    let model = localai::Model::load(&model_path, 99)?;

    if agent_mode {
        let n_ctx: u32 = 32768;
        run_agent(&model, &user_prompt, n_ctx)?;
    } else {
        let n_ctx: u32 = 2048;
        run_simple(&model, &user_prompt, n_ctx)?;
    }

    Ok(())
}

fn resolve_default_model() -> Result<String, BoxError> {
    let home = std::env::var("HOME")?;
    let cache_dir = PathBuf::from(&home).join(".cache/localai/models");

    eprintln!("デフォルトモデルを準備中: {DEFAULT_MODEL_FILE}");

    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_cache_dir(cache_dir)
        .build()?;

    let repo = api.model(DEFAULT_HF_REPO.to_string());
    let path = repo.get(DEFAULT_MODEL_FILE)?;

    Ok(path.to_string_lossy().into_owned())
}

fn searxng_search(arguments_json: &str) -> String {
    let base_url =
        std::env::var("SEARXNG_URL").unwrap_or_else(|_| "http://localhost:8080".to_string());

    let query = match serde_json::from_str::<serde_json::Value>(arguments_json) {
        Ok(v) => v
            .get("query")
            .and_then(|q| q.as_str())
            .unwrap_or("")
            .to_string(),
        Err(_) => arguments_json.to_string(),
    };

    if query.is_empty() {
        return "検索クエリが空です".to_string();
    }

    eprintln!("[SearXNG] 検索中: {query}");

    let url = format!("{base_url}/search?q={}&format=json", urlencoded(&query));

    let resp = match reqwest::blocking::get(&url) {
        Ok(r) => r,
        Err(e) => return format!("検索リクエストに失敗: {e}"),
    };

    let json: serde_json::Value = match resp.json() {
        Ok(j) => j,
        Err(e) => return format!("検索レスポンスのパースに失敗: {e}"),
    };

    let results = match json.get("results").and_then(|r| r.as_array()) {
        Some(r) => r,
        None => return "検索結果が空です".to_string(),
    };

    let mut output = String::new();
    for (i, result) in results.iter().take(5).enumerate() {
        let title = result.get("title").and_then(|t| t.as_str()).unwrap_or("");
        let url = result.get("url").and_then(|u| u.as_str()).unwrap_or("");
        let content = result
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("");
        output.push_str(&format!(
            "{}. {}\n   URL: {}\n   {}\n\n",
            i + 1,
            title,
            url,
            content
        ));
    }

    if output.is_empty() {
        "検索結果が空です".to_string()
    } else {
        output
    }
}

fn web_fetch(arguments_json: &str) -> String {
    let url = match serde_json::from_str::<serde_json::Value>(arguments_json) {
        Ok(v) => v
            .get("url")
            .and_then(|u| u.as_str())
            .unwrap_or("")
            .to_string(),
        Err(_) => arguments_json.to_string(),
    };

    if url.is_empty() {
        return "URL が空です".to_string();
    }

    eprintln!("[web_fetch] 取得中: {url}");

    let client = reqwest::blocking::Client::builder()
        .user_agent("localai-rs/0.1")
        .build()
        .unwrap_or_else(|e| {
            eprintln!("HTTP クライアントの作成に失敗: {e}");
            reqwest::blocking::Client::new()
        });

    let resp = match client.get(&url).send() {
        Ok(r) => r,
        Err(e) => return format!("リクエストに失敗: {e}"),
    };

    let body = match resp.text() {
        Ok(t) => t,
        Err(e) => return format!("レスポンスの読み取りに失敗: {e}"),
    };

    // 512 KB 上限
    let body = if body.len() > 512 * 1024 {
        body[..512 * 1024].to_string()
    } else {
        body
    };

    let text = html_to_text(&body);

    // 先頭 2000 文字で切り詰め
    if text.chars().count() > 2000 {
        text.chars().take(2000).collect::<String>() + "..."
    } else {
        text
    }
}

fn html_to_text(html: &str) -> String {
    use regex::Regex;

    let re_script = Regex::new(r"(?is)<script[^>]*>.*?</script>").unwrap();
    let s = re_script.replace_all(html, "");
    let re_style = Regex::new(r"(?is)<style[^>]*>.*?</style>").unwrap();
    let s = re_style.replace_all(&s, "");

    let re_tags = Regex::new(r"<[^>]+>").unwrap();
    let s = re_tags.replace_all(&s, " ");

    let s = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");

    let re_spaces = Regex::new(r"\s+").unwrap();
    let s = re_spaces.replace_all(&s, " ");

    s.trim().to_string()
}

fn urlencoded(s: &str) -> String {
    let mut result = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                result.push(b as char);
            }
            b' ' => result.push('+'),
            _ => {
                result.push('%');
                result.push_str(&format!("{b:02X}"));
            }
        }
    }
    result
}

fn run_agent(model: &localai::Model, user_prompt: &str, n_ctx: u32) -> Result<(), BoxError> {
    let vocab = model.vocab();
    // EOG トークン ID は llama.cpp がモデルの GGUF メタデータから読み取る値
    // (モデルロード時に "EOG token" として stderr に出力される)
    let format = localai::agent::Gemma4Format::new(vocab.eos(), 50, 212);

    let tools = vec![
        localai::agent::ToolDef {
            name: "web_search".to_string(),
            description: "Search the web for information. Returns titles, URLs, and snippets."
                .to_string(),
            parameters: vec![localai::agent::ToolParam {
                name: "query".to_string(),
                description: "Search query".to_string(),
                param_type: "STRING".to_string(),
                required: true,
            }],
        },
        localai::agent::ToolDef {
            name: "web_fetch".to_string(),
            description: "Fetch the content of a web page by URL. Returns the page text."
                .to_string(),
            parameters: vec![localai::agent::ToolParam {
                name: "url".to_string(),
                description: "URL of the web page to fetch".to_string(),
                param_type: "STRING".to_string(),
                required: true,
            }],
        },
    ];

    let mut agent =
        localai::agent::Agent::new(model, format, n_ctx, 512, (64, 0.95, 1.0, 42))?;

    let stderr = std::io::stderr();
    let result = agent.run(
        "You are a helpful assistant with web search and web fetch capabilities. Use web_search to find information, and web_fetch to read the full content of a specific URL.",
        user_prompt,
        &tools,
        // ツール実行コールバック:
        // モデルが出力した tool_call テキストから引数 JSON を抽出し、ここで実際の API 呼び出しを行う。
        // 結果は文字列として返し、agent.rs 側で Gemma 4 形式に整形してモデルに注入される。
        |tool_call| match tool_call.name.as_str() {
            "web_search" => searxng_search(&tool_call.arguments),
            "web_fetch" => web_fetch(&tool_call.arguments),
            _ => format!("未知のツール: {}", tool_call.name),
        },
        stderr.lock(),
        5,
    )?;

    println!("\n{result}");
    eprintln!("--- 生成完了 ---");
    Ok(())
}

fn run_simple(model: &localai::Model, user_prompt: &str, n_ctx: u32) -> Result<(), BoxError> {
    let vocab = model.vocab();
    let max_tokens: u32 = 512;

    let mut ctx = localai::Context::new(model, n_ctx)?;

    let prompt = format!("<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n");
    let tokens = vocab.tokenize(&prompt, true)?;

    let n_prompt = tokens.len();
    eprintln!("プロンプトトークン数: {n_prompt}");

    if n_prompt as u32 + max_tokens > n_ctx {
        return Err("プロンプトが長すぎます".into());
    }

    let mut batch = localai::Batch::new(n_ctx);
    for (i, &token) in tokens.iter().enumerate() {
        let is_last = i == n_prompt - 1;
        batch.add(token, i as i32, is_last)?;
    }

    ctx.decode(&batch)?;

    let mut sampler = localai::Sampler::new(64, 0.95, 1.0, 42);

    let eos = vocab.eos();
    let eot = "<turn|>";
    let mut output = String::new();
    let mut cur_pos = n_prompt as i32;

    eprintln!("--- 生成開始 ---");

    for _ in 0..max_tokens {
        let new_token = sampler.sample(&ctx, batch.n_tokens() - 1);

        if new_token == eos {
            break;
        }

        let piece = vocab.token_to_piece(new_token, false);

        output.push_str(&piece);
        if output.contains(eot) {
            break;
        }

        print!("{piece}");
        std::io::stdout().flush().ok();

        batch.clear();
        batch.add(new_token, cur_pos, true)?;
        ctx.decode(&batch)?;

        cur_pos += 1;
    }

    println!();
    eprintln!("--- 生成完了 ---");
    Ok(())
}
