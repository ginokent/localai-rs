use std::io::Write;
use std::path::PathBuf;

use localai::agent::{Gemma4Format, Message, ToolDef, ToolParam};

const DEFAULT_MODEL_SPEC: &str = "unsloth/gemma-4-E4B-it-GGUF:gemma-4-E4B-it-Q4_K_M.gguf";

const N_CTX: u32 = 32768;
const MAX_TOKENS_PER_ROUND: u32 = 512;
const MAX_TOOL_ROUNDS: usize = 5;
const SAMPLER_PARAMS: (i32, f32, f32, u32) = (64, 0.95, 1.0, 42);

const SYSTEM_PROMPT: &str = "You are a helpful assistant with web search and web fetch capabilities. Use web_search to find information, and web_fetch to read the full content of a specific URL.";

type BoxError = Box<dyn std::error::Error>;

fn main() {
    if let Err(e) = run() {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), BoxError> {
    let args: Vec<String> = std::env::args().collect();

    // オプション解析
    let mut model_path: Option<String> = None;
    let mut resume_id: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = Some(args.get(i).ok_or("--model にパスが必要です")?.clone());
            }
            "--resume" => {
                i += 1;
                resume_id = Some(
                    args.get(i)
                        .ok_or("--resume にセッション ID が必要です")?
                        .clone(),
                );
            }
            _ => {
                positional.push(args[i].clone());
            }
        }
        i += 1;
    }

    // モデルパス解決
    let model_spec = if let Some(id) = &resume_id {
        // resume 時はセッション JSON からモデルパスを取得
        let session = Session::load(id)?;
        session.model.clone()
    } else {
        model_path.unwrap_or_else(|| DEFAULT_MODEL_SPEC.to_string())
    };

    let model_path = resolve_model(&model_spec)?;

    // バックエンド初期化 + モデルロード
    let _backend = localai::Backend::init();
    eprintln!("モデルをロード中: {model_path}");
    let model = localai::Model::load(&model_path, 99)?;

    if positional.is_empty() {
        // 対話モード
        run_chat(&model, &model_path, resume_id.as_deref())?;
    } else {
        // one-shot モード
        let prompt = positional.join(" ");
        run_oneshot(&model, &prompt)?;
    }

    Ok(())
}

// ────────────────────────────────────────────
// 対話モード
// ────────────────────────────────────────────

fn run_chat(
    model: &localai::Model,
    model_path: &str,
    resume_id: Option<&str>,
) -> Result<(), BoxError> {
    let vocab = model.vocab();
    // EOG トークン ID は llama.cpp がモデルの GGUF メタデータから読み取る値
    // (モデルロード時に "EOG token" として stderr に出力される)
    let format = Gemma4Format::new(vocab.eos(), 50, 212);
    let tools = build_tools();

    let mut agent =
        localai::agent::Agent::new(model, format, N_CTX, MAX_TOKENS_PER_ROUND, SAMPLER_PARAMS)?;

    let mut session = if let Some(id) = resume_id {
        let session = Session::load(id)?;
        eprintln!("セッション再開: {id}");
        agent.resume(session.messages(), &tools)?;
        session
    } else {
        let mut session = Session::new(model_path);
        eprintln!("セッション ID: {}", session.id);
        // system メッセージを保存
        session.add_message("system", SYSTEM_PROMPT);
        agent.init(SYSTEM_PROMPT, &tools)?;
        session
    };

    loop {
        eprint!("> ");
        std::io::stderr().flush()?;

        let mut input = String::new();
        if std::io::stdin().read_line(&mut input)? == 0 {
            break; // EOF
        }
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            break;
        }

        session.add_message("user", input);

        let stderr = std::io::stderr();
        // ツール実行コールバック:
        // モデルが出力した tool_call テキストから引数 JSON を抽出し、ここで実際の API 呼び出しを行う。
        // 結果は文字列として返し、agent.rs 側でモデル固有の形式に整形してモデルに注入される。
        let (answer, messages) =
            agent.chat(input, tool_executor, stderr.lock(), MAX_TOOL_ROUNDS)?;

        session.add_messages(&messages);
        session.save()?;

        eprintln!(); // ストリーミング出力後の改行
        println!("{answer}");
    }

    eprintln!("セッション保存済み: {}", session.id);
    Ok(())
}

// ────────────────────────────────────────────
// one-shot モード
// ────────────────────────────────────────────

fn run_oneshot(model: &localai::Model, prompt: &str) -> Result<(), BoxError> {
    let vocab = model.vocab();
    let format = Gemma4Format::new(vocab.eos(), 50, 212);
    let tools = build_tools();

    let mut agent =
        localai::agent::Agent::new(model, format, N_CTX, MAX_TOKENS_PER_ROUND, SAMPLER_PARAMS)?;

    agent.init(SYSTEM_PROMPT, &tools)?;

    let stderr = std::io::stderr();
    let (answer, _messages) =
        agent.chat(prompt, tool_executor, stderr.lock(), MAX_TOOL_ROUNDS)?;

    println!("\n{answer}");
    Ok(())
}

// ────────────────────────────────────────────
// ツール定義 + 実行
// ────────────────────────────────────────────

fn build_tools() -> Vec<ToolDef> {
    vec![
        ToolDef {
            name: "web_search".to_string(),
            description: "Search the web for information. Returns titles, URLs, and snippets."
                .to_string(),
            parameters: vec![ToolParam {
                name: "query".to_string(),
                description: "Search query".to_string(),
                param_type: "STRING".to_string(),
                required: true,
            }],
        },
        ToolDef {
            name: "web_fetch".to_string(),
            description: "Fetch the content of a web page by URL. Returns the page text."
                .to_string(),
            parameters: vec![ToolParam {
                name: "url".to_string(),
                description: "URL of the web page to fetch".to_string(),
                param_type: "STRING".to_string(),
                required: true,
            }],
        },
    ]
}

fn tool_executor(tool_call: &localai::agent::ToolCall) -> String {
    match tool_call.name.as_str() {
        "web_search" => searxng_search(&tool_call.arguments),
        "web_fetch" => web_fetch(&tool_call.arguments),
        _ => format!("未知のツール: {}", tool_call.name),
    }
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

    let body = if body.len() > 512 * 1024 {
        body[..512 * 1024].to_string()
    } else {
        body
    };

    let text = html_to_text(&body);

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

fn format_size(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    const MB: f64 = 1_048_576.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else {
        format!("{bytes} B")
    }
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

fn resolve_model(spec: &str) -> Result<String, BoxError> {
    // 1. ローカルファイルとして存在するか
    if std::path::Path::new(spec).exists() {
        return Ok(spec.to_string());
    }

    // 2. repo:file 形式なら HuggingFace からダウンロード
    if let Some((repo, file)) = spec.split_once(':') {
        if repo.contains('/') {
            eprintln!("モデルを準備中: {repo} / {file}");
            let home = std::env::var("HOME")?;
            let cache_dir = PathBuf::from(&home).join(".local/share/localai/models");
            let api = hf_hub::api::sync::ApiBuilder::new()
                .with_cache_dir(cache_dir)
                .build()?;
            let path = api.model(repo.to_string()).get(file)?;
            return Ok(path.to_string_lossy().into_owned());
        }
    }

    // 3. repo のみ（/ を含むが : を含まない）→ .gguf ファイル一覧を表示して終了
    if spec.contains('/') && !spec.contains(':') {
        let home = std::env::var("HOME")?;
        let cache_dir = PathBuf::from(&home).join(".local/share/localai/models");
        let api = hf_hub::api::sync::ApiBuilder::new()
            .with_cache_dir(cache_dir)
            .build()?;
        let repo = api.model(spec.to_string());

        // info_request + blobs=true でファイルサイズを含む JSON を取得
        // (repo.info() の Siblings 構造体には size フィールドがないため)
        let response = repo.info_request().query("blobs", "true").call()?;
        let json: serde_json::Value = response.into_json()?;

        let gguf_files: Vec<(&str, u64)> = json
            .get("siblings")
            .and_then(|s| s.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| {
                        let name = s.get("rfilename")?.as_str()?;
                        if name.ends_with(".gguf") {
                            let size = s.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                            Some((name, size))
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        if gguf_files.is_empty() {
            return Err(format!("{spec} に .gguf ファイルが見つかりません").into());
        }

        // ファイル一覧は stdout（パイプで使えるように）
        println!("{spec} 内の .gguf ファイル:\n");
        for (name, size) in &gguf_files {
            println!("  {:60} {:>8}", name, format_size(*size));
        }
        // ヒントは stderr
        eprintln!("\n使用例:");
        eprintln!(
            "  localai --model {spec}:{}",
            gguf_files[0].0
        );
        std::process::exit(0);
    }

    // 4. どちらでもない
    Err(format!(
        "モデルが見つかりません: {spec}\n\
         ローカルファイルパスまたは repo:file 形式で指定してください\n\
         例: --model unsloth/gemma-4-27B-it-GGUF:gemma-4-27B-it-Q4_K_M.gguf"
    )
    .into())
}

// ────────────────────────────────────────────
// セッション管理
// ────────────────────────────────────────────

#[derive(serde::Serialize, serde::Deserialize)]
struct SessionData {
    id: String,
    model: String,
    created_at: String,
    messages: Vec<Message>,
}

struct Session {
    id: String,
    model: String,
    messages: Vec<Message>,
    file_path: PathBuf,
}

impl Session {
    fn sessions_dir() -> Result<PathBuf, BoxError> {
        let home = std::env::var("HOME")?;
        let dir = PathBuf::from(&home).join(".local/share/localai/sessions");
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn generate_id() -> String {
        use std::time::SystemTime;
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap();
        let secs = now.as_secs();
        // UTC タイムスタンプを YYYYMMDD-HHMMSS に変換
        let s = secs;
        let days = s / 86400;
        let time_of_day = s % 86400;
        let hours = time_of_day / 3600;
        let minutes = (time_of_day % 3600) / 60;
        let seconds = time_of_day % 60;

        // 簡易的な日付計算（うるう年考慮）
        let (year, month, day) = days_to_ymd(days);
        format!(
            "{year:04}{month:02}{day:02}-{hours:02}{minutes:02}{seconds:02}"
        )
    }

    fn new(model_path: &str) -> Self {
        let id = Self::generate_id();
        let file_path = Self::sessions_dir()
            .unwrap()
            .join(format!("{id}.json"));
        Self {
            id,
            model: model_path.to_string(),
            messages: Vec::new(),
            file_path,
        }
    }

    fn load(id: &str) -> Result<Self, BoxError> {
        let file_path = Self::sessions_dir()?.join(format!("{id}.json"));
        let content = std::fs::read_to_string(&file_path)?;
        let data: SessionData = serde_json::from_str(&content)?;
        Ok(Self {
            id: data.id,
            model: data.model,
            messages: data.messages,
            file_path,
        })
    }

    fn save(&self) -> Result<(), BoxError> {
        let data = SessionData {
            id: self.id.clone(),
            model: self.model.clone(),
            created_at: self.id.clone(), // ID がタイムスタンプなので同じ
            messages: self.messages.clone(),
        };
        let json = serde_json::to_string_pretty(&data)?;
        std::fs::write(&self.file_path, json)?;
        Ok(())
    }

    fn add_message(&mut self, role: &str, content: &str) {
        self.messages.push(Message {
            role: role.to_string(),
            content: content.to_string(),
        });
    }

    fn add_messages(&mut self, messages: &[Message]) {
        self.messages.extend(messages.iter().cloned());
    }

    fn messages(&self) -> &[Message] {
        &self.messages
    }
}

/// Unix epoch からの日数を年月日に変換（うるう年考慮）
fn days_to_ymd(total_days: u64) -> (u64, u64, u64) {
    let mut days = total_days;
    let mut year = 1970;

    loop {
        let days_in_year = if is_leap_year(year) { 366 } else { 365 };
        if days < days_in_year {
            break;
        }
        days -= days_in_year;
        year += 1;
    }

    let month_days = if is_leap_year(year) {
        [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    } else {
        [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    };

    let mut month = 0;
    for (m, &d) in month_days.iter().enumerate() {
        if days < d {
            month = m as u64 + 1;
            break;
        }
        days -= d;
    }

    (year, month, days + 1)
}

fn is_leap_year(year: u64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}
