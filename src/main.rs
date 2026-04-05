use std::io::Write;
use std::path::PathBuf;

const DEFAULT_HF_REPO: &str = "unsloth/gemma-4-E2B-it-GGUF";
const DEFAULT_MODEL_FILE: &str = "gemma-4-E2B-it-Q4_K_M.gguf";

fn resolve_default_model() -> String {
    let home = std::env::var("HOME").expect("HOME が設定されていません");
    let cache_dir = PathBuf::from(&home).join(".cache/localai/models");

    eprintln!("デフォルトモデルを準備中: {DEFAULT_MODEL_FILE}");

    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_cache_dir(cache_dir)
        .build()
        .unwrap_or_else(|e| {
            eprintln!("エラー: {e}");
            std::process::exit(1);
        });

    let repo = api.model(DEFAULT_HF_REPO.to_string());
    let path = repo.get(DEFAULT_MODEL_FILE).unwrap_or_else(|e| {
        eprintln!("モデルのダウンロードに失敗: {e}");
        std::process::exit(1);
    });

    path.to_string_lossy().into_owned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let (model_path, user_prompt) = match args.len() {
        2 => (resolve_default_model(), args[1].clone()),
        3 => (args[1].clone(), args[2].clone()),
        _ => {
            eprintln!("使い方: {} <プロンプト>", args[0]);
            eprintln!("        {} <model.gguf> <プロンプト>", args[0]);
            std::process::exit(1);
        }
    };

    let max_tokens: u32 = 512;
    let n_ctx: u32 = 2048;

    // ── 1. バックエンド初期化 ──
    let _backend = localai::Backend::init();

    // ── 2. モデルロード ──
    eprintln!("モデルをロード中: {model_path}");
    let model = localai::Model::load(&model_path, 99).unwrap_or_else(|e| {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    });
    let vocab = model.vocab();

    // ── 3. コンテキスト作成 ──
    let mut ctx = localai::Context::new(&model, n_ctx).unwrap_or_else(|e| {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    });

    // ── 4. プロンプトをトークナイズ ──
    // チャットテンプレート (Gemma 4 形式)
    let prompt = format!(
        "<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n"
    );
    let tokens = vocab.tokenize(&prompt, true).unwrap_or_else(|e| {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    });

    let n_prompt = tokens.len();
    eprintln!("プロンプトトークン数: {n_prompt}");

    if n_prompt as u32 + max_tokens > n_ctx {
        eprintln!("エラー: プロンプトが長すぎます");
        std::process::exit(1);
    }

    // ── 5. バッチにプロンプトを追加してデコード (prefill) ──
    let mut batch = localai::Batch::new(n_ctx);
    for (i, &token) in tokens.iter().enumerate() {
        let is_last = i == n_prompt - 1;
        batch.add(token, i as i32, is_last).unwrap();
    }

    ctx.decode(&batch).unwrap_or_else(|e| {
        eprintln!("エラー: {e}");
        std::process::exit(1);
    });

    // ── 6. サンプラー設定 ──
    let mut sampler = localai::Sampler::new(64, 0.95, 1.0, 42);

    // ── 7. トークン生成ループ ──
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

        let piece = vocab.token_to_piece(new_token);

        output.push_str(&piece);
        if output.contains(eot) {
            break;
        }

        print!("{piece}");
        std::io::stdout().flush().ok();

        // 次のトークンをデコード
        batch.clear();
        batch.add(new_token, cur_pos, true).unwrap();
        ctx.decode(&batch).unwrap_or_else(|e| {
            eprintln!("\nエラー: {e}");
            std::process::exit(1);
        });

        cur_pos += 1;
    }

    println!();
    eprintln!("--- 生成完了 ---");
}
