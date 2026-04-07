/// bindgen が生成した生の FFI バインディング
pub mod ffi {
    #![allow(
        non_upper_case_globals,
        non_camel_case_types,
        non_snake_case,
        dead_code,
        clippy::all
    )]
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

pub mod agent;

use std::ffi::CString;
use std::fmt;

// ────────────────────────────────────────────
// エラー型
// ────────────────────────────────────────────

#[derive(Debug)]
pub struct LlamaError(pub String);

impl fmt::Display for LlamaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LlamaError {}

pub type Result<T> = std::result::Result<T, LlamaError>;

pub(crate) fn err(msg: impl Into<String>) -> LlamaError {
    LlamaError(msg.into())
}

// ────────────────────────────────────────────
// Backend (プロセスに1つ)
// ────────────────────────────────────────────

pub struct Backend {
    _private: (),
}

impl Backend {
    pub fn init() -> Self {
        unsafe { ffi::llama_backend_init() };
        Self { _private: () }
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        unsafe { ffi::llama_backend_free() };
    }
}

// ────────────────────────────────────────────
// Model
// ────────────────────────────────────────────

pub struct Model {
    ptr: *mut ffi::llama_model,
}

// llama_model はスレッド間で共有可能
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    /// GGUF ファイルからモデルをロード
    /// `n_gpu_layers`: GPU にオフロードするレイヤー数 (99 で全レイヤー)
    pub fn load(path: &str, n_gpu_layers: i32) -> Result<Self> {
        let c_path = CString::new(path).map_err(|_| err("無効なパス"))?;
        let mut params = unsafe { ffi::llama_model_default_params() };
        params.n_gpu_layers = n_gpu_layers;

        let ptr = unsafe { ffi::llama_model_load_from_file(c_path.as_ptr(), params) };
        if ptr.is_null() {
            return Err(err(format!("モデルのロードに失敗: {path}")));
        }
        Ok(Self { ptr })
    }

    pub fn vocab(&self) -> Vocab {
        let ptr = unsafe { ffi::llama_model_get_vocab(self.ptr) };
        assert!(!ptr.is_null());
        Vocab { ptr }
    }

    pub(crate) fn as_ptr(&self) -> *mut ffi::llama_model {
        self.ptr
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::llama_model_free(self.ptr) };
    }
}

// ────────────────────────────────────────────
// Vocab (Model が所有、参照のみ)
// ────────────────────────────────────────────

#[derive(Clone, Copy)]
pub struct Vocab {
    ptr: *const ffi::llama_vocab,
}

unsafe impl Send for Vocab {}
unsafe impl Sync for Vocab {}

impl Vocab {
    pub fn bos(&self) -> i32 {
        unsafe { ffi::llama_vocab_bos(self.ptr) }
    }

    pub fn eos(&self) -> i32 {
        unsafe { ffi::llama_vocab_eos(self.ptr) }
    }

    /// トークンが EOG (End of Generation) かどうかを判定。
    /// llama.cpp がモデルの GGUF メタデータから読み取った EOG トークン一覧に基づく。
    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { ffi::llama_vocab_is_eog(self.ptr, token) }
    }

    /// テキストをトークン列に変換
    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>> {
        let c_text = CString::new(text).map_err(|_| err("テキストに null バイトが含まれています"))?;
        let text_len = text.len() as i32;

        // 1回目: 必要なトークン数を取得 (負の値が返る)
        let n = unsafe {
            ffi::llama_tokenize(
                self.ptr,
                c_text.as_ptr(),
                text_len,
                std::ptr::null_mut(),
                0,
                add_special,
                true, // parse_special: 特殊トークンを解釈
            )
        };

        let n_tokens = (-n) as usize;
        if n_tokens == 0 {
            return Ok(vec![]);
        }

        let mut tokens = vec![0i32; n_tokens + 1]; // 余裕を持って確保

        // 2回目: 実際にトークナイズ
        let actual = unsafe {
            ffi::llama_tokenize(
                self.ptr,
                c_text.as_ptr(),
                text_len,
                tokens.as_mut_ptr(),
                tokens.len() as i32,
                add_special,
                true,
            )
        };

        if actual < 0 {
            return Err(err("トークナイズに失敗"));
        }

        tokens.truncate(actual as usize);
        Ok(tokens)
    }

    /// トークンを文字列に変換
    /// `special`: true にすると `<|tool_call>` 等の特殊トークンもテキスト化する
    pub fn token_to_piece(&self, token: i32, special: bool) -> String {
        let mut buf = vec![0u8; 128];
        let n = unsafe {
            ffi::llama_token_to_piece(
                self.ptr,
                token,
                buf.as_mut_ptr() as *mut i8,
                buf.len() as i32,
                0,
                special,
            )
        };

        if n < 0 {
            // バッファが足りない場合、再試行
            let needed = (-n) as usize;
            buf.resize(needed + 1, 0);
            let n2 = unsafe {
                ffi::llama_token_to_piece(
                    self.ptr,
                    token,
                    buf.as_mut_ptr() as *mut i8,
                    buf.len() as i32,
                    0,
                    special,
                )
            };
            if n2 > 0 {
                buf.truncate(n2 as usize);
            } else {
                return String::new();
            }
        } else {
            buf.truncate(n as usize);
        }

        String::from_utf8_lossy(&buf).into_owned()
    }
}

// ────────────────────────────────────────────
// Context
// ────────────────────────────────────────────

pub struct Context {
    ptr: *mut ffi::llama_context,
}

unsafe impl Send for Context {}

impl Context {
    /// モデルからコンテキストを作成
    /// `n_ctx`: コンテキスト長 (トークン数)
    pub fn new(model: &Model, n_ctx: u32) -> Result<Self> {
        let mut params = unsafe { ffi::llama_context_default_params() };
        params.n_ctx = n_ctx;
        params.n_batch = n_ctx;

        let ptr = unsafe { ffi::llama_init_from_model(model.as_ptr(), params) };
        if ptr.is_null() {
            return Err(err("コンテキストの作成に失敗"));
        }
        Ok(Self { ptr })
    }

    /// バッチをデコード (推論実行)
    pub fn decode(&mut self, batch: &Batch) -> Result<()> {
        // llama_decode は llama_batch を値渡しで受け取る
        let ret = unsafe { ffi::llama_decode(self.ptr, batch.raw()) };
        if ret != 0 {
            return Err(err(format!("デコードに失敗 (code: {ret})")));
        }
        Ok(())
    }

    pub(crate) fn as_ptr(&self) -> *mut ffi::llama_context {
        self.ptr
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ffi::llama_free(self.ptr) };
    }
}

// ────────────────────────────────────────────
// Batch
// ────────────────────────────────────────────

pub struct Batch {
    inner: ffi::llama_batch,
    capacity: usize,
}

impl Batch {
    pub fn new(capacity: u32) -> Self {
        let inner = unsafe { ffi::llama_batch_init(capacity as i32, 0, 1) };
        Self {
            inner,
            capacity: capacity as usize,
        }
    }

    /// バッチをクリア
    pub fn clear(&mut self) {
        self.inner.n_tokens = 0;
    }

    /// トークンをバッチに追加
    /// `logits`: このトークンの次のトークンの確率を計算するか
    pub fn add(&mut self, token: i32, pos: i32, logits: bool) -> Result<()> {
        let i = self.inner.n_tokens as usize;
        if i >= self.capacity {
            return Err(err("バッチが満杯です"));
        }

        unsafe {
            *self.inner.token.add(i) = token;
            *self.inner.pos.add(i) = pos;
            *self.inner.n_seq_id.add(i) = 1;
            *(*self.inner.seq_id.add(i)).add(0) = 0;
            *self.inner.logits.add(i) = logits as i8;
        }

        self.inner.n_tokens += 1;
        Ok(())
    }

    pub fn n_tokens(&self) -> i32 {
        self.inner.n_tokens
    }

    /// llama_decode に渡すための生の値を返す
    fn raw(&self) -> ffi::llama_batch {
        // llama_batch は POD 型なので bitwise copy で安全
        unsafe { std::ptr::read(&self.inner) }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        unsafe { ffi::llama_batch_free(self.inner) };
    }
}

// ────────────────────────────────────────────
// Sampler
// ────────────────────────────────────────────

pub struct Sampler {
    ptr: *mut ffi::llama_sampler,
}

impl Sampler {
    /// サンプラーチェインを構築
    /// デフォルト: top_k=64, top_p=0.95, temp=1.0
    pub fn new(top_k: i32, top_p: f32, temp: f32, seed: u32) -> Self {
        unsafe {
            let params = ffi::llama_sampler_chain_default_params();
            let chain = ffi::llama_sampler_chain_init(params);

            ffi::llama_sampler_chain_add(chain, ffi::llama_sampler_init_top_k(top_k));
            ffi::llama_sampler_chain_add(chain, ffi::llama_sampler_init_top_p(top_p, 1));
            ffi::llama_sampler_chain_add(chain, ffi::llama_sampler_init_temp(temp));
            ffi::llama_sampler_chain_add(chain, ffi::llama_sampler_init_dist(seed));

            Self { ptr: chain }
        }
    }

    /// 次のトークンをサンプリング
    /// `idx`: バッチ内のどのトークン位置からサンプリングするか (通常は最後 = n_tokens - 1)
    pub fn sample(&mut self, ctx: &Context, idx: i32) -> i32 {
        unsafe { ffi::llama_sampler_sample(self.ptr, ctx.as_ptr(), idx) }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { ffi::llama_sampler_free(self.ptr) };
    }
}
