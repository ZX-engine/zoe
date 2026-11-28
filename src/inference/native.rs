//! Safe Rust wrapper around the pinned llama.cpp C API.
//!
//! All `unsafe` in this module is confined to calls into the C shim. The shim
//! owns the native model/context and returns only flat values and byte buffers.

use super::backend::{
    BackendStatus, ChatMessage, GenerationParams, GenerationResult, InferenceBackend,
};
use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::Once;

#[repr(C)]
struct ZoeLlama {
    _private: [u8; 0],
}

extern "C" {
    fn zoe_llama_backend_init();
    fn zoe_llama_load(
        path: *const c_char,
        n_ctx: c_int,
        n_threads: c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> *mut ZoeLlama;
    fn zoe_llama_free(handle: *mut ZoeLlama);
    fn zoe_llama_info(
        handle: *mut ZoeLlama,
        n_params: *mut u64,
        n_ctx_train: *mut c_int,
        n_embd: *mut c_int,
        n_layer: *mut c_int,
        n_head: *mut c_int,
        n_head_kv: *mut c_int,
        desc: *mut c_char,
        desc_len: c_int,
        arch: *mut c_char,
        arch_len: c_int,
    ) -> c_int;
    fn zoe_llama_n_ctx(handle: *mut ZoeLlama) -> c_int;
    fn zoe_llama_sizes(handle: *mut ZoeLlama, model_size: *mut u64, state_size: *mut u64) -> c_int;
    fn zoe_llama_format_chat_multi(
        handle: *mut ZoeLlama,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n_msg: c_int,
        out: *mut c_char,
        out_len: c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
    fn zoe_llama_generate(
        handle: *mut ZoeLlama,
        prompt: *const c_char,
        max_tokens: c_int,
        temperature: f32,
        top_k: c_int,
        top_p: f32,
        seed: u32,
        out: *mut c_char,
        out_len: c_int,
        out_written: *mut c_int,
        prompt_tokens: *mut c_int,
        generated_tokens: *mut c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
    fn zoe_llama_generate_cancelable(
        handle: *mut ZoeLlama,
        prompt: *const c_char,
        max_tokens: c_int,
        temperature: f32,
        top_k: c_int,
        top_p: f32,
        seed: u32,
        cancel: *const c_int,
        out: *mut c_char,
        out_len: c_int,
        out_written: *mut c_int,
        prompt_tokens: *mut c_int,
        generated_tokens: *mut c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
}

static BACKEND_INIT: Once = Once::new();

#[derive(Debug, Clone, Default)]
pub struct NativeModelInfo {
    pub parameter_count: u64,
    pub context_length_train: i32,
    pub embedding_length: i32,
    pub layer_count: i32,
    pub head_count: i32,
    pub head_count_kv: i32,
    pub description: String,
    pub architecture: String,
    /// Configured context length requested at load time.
    pub context_length: u32,
    /// Bytes llama.cpp reports for the mapped model (`llama_model_size`).
    pub model_size_bytes: u64,
    /// Bytes llama.cpp reports for the context state (`llama_state_get_size`).
    pub state_size_bytes: u64,
}

pub struct NativeLlama {
    handle: *mut ZoeLlama,
}

// The native handle is only accessed through `NativeInferenceBackend`, which
// serializes calls with a mutex. Moving the handle between threads is safe.
unsafe impl Send for NativeLlama {}

impl NativeLlama {
    pub fn load(path: &str, n_ctx: u32, n_threads: u32) -> Result<(Self, NativeModelInfo)> {
        BACKEND_INIT.call_once(|| {
            // SAFETY: llama_backend_init is documented as call-once and only
            // touches process-global backend state.
            unsafe { zoe_llama_backend_init() };
        });

        let c_path = CString::new(path)
            .map_err(|_| ZoeError::Validation("model path contains a NUL byte".into()))?;
        let n_ctx = n_ctx.max(128).min(i32::MAX as u32) as c_int;
        let n_threads = n_threads.max(1).min(i32::MAX as u32) as c_int;
        let mut err = [0i8; 512];
        // SAFETY: all pointers are valid for the duration of the call. The
        // shim copies at most `err.len()` bytes into `err`.
        let handle = unsafe {
            zoe_llama_load(
                c_path.as_ptr(),
                n_ctx,
                n_threads,
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if handle.is_null() {
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }

        let mut info = NativeModelInfo::default();
        let mut desc = [0i8; 256];
        let mut arch = [0i8; 64];
        let mut n_params = 0u64;
        let mut n_ctx_train = 0i32;
        let mut n_embd = 0i32;
        let mut n_layer = 0i32;
        let mut n_head = 0i32;
        let mut n_head_kv = 0i32;
        // SAFETY: handle is non-null and owned by this wrapper; every output
        // pointer refers to a local stack buffer with the declared length.
        let rc = unsafe {
            zoe_llama_info(
                handle,
                &mut n_params,
                &mut n_ctx_train,
                &mut n_embd,
                &mut n_layer,
                &mut n_head,
                &mut n_head_kv,
                desc.as_mut_ptr(),
                desc.len() as c_int,
                arch.as_mut_ptr(),
                arch.len() as c_int,
            )
        };
        if rc != 0 {
            // SAFETY: handle was returned by zoe_llama_load and is not used again.
            unsafe { zoe_llama_free(handle) };
            return Err(ZoeError::InferenceUnavailable(
                "native model metadata query failed".into(),
            ));
        }
        info.parameter_count = n_params;
        info.context_length_train = n_ctx_train;
        info.embedding_length = n_embd;
        info.layer_count = n_layer;
        info.head_count = n_head;
        info.head_count_kv = n_head_kv;
        info.description = c_buffer_to_string(&desc);
        info.architecture = c_buffer_to_string(&arch);
        info.context_length = n_ctx as u32;

        let mut model_size = 0u64;
        let mut state_size = 0u64;
        // SAFETY: handle is valid and both output pointers refer to live locals.
        let sizes_rc = unsafe { zoe_llama_sizes(handle, &mut model_size, &mut state_size) };
        if sizes_rc == 0 {
            info.model_size_bytes = model_size;
            info.state_size_bytes = state_size;
        }

        Ok((Self { handle }, info))
    }

    pub fn n_ctx(&self) -> u32 {
        // SAFETY: handle is valid for the lifetime of `self`.
        unsafe { zoe_llama_n_ctx(self.handle).max(0) as u32 }
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        if messages.is_empty() {
            return Err(ZoeError::Validation(
                "chat request contains no messages".into(),
            ));
        }

        // Every role/content must be NUL-free because the shim receives C
        // strings. Reject rather than truncate so the rendered prompt always
        // matches what the caller sent.
        let mut roles = Vec::with_capacity(messages.len());
        let mut contents = Vec::with_capacity(messages.len());
        for message in messages {
            roles.push(
                CString::new(message.role.as_str())
                    .map_err(|_| ZoeError::Validation("chat role contains a NUL byte".into()))?,
            );
            contents
                .push(CString::new(message.content.as_str()).map_err(|_| {
                    ZoeError::Validation("chat content contains a NUL byte".into())
                })?);
        }
        let role_ptrs: Vec<*const c_char> = roles.iter().map(|role| role.as_ptr()).collect();
        let content_ptrs: Vec<*const c_char> =
            contents.iter().map(|content| content.as_ptr()).collect();

        // The template can add control tokens around every turn, so budget
        // more than the raw transcript and fail closed if it still overflows.
        let transcript_bytes: usize = messages
            .iter()
            .map(|message| message.content.len() + message.role.len() + 32)
            .sum();
        let capacity = transcript_bytes
            .saturating_mul(2)
            .saturating_add(4096)
            .clamp(4096, 8 * 1024 * 1024);
        let mut out = vec![0i8; capacity];
        let mut err = [0i8; 512];
        // SAFETY: all pointer arrays and buffers are valid for the duration of
        // the call; the shim writes at most `out.len()` bytes and NUL
        // terminates on success.
        let n = unsafe {
            zoe_llama_format_chat_multi(
                self.handle,
                role_ptrs.as_ptr(),
                content_ptrs.as_ptr(),
                messages.len() as c_int,
                out.as_mut_ptr(),
                out.len() as c_int,
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if n < 0 {
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }
        let n = (n as usize).min(out.len());
        Ok(c_bytes_to_string(&out[..n]))
    }

    pub fn generate(&self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        self.generate_with_cancel(prompt, params, None)
    }

    /// Generate a completion, optionally observing a cooperative cancellation
    /// flag. The flag is owned by the caller; this method only reads it.
    pub fn generate_with_cancel(
        &self,
        prompt: &str,
        params: &GenerationParams,
        cancel: Option<&std::sync::atomic::AtomicI32>,
    ) -> Result<GenerationResult> {
        let c_prompt = CString::new(prompt)
            .map_err(|_| ZoeError::Validation("prompt contains a NUL byte".into()))?;
        let max_tokens = params.max_tokens.max(1).min(i32::MAX as usize) as c_int;
        let capacity = (max_tokens as usize)
            .saturating_mul(256)
            .saturating_add(1)
            .clamp(1024, 4 * 1024 * 1024);
        let mut out = vec![0i8; capacity];
        let mut err = [0i8; 512];
        let mut written = 0i32;
        let mut prompt_tokens = 0i32;
        let mut generated_tokens = 0i32;

        // SAFETY: the handle is valid and serialized by the caller. Every
        // output pointer refers to a live local variable. `cancel` points to a
        // live AtomicI32 that the C loop reads atomically-compatible ints from.
        let rc = unsafe {
            match cancel {
                Some(flag) => zoe_llama_generate_cancelable(
                    self.handle,
                    c_prompt.as_ptr(),
                    max_tokens,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    params.seed,
                    flag.as_ptr(),
                    out.as_mut_ptr(),
                    out.len() as c_int,
                    &mut written,
                    &mut prompt_tokens,
                    &mut generated_tokens,
                    err.as_mut_ptr(),
                    err.len() as c_int,
                ),
                None => zoe_llama_generate(
                    self.handle,
                    c_prompt.as_ptr(),
                    max_tokens,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    params.seed,
                    out.as_mut_ptr(),
                    out.len() as c_int,
                    &mut written,
                    &mut prompt_tokens,
                    &mut generated_tokens,
                    err.as_mut_ptr(),
                    err.len() as c_int,
                ),
            }
        };
        if rc < 0 {
            let message = c_error(&err);
            return Err(if rc == -10 {
                ZoeError::Cancelled(message)
            } else {
                ZoeError::InferenceUnavailable(message)
            });
        }

        let written = (written.max(0) as usize).min(out.len());
        let text = c_bytes_to_string(&out[..written]);
        let finish_reason = if rc == 1 || generated_tokens >= max_tokens {
            "length".to_string()
        } else {
            "stop".to_string()
        };

        Ok(GenerationResult {
            text,
            prompt_tokens: prompt_tokens.max(0) as usize,
            generated_tokens: generated_tokens.max(0) as usize,
            finish_reason,
        })
    }
}

impl Drop for NativeLlama {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle is owned by this wrapper and freed exactly once.
            unsafe { zoe_llama_free(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn c_error(buf: &[c_char]) -> String {
    let msg = c_buffer_to_string(buf);
    if msg.is_empty() {
        "native llama.cpp operation failed".into()
    } else {
        msg
    }
}

fn c_buffer_to_string(buf: &[c_char]) -> String {
    // SAFETY: the shim NUL-terminates every buffer it writes. `buf` is a valid
    // slice and `CStr::from_ptr` stops at the first NUL.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn c_bytes_to_string(bytes: &[c_char]) -> String {
    let raw: Vec<u8> = bytes.iter().map(|b| *b as u8).collect();
    String::from_utf8_lossy(&raw).into_owned()
}

pub struct NativeInferenceBackend {
    // The native context is stateful and not thread-safe. A mutex makes the
    // backend `Sync` without claiming that `NativeLlama` itself is safe to
    // share, which it is not.
    model: Option<std::sync::Mutex<NativeLlama>>,
    info: Option<NativeModelInfo>,
    status: BackendStatus,
}

impl NativeInferenceBackend {
    pub fn new() -> Self {
        Self {
            model: None,
            info: None,
            status: BackendStatus::Unloaded,
        }
    }

    pub fn info(&self) -> Option<&NativeModelInfo> {
        self.info.as_ref()
    }

    fn unload_inner(&mut self) {
        self.model = None;
        self.info = None;
        self.status = BackendStatus::Unloaded;
    }
}

impl Default for NativeInferenceBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for NativeInferenceBackend {
    fn name(&self) -> &str {
        "native_llama_cpp"
    }

    fn status(&self) -> BackendStatus {
        self.status.clone()
    }

    fn load_model(&mut self, map: &ModelExecutionMap) -> Result<()> {
        // Release any previously loaded model before mapping a new one. This
        // guarantees the process never holds two complete model instances at
        // once (the 6 GB development machine cannot afford the transient peak).
        self.unload_inner();

        if map.storage_shards.len() != 1 {
            self.status =
                BackendStatus::Error("native backend currently requires a single-file GGUF".into());
            return Err(ZoeError::InferenceUnavailable(
                "native backend currently requires a single-file GGUF".into(),
            ));
        }
        let path = &map.storage_shards[0].path;
        if !std::path::Path::new(path).is_file() {
            self.status = BackendStatus::Error(format!("model file not found: {path}"));
            return Err(ZoeError::ModelNotFound(path.clone()));
        }

        let n_ctx = map.context_length.clamp(128, 32768) as u32;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8) as u32;

        match NativeLlama::load(path, n_ctx, n_threads) {
            Ok((model, info)) => {
                if !info.architecture.is_empty()
                    && !info.architecture.eq_ignore_ascii_case(&map.architecture)
                {
                    let message = format!(
                        "native architecture '{}' does not match execution map '{}'",
                        info.architecture, map.architecture
                    );
                    self.status = BackendStatus::Error(message.clone());
                    return Err(ZoeError::Validation(message));
                }
                self.model = Some(std::sync::Mutex::new(model));
                self.info = Some(info);
                self.status = BackendStatus::Ready;
                Ok(())
            }
            Err(error) => {
                self.status = BackendStatus::Error(error.to_string());
                Err(error)
            }
        }
    }

    fn forward_step(&mut self, _token: u32) -> Result<Vec<f32>> {
        Err(ZoeError::InferenceUnavailable(
            "the native backend exposes generation, not single-token logits".into(),
        ))
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let model = self.model.as_ref().ok_or_else(|| {
            ZoeError::InferenceUnavailable("no model is loaded in the native backend".into())
        })?;
        let model = model
            .lock()
            .map_err(|_| ZoeError::Validation("native model mutex poisoned".into()))?;
        model.format_chat(messages)
    }

    fn generate(&mut self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        let model = self.model.as_ref().ok_or_else(|| {
            ZoeError::InferenceUnavailable("no model is loaded in the native backend".into())
        })?;
        let model = model
            .lock()
            .map_err(|_| ZoeError::Validation("native model mutex poisoned".into()))?;
        match model.generate(prompt, params) {
            Ok(result) => Ok(result),
            Err(error) => {
                self.status = BackendStatus::Error(error.to_string());
                Err(error)
            }
        }
    }

    fn generate_with_cancel(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        cancel: &std::sync::atomic::AtomicI32,
    ) -> Result<GenerationResult> {
        let model = self.model.as_ref().ok_or_else(|| {
            ZoeError::InferenceUnavailable("no model is loaded in the native backend".into())
        })?;
        let model = model
            .lock()
            .map_err(|_| ZoeError::Validation("native model mutex poisoned".into()))?;
        match model.generate_with_cancel(prompt, params, Some(cancel)) {
            Ok(result) => Ok(result),
            Err(error) => {
                // A cancelled request is an ordinary request-level outcome,
                // not a persistent backend failure. Keep the model Ready.
                if !matches!(error, ZoeError::Cancelled(_)) {
                    self.status = BackendStatus::Error(error.to_string());
                }
                Err(error)
            }
        }
    }

    fn loaded_model_metrics(&self) -> Option<super::backend::LoadedModelMetrics> {
        let info = self.info.as_ref()?;
        self.model.as_ref()?;
        Some(super::backend::LoadedModelMetrics {
            parameter_count: info.parameter_count,
            model_size_bytes: info.model_size_bytes,
            state_size_bytes: info.state_size_bytes,
            context_length: info.context_length,
        })
    }

    fn execution_mode(&self) -> Option<super::backend::ExecutionMode> {
        if self.model.is_some() {
            Some(super::backend::ExecutionMode::NativeMmap)
        } else {
            None
        }
    }

    fn execution_note(&self) -> Option<String> {
        let info = self.info.as_ref()?;
        self.model.as_ref()?;
        Some(format!(
            "llama.cpp mmap with use_mmap=true; context {}; KV {:.1} MiB (llama.cpp owned); \
             ZOE weight-streaming buffers are not used",
            info.context_length,
            info.state_size_bytes as f64 / (1024.0 * 1024.0)
        ))
    }

    fn unload(&mut self) -> Result<()> {
        self.unload_inner();
        Ok(())
    }
}

impl Drop for NativeInferenceBackend {
    fn drop(&mut self) {
        self.unload_inner();
    }
}

/// Keeps the native backend symbols referenced even when the fallback backend
/// is selected at runtime, so the linker still verifies the integration.
pub fn native_backend_compiled() -> bool {
    true
}
