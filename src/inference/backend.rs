use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::streaming_stats::StreamingTelemetry;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendStatus {
    Unloaded,
    Ready,
    Busy,
    Error(String),
    Unavailable(String),
}

/// One chat turn in OpenAI wire format.
///
/// `role` is kept as a string rather than an enum so an unknown role from a
/// client is rejected explicitly instead of silently coerced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub seed: u32,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            seed: 0x5EED_1234,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub finish_reason: String,
}

/// Native measurements reported by the loaded backend.
///
/// These values come from the backend itself (for llama.cpp:
/// `llama_model_n_params`, `llama_model_size`, `llama_state_get_size`) and are
/// only present while a model is loaded. They are never synthesized from the
/// execution map.
/// Backend implementation selected when a model is loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendMode {
    /// llama.cpp owns the GGUF and exposes it through its usual mmap mapping.
    NativeMmap,
    /// ZOE reads weights into bounded buffers and executes the layers itself.
    Streaming,
    /// Use the native backend. Kept explicit so the Phase 3 path remains the
    /// default.
    Auto,
}

impl BackendMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NativeMmap => "native_mmap",
            Self::Streaming => "streaming",
            Self::Auto => "auto",
        }
    }

    /// Parse the exact wire names accepted by the API and settings file.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "native_mmap" | "native" | "mmap" => Some(Self::NativeMmap),
            "streaming" | "zoe_managed_streaming" => Some(Self::Streaming),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

/// Actual execution path of the currently loaded model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    NativeMmap,
    ZoeManagedStreaming,
    Unavailable,
}

impl ExecutionMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::NativeMmap => "Native mmap",
            Self::ZoeManagedStreaming => "ZOE-managed streaming",
            Self::Unavailable => "Unavailable",
        }
    }
}

/// True when the pinned llama.cpp libraries were linked at build time (see build.rs).
pub const NATIVE_BACKEND_COMPILED: bool = cfg!(zoe_native_available);
/// Smallest accepted weight budget (1 MiB).
///
/// The streaming loader applies the stricter model-specific checks (largest
/// group must fit, budget must be below the total weight size). This lower
/// bound only rejects values that cannot describe any real cache.
pub const MIN_STREAMING_BUDGET_BYTES: u64 = 1024 * 1024;
/// Largest accepted weight/KV budget (64 GiB).
pub const MAX_STREAMING_BUDGET_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Smallest context window accepted by either backend.
pub const MIN_BACKEND_CONTEXT_LENGTH: u32 = 128;
/// Largest context window accepted by either backend.
pub const MAX_BACKEND_CONTEXT_LENGTH: u32 = 32_768;
/// Largest accepted worker-thread count.
pub const MAX_BACKEND_THREADS: u32 = 256;

/// Mutable backend settings applied at the next model load.
///
/// These values are not read by an already loaded model: changing them
/// requires an unload/reload so the reported mode and memory budgets always
/// describe the process that is actually running.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BackendRuntimeConfig {
    pub mode: BackendMode,
    pub context_length: Option<u32>,
    pub resident_budget_bytes: u64,
    pub kv_budget_bytes: u64,
    pub pin_output_head: bool,
    /// When streaming is requested explicitly and cannot load, allow the
    /// native mmap backend to take over. The fallback reason is always
    /// reported with the active mode; it is never silent.
    pub allow_fallback: bool,
    pub threads: Option<u32>,
}

impl Default for BackendRuntimeConfig {
    fn default() -> Self {
        Self {
            mode: BackendMode::Auto,
            context_length: None,
            resident_budget_bytes: 256 * 1024 * 1024,
            kv_budget_bytes: 128 * 1024 * 1024,
            pin_output_head: true,
            allow_fallback: false,
            threads: None,
        }
    }
}

impl BackendRuntimeConfig {
    /// Validate settings that are independent of any particular model.
    ///
    /// Model-specific limits (largest group, total weight size, KV capacity)
    /// are enforced by the streaming loader, which has the real GGUF open.
    pub fn validate(&self) -> Result<()> {
        if !(MIN_STREAMING_BUDGET_BYTES..=MAX_STREAMING_BUDGET_BYTES)
            .contains(&self.resident_budget_bytes)
        {
            return Err(ZoeError::Validation(format!(
                "resident budget {} bytes is outside the supported range {MIN_STREAMING_BUDGET_BYTES}..={MAX_STREAMING_BUDGET_BYTES}",
                self.resident_budget_bytes
            )));
        }
        if !(MIN_STREAMING_BUDGET_BYTES..=MAX_STREAMING_BUDGET_BYTES)
            .contains(&self.kv_budget_bytes)
        {
            return Err(ZoeError::Validation(format!(
                "KV budget {} bytes is outside the supported range {MIN_STREAMING_BUDGET_BYTES}..={MAX_STREAMING_BUDGET_BYTES}",
                self.kv_budget_bytes
            )));
        }
        if let Some(context) = self.context_length {
            if !(MIN_BACKEND_CONTEXT_LENGTH..=MAX_BACKEND_CONTEXT_LENGTH).contains(&context) {
                return Err(ZoeError::Validation(format!(
                    "context length {context} is outside the supported range \
                     {MIN_BACKEND_CONTEXT_LENGTH}..={MAX_BACKEND_CONTEXT_LENGTH}"
                )));
            }
        }
        if let Some(threads) = self.threads {
            if threads == 0 || threads > MAX_BACKEND_THREADS {
                return Err(ZoeError::Validation(format!(
                    "thread count {threads} is outside the supported range 1..={MAX_BACKEND_THREADS}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedModelMetrics {
    pub parameter_count: u64,
    pub model_size_bytes: u64,
    pub state_size_bytes: u64,
    pub context_length: u32,
}

pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &str;
    fn status(&self) -> BackendStatus;
    fn load_model(&mut self, map: &ModelExecutionMap) -> Result<()>;
    fn forward_step(&mut self, token: u32) -> Result<Vec<f32>>;
    /// Render a message list into a single prompt string.
    ///
    /// The default is a plain role-labelled transcript; a real backend
    /// overrides this with the model's own chat template.
    fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let mut out = String::new();
        for message in messages {
            out.push_str(&message.role);
            out.push_str(": ");
            out.push_str(&message.content);
            out.push('\n');
        }
        Ok(out)
    }
    fn generate(&mut self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        let _ = (prompt, params);
        Err(ZoeError::InferenceUnavailable(
            "this backend does not implement text generation".into(),
        ))
    }
    /// Generate while observing a cooperative cancellation flag.
    ///
    /// Backends that cannot interrupt a generation safely ignore the flag and
    /// fall back to the ordinary `generate` implementation.
    fn generate_with_cancel(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        cancel: &std::sync::atomic::AtomicI32,
    ) -> Result<GenerationResult> {
        let _ = cancel;
        self.generate(prompt, params)
    }
    fn loaded_model_metrics(&self) -> Option<LoadedModelMetrics> {
        None
    }
    /// Actual execution path while a model is loaded.
    fn execution_mode(&self) -> Option<ExecutionMode> {
        None
    }
    /// Human-readable detail about the active path (for example a fallback
    /// reason or the effective streaming context).
    fn execution_note(&self) -> Option<String> {
        None
    }
    /// Live counters for the streaming executor, if it is active.
    fn streaming_telemetry(&self) -> Option<Arc<StreamingTelemetry>> {
        None
    }
    /// Apply settings that take effect at the next load.
    fn set_runtime_config(&mut self, _config: BackendRuntimeConfig) -> Result<()> {
        Err(ZoeError::InferenceUnavailable(
            "this backend does not accept runtime configuration".into(),
        ))
    }
    fn runtime_config(&self) -> Option<BackendRuntimeConfig> {
        None
    }
    fn unload(&mut self) -> Result<()>;
}
