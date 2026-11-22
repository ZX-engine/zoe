use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;
use serde::{Deserialize, Serialize};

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
    fn unload(&mut self) -> Result<()>;
}
