//! Backend selector for the two implemented execution paths.
//!
//! `Auto` and `NativeMmap` keep the Phase 3 llama.cpp path. `Streaming`
//! selects the ZOE-managed executor. If an explicit streaming load fails and
//! fallback is enabled, the selector loads the native path and records the
//! reason; the reported mode is always the mode that actually ran.

use super::backend::{
    BackendMode, BackendRuntimeConfig, BackendStatus, ChatMessage, ExecutionMode, GenerationParams,
    GenerationResult, InferenceBackend, LoadedModelMetrics,
};
use super::native::NativeInferenceBackend;
use super::streaming::{StreamingConfig, StreamingInferenceBackend};
use super::streaming_stats::StreamingTelemetry;
use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;
use std::sync::atomic::AtomicI32;
use std::sync::Arc;

pub struct SelectingBackend {
    config: BackendRuntimeConfig,
    native: NativeInferenceBackend,
    streaming: Option<StreamingInferenceBackend>,
    active: Option<ExecutionMode>,
    fallback_reason: Option<String>,
    last_error: Option<String>,
}

impl SelectingBackend {
    pub fn new() -> Self {
        Self {
            config: BackendRuntimeConfig::default(),
            native: NativeInferenceBackend::new(),
            streaming: None,
            active: None,
            fallback_reason: None,
            last_error: None,
        }
    }

    fn streaming_config(&self) -> StreamingConfig {
        StreamingConfig {
            resident_budget_bytes: self.config.resident_budget_bytes,
            kv_budget_bytes: self.config.kv_budget_bytes,
            pin_output_head: self.config.pin_output_head,
            threads: self.config.threads,
            context_length: self.config.context_length,
        }
    }

    fn unload_inner(&mut self) {
        let _ = self.native.unload();
        self.streaming = None;
        self.active = None;
        self.fallback_reason = None;
        self.last_error = None;
    }

    fn load_native(&mut self, map: &ModelExecutionMap) -> Result<()> {
        match self.native.load_model(map) {
            Ok(()) => {
                self.active = Some(ExecutionMode::NativeMmap);
                Ok(())
            }
            Err(error) => {
                self.last_error = Some(error.to_string());
                self.active = None;
                Err(error)
            }
        }
    }

    fn active_ref(&self) -> Result<&dyn InferenceBackend> {
        match self.active {
            Some(ExecutionMode::NativeMmap) => Ok(&self.native),
            Some(ExecutionMode::ZoeManagedStreaming) => self
                .streaming
                .as_ref()
                .map(|backend| backend as &dyn InferenceBackend)
                .ok_or_else(|| {
                    ZoeError::InferenceUnavailable(
                        "streaming mode is active without a loaded streaming backend".into(),
                    )
                }),
            _ => Err(ZoeError::InferenceUnavailable("no model is loaded".into())),
        }
    }

    fn active_mut(&mut self) -> Result<&mut dyn InferenceBackend> {
        match self.active {
            Some(ExecutionMode::NativeMmap) => Ok(&mut self.native),
            Some(ExecutionMode::ZoeManagedStreaming) => self
                .streaming
                .as_mut()
                .map(|backend| backend as &mut dyn InferenceBackend)
                .ok_or_else(|| {
                    ZoeError::InferenceUnavailable(
                        "streaming mode is active without a loaded streaming backend".into(),
                    )
                }),
            _ => Err(ZoeError::InferenceUnavailable("no model is loaded".into())),
        }
    }
}

impl Default for SelectingBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for SelectingBackend {
    fn name(&self) -> &str {
        "native_llama_cpp"
    }

    fn status(&self) -> BackendStatus {
        match self.active {
            Some(ExecutionMode::NativeMmap) => self.native.status(),
            Some(ExecutionMode::ZoeManagedStreaming) => self
                .streaming
                .as_ref()
                .map(|backend| backend.status())
                .unwrap_or_else(|| {
                    BackendStatus::Error("streaming mode is active without a loaded backend".into())
                }),
            _ => match &self.last_error {
                Some(message) => BackendStatus::Error(message.clone()),
                None => BackendStatus::Unloaded,
            },
        }
    }

    fn load_model(&mut self, map: &ModelExecutionMap) -> Result<()> {
        self.unload_inner();
        if self.config.mode == BackendMode::Streaming {
            let mut streaming = StreamingInferenceBackend::new(self.streaming_config());
            match streaming.load_model(map) {
                Ok(()) => {
                    self.streaming = Some(streaming);
                    self.active = Some(ExecutionMode::ZoeManagedStreaming);
                    return Ok(());
                }
                Err(stream_error) => {
                    if !self.config.allow_fallback {
                        self.last_error = Some(stream_error.to_string());
                        return Err(stream_error);
                    }
                    // The reason is retained and reported with the active
                    // mode; the fallback is never silent.
                    self.fallback_reason = Some(stream_error.to_string());
                    return self.load_native(map);
                }
            }
        }
        self.load_native(map)
    }

    fn forward_step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.active_mut()?.forward_step(token)
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        self.active_ref()?.format_chat(messages)
    }

    fn generate(&mut self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        self.active_mut()?.generate(prompt, params)
    }

    fn generate_with_cancel(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        cancel: &AtomicI32,
    ) -> Result<GenerationResult> {
        self.active_mut()?
            .generate_with_cancel(prompt, params, cancel)
    }

    fn loaded_model_metrics(&self) -> Option<LoadedModelMetrics> {
        match self.active {
            Some(ExecutionMode::NativeMmap) => self.native.loaded_model_metrics(),
            Some(ExecutionMode::ZoeManagedStreaming) => self
                .streaming
                .as_ref()
                .and_then(|backend| backend.loaded_model_metrics()),
            _ => None,
        }
    }

    fn execution_mode(&self) -> Option<ExecutionMode> {
        self.active
    }

    fn execution_note(&self) -> Option<String> {
        let active_note = match self.active {
            Some(ExecutionMode::NativeMmap) => Some(
                "llama.cpp owns and mmaps the GGUF; ZOE streaming buffers are not used".to_string(),
            ),
            Some(ExecutionMode::ZoeManagedStreaming) => self
                .streaming
                .as_ref()
                .and_then(|backend| backend.execution_note()),
            _ => None,
        };
        match (&self.fallback_reason, active_note) {
            (Some(reason), Some(note)) => Some(format!(
                "{note}; streaming load failed and fell back to native mmap: {reason}"
            )),
            (Some(reason), None) => Some(format!(
                "streaming load failed and fell back to native mmap: {reason}"
            )),
            (None, note) => note,
        }
    }

    fn streaming_telemetry(&self) -> Option<Arc<StreamingTelemetry>> {
        self.streaming
            .as_ref()
            .and_then(|backend| backend.streaming_telemetry())
    }

    fn set_runtime_config(&mut self, config: BackendRuntimeConfig) -> Result<()> {
        if self.active.is_some() {
            return Err(ZoeError::Validation(
                "unload the model before changing backend settings".into(),
            ));
        }
        config.validate()?;
        self.config = config;
        Ok(())
    }

    fn runtime_config(&self) -> Option<BackendRuntimeConfig> {
        Some(self.config.clone())
    }

    fn unload(&mut self) -> Result<()> {
        self.unload_inner();
        Ok(())
    }
}

impl Drop for SelectingBackend {
    fn drop(&mut self) {
        self.unload_inner();
    }
}
