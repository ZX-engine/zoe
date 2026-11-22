use super::backend::{
    BackendStatus, ChatMessage, GenerationParams, GenerationResult, InferenceBackend,
};
use super::unavailable::UnavailableBackend;
use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Serializes access to a single backend instance.
///
/// Generation is CPU-bound and stateful (one KV cache, one model), so a
/// process-wide mutex is the correct concurrency model. API handlers call the
/// synchronous methods from `tokio::task::spawn_blocking`.
pub struct BackendLifecycle {
    backend: Arc<Mutex<Box<dyn InferenceBackend>>>,
}

impl Default for BackendLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendLifecycle {
    pub fn new() -> Self {
        #[allow(clippy::needless_return)]
        #[cfg(zoe_native_available)]
        {
            let native: Box<dyn InferenceBackend> =
                Box::new(super::native::NativeInferenceBackend::new());
            return Self {
                backend: Arc::new(Mutex::new(native)),
            };
        }

        #[cfg(not(zoe_native_available))]
        {
            Self::unavailable(
                "Phase 2 native backend was not compiled into this binary. \
                 Build the pinned llama.cpp libraries and rerun scripts/build-native.ps1.",
            )
        }
    }

    pub fn unavailable<S: Into<String>>(reason: S) -> Self {
        Self {
            backend: Arc::new(Mutex::new(Box::new(UnavailableBackend::new(reason)))),
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, Box<dyn InferenceBackend>>> {
        self.backend
            .lock()
            .map_err(|_| ZoeError::Validation("inference backend mutex poisoned".into()))
    }

    pub fn current_status(&self) -> BackendStatus {
        match self.lock() {
            Ok(backend) => backend.status(),
            Err(error) => BackendStatus::Error(error.to_string()),
        }
    }

    pub fn backend_name(&self) -> String {
        match self.lock() {
            Ok(backend) => backend.name().to_string(),
            Err(_) => "poisoned".into(),
        }
    }

    /// True when the backend can accept a model load (native backend present)
    /// or is already serving one. An unavailable backend is not operational.
    pub fn is_operational(&self) -> bool {
        matches!(
            self.current_status(),
            BackendStatus::Unloaded | BackendStatus::Ready | BackendStatus::Busy
        )
    }

    pub fn is_model_loaded(&self) -> bool {
        matches!(
            self.current_status(),
            BackendStatus::Ready | BackendStatus::Busy
        )
    }

    pub fn load_model(&self, map: &ModelExecutionMap) -> Result<()> {
        let mut backend = self.lock()?;
        backend.load_model(map)
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let backend = self.lock()?;
        if !matches!(backend.status(), BackendStatus::Ready | BackendStatus::Busy) {
            return Err(ZoeError::InferenceUnavailable(
                "no model is loaded".to_string(),
            ));
        }
        backend.format_chat(messages)
    }

    pub fn generate(&self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        let mut backend = self.lock()?;
        let status = backend.status();
        if !matches!(status, BackendStatus::Ready | BackendStatus::Busy) {
            let message = match status {
                BackendStatus::Unloaded => "no model is loaded".to_string(),
                BackendStatus::Error(message) => message,
                BackendStatus::Unavailable(message) => message,
                BackendStatus::Ready | BackendStatus::Busy => {
                    "backend became unavailable".to_string()
                }
            };
            return Err(ZoeError::InferenceUnavailable(message));
        }
        backend.generate(prompt, params)
    }

    pub fn unload(&self) -> Result<()> {
        let mut backend = self.lock()?;
        backend.unload()
    }
}
