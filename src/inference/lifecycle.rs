use super::backend::{
    BackendRuntimeConfig, BackendStatus, ChatMessage, ExecutionMode, GenerationParams,
    GenerationResult, InferenceBackend, LoadedModelMetrics,
};
use super::streaming_stats::{StreamingStats, StreamingTelemetry};
use super::unavailable::UnavailableBackend;
use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// Serializes access to a single backend instance.
///
/// Generation is CPU-bound and stateful (one KV cache, one model), so a
/// process-wide mutex is the correct concurrency model. API handlers call the
/// synchronous methods from `tokio::task::spawn_blocking`.
///
/// A separate cancellation slot lets an unload (or a dropped HTTP request)
/// stop an in-flight generation without waiting for it to finish naturally.
/// The slot is deliberately outside the backend mutex: setting the flag must
/// never block on the generation it is trying to cancel.
pub struct BackendLifecycle {
    backend: Arc<Mutex<Box<dyn InferenceBackend>>>,
    current_generation: Arc<Mutex<Option<Arc<AtomicI32>>>>,
    /// Last known loaded-model metrics. Status polling must stay responsive
    /// while a generation holds the backend lock, so metrics are cached on
    /// load and cleared on unload instead of requiring the same mutex.
    cached_metrics: Arc<Mutex<Option<LoadedModelMetrics>>>,
    /// Mode, note and streaming counters cached at load so status endpoints
    /// never block on an in-flight generation.
    cached_mode: Arc<Mutex<Option<ExecutionMode>>>,
    cached_note: Arc<Mutex<Option<String>>>,
    cached_telemetry: Arc<Mutex<Option<Arc<StreamingTelemetry>>>>,
    cached_config: Arc<Mutex<Option<BackendRuntimeConfig>>>,
}

impl Default for BackendLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendLifecycle {
    /// Construct a lifecycle around an explicit backend implementation.
    ///
    /// Production code uses [`Self::new`]; this exists so tests and embedders
    /// can supply a deterministic backend without touching native libraries.
    pub fn with_backend(backend: Box<dyn InferenceBackend>) -> Self {
        Self {
            backend: Arc::new(Mutex::new(backend)),
            current_generation: Arc::new(Mutex::new(None)),
            cached_metrics: Arc::new(Mutex::new(None)),
            cached_mode: Arc::new(Mutex::new(None)),
            cached_note: Arc::new(Mutex::new(None)),
            cached_telemetry: Arc::new(Mutex::new(None)),
            cached_config: Arc::new(Mutex::new(None)),
        }
    }

    pub fn new() -> Self {
        #[allow(clippy::needless_return)]
        #[cfg(zoe_native_available)]
        {
            let backend: Box<dyn InferenceBackend> =
                Box::new(super::selecting::SelectingBackend::new());
            return Self::with_backend(backend);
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
        Self::with_backend(Box::new(UnavailableBackend::new(reason)))
    }

    fn lock(&self) -> Result<MutexGuard<'_, Box<dyn InferenceBackend>>> {
        self.backend
            .lock()
            .map_err(|_| ZoeError::Validation("inference backend mutex poisoned".into()))
    }

    pub fn current_status(&self) -> BackendStatus {
        match self.backend.try_lock() {
            Ok(backend) => backend.status(),
            // The backend lock is held by an in-flight load, unload, or
            // generation. Report Busy instead of blocking the HTTP status
            // handler for the duration of the inference.
            Err(std::sync::TryLockError::WouldBlock) => BackendStatus::Busy,
            Err(std::sync::TryLockError::Poisoned(_)) => {
                BackendStatus::Error("inference backend mutex poisoned".into())
            }
        }
    }

    pub fn backend_name(&self) -> String {
        match self.backend.try_lock() {
            Ok(backend) => backend.name().to_string(),
            Err(std::sync::TryLockError::WouldBlock) => "busy".into(),
            Err(std::sync::TryLockError::Poisoned(_)) => "poisoned".into(),
        }
    }

    pub fn loaded_model_metrics(&self) -> Option<LoadedModelMetrics> {
        match self.backend.try_lock() {
            Ok(backend) => backend.loaded_model_metrics(),
            // Generation holds the backend lock; the cached metrics describe
            // the model that is still loaded and are safe to report.
            Err(std::sync::TryLockError::WouldBlock) => self
                .cached_metrics
                .lock()
                .ok()
                .and_then(|metrics| metrics.clone()),
            Err(std::sync::TryLockError::Poisoned(_)) => None,
        }
    }

    /// Actual execution path reported by the backend.
    pub fn execution_mode(&self) -> Option<ExecutionMode> {
        match self.backend.try_lock() {
            Ok(backend) => backend
                .execution_mode()
                .or_else(|| self.cached_mode.lock().ok().and_then(|mode| *mode)),
            Err(std::sync::TryLockError::WouldBlock) => {
                self.cached_mode.lock().ok().and_then(|mode| *mode)
            }
            Err(std::sync::TryLockError::Poisoned(_)) => None,
        }
    }

    /// Detail about the active execution path (streaming context, fallback).
    pub fn execution_note(&self) -> Option<String> {
        match self.backend.try_lock() {
            Ok(backend) => backend
                .execution_note()
                .or_else(|| self.cached_note.lock().ok().and_then(|note| note.clone())),
            Err(std::sync::TryLockError::WouldBlock) => {
                self.cached_note.lock().ok().and_then(|note| note.clone())
            }
            Err(std::sync::TryLockError::Poisoned(_)) => None,
        }
    }

    /// Live streaming counters. The returned handle is lock-free, so callers
    /// can read it while a generation owns the backend mutex.
    pub fn streaming_telemetry(&self) -> Option<Arc<StreamingTelemetry>> {
        match self.backend.try_lock() {
            Ok(backend) => backend.streaming_telemetry().or_else(|| {
                self.cached_telemetry
                    .lock()
                    .ok()
                    .and_then(|telemetry| telemetry.clone())
            }),
            Err(std::sync::TryLockError::WouldBlock) => self
                .cached_telemetry
                .lock()
                .ok()
                .and_then(|telemetry| telemetry.clone()),
            Err(std::sync::TryLockError::Poisoned(_)) => None,
        }
    }

    pub fn streaming_stats(&self) -> Option<StreamingStats> {
        self.streaming_telemetry()
            .map(|telemetry| telemetry.snapshot())
    }

    /// Settings used by the backend at the last load.
    pub fn runtime_config(&self) -> Option<BackendRuntimeConfig> {
        match self.backend.try_lock() {
            Ok(backend) => backend.runtime_config().or_else(|| {
                self.cached_config
                    .lock()
                    .ok()
                    .and_then(|config| config.clone())
            }),
            Err(std::sync::TryLockError::WouldBlock) => self
                .cached_config
                .lock()
                .ok()
                .and_then(|config| config.clone()),
            Err(std::sync::TryLockError::Poisoned(_)) => None,
        }
    }

    /// Apply settings for the next load. The backend rejects this while a
    /// model is loaded so the reported mode always matches the running model.
    pub fn set_runtime_config(&self, config: BackendRuntimeConfig) -> Result<()> {
        let mut backend = self.lock()?;
        backend.set_runtime_config(config.clone())?;
        if let Ok(mut cached) = self.cached_config.lock() {
            *cached = Some(config);
        }
        Ok(())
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

    /// Ask the generation that currently owns the backend to stop early.
    ///
    /// This only sets a flag. It never frees native memory, so it is safe to
    /// call while the native decode loop is running.
    pub fn cancel_current_generation(&self) {
        if let Ok(slot) = self.current_generation.lock() {
            if let Some(token) = slot.as_ref() {
                token.store(1, Ordering::SeqCst);
            }
        }
    }

    /// True while a generation owns the cancellation slot.
    ///
    /// This is a real runtime observation used by status reporting and by the
    /// lifecycle tests to avoid racing a cancellation request against the
    /// moment the token is published.
    pub fn is_generating(&self) -> bool {
        self.current_generation
            .lock()
            .map(|slot| slot.is_some())
            .unwrap_or(false)
    }

    fn publish_cancel_token(&self, token: &Arc<AtomicI32>) -> Result<()> {
        let mut slot = self
            .current_generation
            .lock()
            .map_err(|_| ZoeError::Validation("cancellation slot poisoned".into()))?;
        *slot = Some(token.clone());
        Ok(())
    }

    fn clear_cancel_token(&self, token: &Arc<AtomicI32>) {
        if let Ok(mut slot) = self.current_generation.lock() {
            let is_current = slot
                .as_ref()
                .map(|current| Arc::ptr_eq(current, token))
                .unwrap_or(false);
            if is_current {
                *slot = None;
            }
        }
    }

    fn ensure_ready(backend: &dyn InferenceBackend) -> Result<()> {
        let status = backend.status();
        if matches!(status, BackendStatus::Ready | BackendStatus::Busy) {
            return Ok(());
        }
        let message = match status {
            BackendStatus::Unloaded => "no model is loaded".to_string(),
            BackendStatus::Error(message) => message,
            BackendStatus::Unavailable(message) => message,
            BackendStatus::Ready | BackendStatus::Busy => "backend became unavailable".to_string(),
        };
        Err(ZoeError::InferenceUnavailable(message))
    }

    pub fn load_model(&self, map: &ModelExecutionMap) -> Result<()> {
        // Loading replaces the single native instance. Cancel any in-flight
        // generation first so the caller does not wait for a full completion.
        self.cancel_current_generation();
        let mut backend = self.lock()?;
        let result = backend.load_model(map);
        let metrics = if result.is_ok() {
            backend.loaded_model_metrics()
        } else {
            None
        };
        let mode = if result.is_ok() {
            backend.execution_mode()
        } else {
            None
        };
        let note = if result.is_ok() {
            backend.execution_note()
        } else {
            None
        };
        let telemetry = if result.is_ok() {
            backend.streaming_telemetry()
        } else {
            None
        };
        let config = backend.runtime_config();
        if let Ok(mut cached) = self.cached_metrics.lock() {
            *cached = metrics;
        }
        if let Ok(mut cached) = self.cached_mode.lock() {
            *cached = mode;
        }
        if let Ok(mut cached) = self.cached_note.lock() {
            *cached = note;
        }
        if let Ok(mut cached) = self.cached_telemetry.lock() {
            *cached = telemetry;
        }
        if let Some(config) = config {
            if let Ok(mut cached) = self.cached_config.lock() {
                *cached = Some(config);
            }
        }
        result
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let backend = self.lock()?;
        Self::ensure_ready(backend.as_ref())?;
        backend.format_chat(messages)
    }

    pub fn generate(&self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        let token = Arc::new(AtomicI32::new(0));
        let mut backend = self.lock()?;
        Self::ensure_ready(backend.as_ref())?;
        self.publish_cancel_token(&token)?;
        let result = backend.generate_with_cancel(prompt, params, &token);
        self.clear_cancel_token(&token);
        result
    }

    /// Render the chat transcript and generate under a single backend lock.
    ///
    /// Keeping formatting and generation in one critical section prevents an
    /// unload/reload from swapping the model between the two steps.
    pub fn generate_chat(
        &self,
        messages: &[ChatMessage],
        params: &GenerationParams,
    ) -> Result<GenerationResult> {
        self.generate_chat_cancelable(messages, params, Arc::new(AtomicI32::new(0)))
    }

    /// Like [`Self::generate_chat`], but observes a caller-owned cancellation
    /// flag.
    ///
    /// The API creates the flag before spawning the blocking task and keeps a
    /// guard that sets it if the HTTP handler is dropped (client disconnect).
    /// The same flag is published in the lifecycle slot so an unload can also
    /// stop the generation.
    pub fn generate_chat_cancelable(
        &self,
        messages: &[ChatMessage],
        params: &GenerationParams,
        cancel: Arc<AtomicI32>,
    ) -> Result<GenerationResult> {
        let mut backend = self.lock()?;
        if cancel.load(Ordering::SeqCst) != 0 {
            return Err(ZoeError::Cancelled(
                "request was cancelled before generation started".into(),
            ));
        }
        Self::ensure_ready(backend.as_ref())?;
        self.publish_cancel_token(&cancel)?;
        let result = (|| {
            let prompt = backend.format_chat(messages)?;
            backend.generate_with_cancel(&prompt, params, &cancel)
        })();
        self.clear_cancel_token(&cancel);
        result
    }

    pub fn unload(&self) -> Result<()> {
        // Stop the in-flight generation before waiting for the backend lock;
        // otherwise unload would block until the full completion is produced.
        self.cancel_current_generation();
        let mut backend = self.lock()?;
        let result = backend.unload();
        if let Ok(mut cached) = self.cached_metrics.lock() {
            *cached = None;
        }
        if let Ok(mut cached) = self.cached_mode.lock() {
            *cached = None;
        }
        if let Ok(mut cached) = self.cached_note.lock() {
            *cached = None;
        }
        if let Ok(mut cached) = self.cached_telemetry.lock() {
            *cached = None;
        }
        result
    }
}
