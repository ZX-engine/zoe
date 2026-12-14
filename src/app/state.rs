use crate::core::{Result, ZoeError};
use crate::hardware::HardwareSnapshot;
use crate::hf::HfDownloader;
use crate::inference::BackendLifecycle;
use crate::mapping::ModelExecutionMap;
use crate::memory::{MemoryBudget, MemoryTelemetryService, RuntimeMemorySnapshot};
use crate::model::ModelRegistry;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{watch, RwLock};

use super::settings::{RuntimeSettings, DEFAULT_SETTINGS_PATH};

/// Smallest runtime context window the native backend accepts.
pub const MIN_RUNTIME_CONTEXT_LENGTH: u32 = 128;
/// Largest runtime context window the native backend accepts (the model's
/// trained Qwen2.5 context length).
pub const MAX_RUNTIME_CONTEXT_LENGTH: u32 = 32_768;

#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<RwLock<ModelRegistry>>,
    pub backend: Arc<BackendLifecycle>,
    pub hardware: Arc<RwLock<HardwareSnapshot>>,
    pub memory_budget: Arc<RwLock<MemoryBudget>>,
    pub memory: Arc<MemoryTelemetryService>,
    pub metrics: Arc<crate::app::RuntimeMetrics>,
    pub hf: Arc<HfDownloader>,
    pub server_address: String,
    /// Stable identity for this process instance. Used by the soak harness to
    /// distinguish a restart from a long-running process.
    pub instance_id: String,
    /// Documented runtime override for the KV-cache context window.
    ///
    /// The persisted execution map keeps the model's trained context length
    /// (32768 for Qwen2.5-0.5B). On memory-constrained hosts a smaller window
    /// can be requested with `ZOE_CONTEXT_LENGTH`; only the in-memory map is
    /// adjusted, never the model file or the persisted map.
    pub context_override: Option<u32>,
    /// Location of the persisted runtime settings document.
    settings_path: PathBuf,
    shutdown_tx: watch::Sender<bool>,
}

impl AppState {
    pub fn new(registry: ModelRegistry, server_address: String) -> Self {
        Self::new_with_context_override(registry, server_address, None)
    }

    pub fn new_with_context_override(
        registry: ModelRegistry,
        server_address: String,
        context_override: Option<u32>,
    ) -> Self {
        let hardware = HardwareSnapshot::capture_live();
        let total_ram = hardware
            .memory
            .total_physical_bytes
            .unwrap_or(6 * 1024 * 1024 * 1024);
        let static_budget = MemoryBudget::from_system_ram(total_ram);

        // The live service owns the authoritative budget and pressure state.
        // It starts empty; the first sample happens in `refresh_telemetry` so
        // construction never blocks or fabricates a snapshot.
        let memory = Arc::new(MemoryTelemetryService::windows());
        let (shutdown_tx, _) = watch::channel(false);

        Self {
            registry: Arc::new(RwLock::new(registry)),
            backend: Arc::new(BackendLifecycle::new()),
            hardware: Arc::new(RwLock::new(hardware)),
            memory_budget: Arc::new(RwLock::new(static_budget)),
            memory,
            metrics: Arc::new(crate::app::RuntimeMetrics::new()),
            hf: Arc::new(HfDownloader::new()),
            server_address,
            instance_id: format!("{}-{}", std::process::id(), now_epoch_ms()),
            context_override,
            settings_path: PathBuf::from(DEFAULT_SETTINGS_PATH),
            shutdown_tx,
        }
    }

    /// Override the settings location (used by tests and embedders).
    pub fn with_settings_path(mut self, path: PathBuf) -> Self {
        self.settings_path = path;
        self
    }

    pub fn settings_path(&self) -> &Path {
        &self.settings_path
    }

    /// Apply the persisted backend settings for the next model load.
    ///
    /// Startup calls this once before serving requests. A missing file keeps
    /// the documented defaults; an invalid file is logged and replaced in
    /// memory by defaults rather than preventing the runtime from starting.
    /// The returned settings describe what was actually applied.
    pub fn apply_persisted_settings(&self) -> Result<RuntimeSettings> {
        let settings = RuntimeSettings::load_or_default(&self.settings_path);
        self.backend.set_runtime_config(settings.backend.clone())?;
        Ok(settings)
    }

    /// Parse the documented `ZOE_CONTEXT_LENGTH` override.
    ///
    /// Unset or blank values mean "no override". Anything else must parse as an
    /// integer within the bounds the native backend accepts; invalid values are
    /// rejected instead of being silently clamped.
    pub fn parse_context_override(raw: Option<&str>) -> Result<Option<u32>> {
        let Some(raw) = raw else {
            return Ok(None);
        };
        let raw = raw.trim();
        if raw.is_empty() {
            return Ok(None);
        }
        let value = raw.parse::<u32>().map_err(|_| {
            ZoeError::Validation(format!(
                "ZOE_CONTEXT_LENGTH must be an integer, got '{raw}'"
            ))
        })?;
        if !(MIN_RUNTIME_CONTEXT_LENGTH..=MAX_RUNTIME_CONTEXT_LENGTH).contains(&value) {
            return Err(ZoeError::Validation(format!(
                "ZOE_CONTEXT_LENGTH must be between {MIN_RUNTIME_CONTEXT_LENGTH} and \
                 {MAX_RUNTIME_CONTEXT_LENGTH}, got {value}"
            )));
        }
        Ok(Some(value))
    }

    /// Apply the runtime context override to a freshly loaded execution map.
    ///
    /// This only changes the in-memory map used to create the llama.cpp
    /// context. The persisted map and the GGUF file are untouched.
    pub fn apply_context_override(&self, map: &mut ModelExecutionMap) -> Result<()> {
        let Some(requested) = self.context_override else {
            return Ok(());
        };
        if map.context_length > 0 && u64::from(requested) > map.context_length {
            return Err(ZoeError::Validation(format!(
                "ZOE_CONTEXT_LENGTH {requested} exceeds the model's trained context length {}",
                map.context_length
            )));
        }
        map.context_length = u64::from(requested);
        Ok(())
    }

    /// Sample hardware and live memory telemetry, then publish a coherent
    /// budget to every consumer.
    pub async fn refresh_telemetry(&self) {
        let snap = HardwareSnapshot::capture_live();
        let mut hw = self.hardware.write().await;
        *hw = snap;

        match self.memory.sample() {
            Ok(sample) => {
                let mut budget = self.memory_budget.write().await;
                *budget =
                    MemoryBudget::from_runtime_budget(sample.system.total_physical, &sample.budget);
            }
            Err(error) => {
                tracing::warn!("memory telemetry sample failed: {}", error);
            }
        }
    }

    pub fn latest_memory(&self) -> Option<RuntimeMemorySnapshot> {
        self.memory.latest()
    }

    pub fn shutdown_receiver(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    /// Ask the runtime to stop. The signal is delivered on the next tick so
    /// the HTTP response that requested the shutdown can be flushed first.
    pub fn request_shutdown(&self) {
        let tx = self.shutdown_tx.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                let _ = tx.send(true);
            });
        } else {
            let _ = tx.send(true);
        }
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
