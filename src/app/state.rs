use crate::hardware::HardwareSnapshot;
use crate::inference::BackendLifecycle;
use crate::memory::{MemoryBudget, MemoryTelemetryService, RuntimeMemorySnapshot};
use crate::model::ModelRegistry;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<RwLock<ModelRegistry>>,
    pub backend: Arc<BackendLifecycle>,
    pub hardware: Arc<RwLock<HardwareSnapshot>>,
    pub memory_budget: Arc<RwLock<MemoryBudget>>,
    pub memory: Arc<MemoryTelemetryService>,
    pub metrics: Arc<crate::app::RuntimeMetrics>,
    pub server_address: String,
}

impl AppState {
    pub fn new(registry: ModelRegistry, server_address: String) -> Self {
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

        Self {
            registry: Arc::new(RwLock::new(registry)),
            backend: Arc::new(BackendLifecycle::new()),
            hardware: Arc::new(RwLock::new(hardware)),
            memory_budget: Arc::new(RwLock::new(static_budget)),
            memory,
            metrics: Arc::new(crate::app::RuntimeMetrics::new()),
            server_address,
        }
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
}
