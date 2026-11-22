use crate::hardware::HardwareSnapshot;
use crate::inference::BackendLifecycle;
use crate::memory::MemoryBudget;
use crate::model::ModelRegistry;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<RwLock<ModelRegistry>>,
    pub backend: Arc<BackendLifecycle>,
    pub hardware: Arc<RwLock<HardwareSnapshot>>,
    pub memory_budget: Arc<RwLock<MemoryBudget>>,
    pub server_address: String,
}

impl AppState {
    pub fn new(registry: ModelRegistry, server_address: String) -> Self {
        let hardware = HardwareSnapshot::capture_live();
        let total_ram = hardware
            .memory
            .total_physical_bytes
            .unwrap_or(6 * 1024 * 1024 * 1024);
        let memory_budget = MemoryBudget::from_system_ram(total_ram);

        Self {
            registry: Arc::new(RwLock::new(registry)),
            backend: Arc::new(BackendLifecycle::new()),
            hardware: Arc::new(RwLock::new(hardware)),
            memory_budget: Arc::new(RwLock::new(memory_budget)),
            server_address,
        }
    }

    pub async fn refresh_telemetry(&self) {
        let snap = HardwareSnapshot::capture_live();
        let mut hw = self.hardware.write().await;
        *hw = snap;
    }
}
