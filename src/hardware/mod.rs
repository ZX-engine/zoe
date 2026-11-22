pub mod cpu;
pub mod memory;
pub mod storage;
pub mod windows;

pub use cpu::CpuInfo;
pub use memory::MemoryInfo;
pub use storage::StorageInfo;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    pub storage: StorageInfo,
    pub timestamp_epoch_ms: u64,
}

impl HardwareSnapshot {
    pub fn capture_live() -> Self {
        let cpu = CpuInfo::detect();
        let memory = MemoryInfo::query_live();
        let storage =
            StorageInfo::query_for_path(std::env::current_dir().unwrap_or_else(|_| "C:\\".into()));
        let timestamp_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Self {
            cpu,
            memory,
            storage,
            timestamp_epoch_ms,
        }
    }
}
