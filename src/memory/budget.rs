use crate::core::ByteSize;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBudget {
    pub total_system_ram: ByteSize,
    pub os_reserved: ByteSize,
    pub runtime_base: ByteSize,
    pub kv_cache_budget: ByteSize,
    pub weight_streaming_budget: ByteSize,
    pub prefetch_buffer: ByteSize,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self {
            total_system_ram: ByteSize::from_mb(6144),
            os_reserved: ByteSize::from_mb(1536),
            runtime_base: ByteSize::from_mb(256),
            kv_cache_budget: ByteSize::from_mb(512),
            weight_streaming_budget: ByteSize::from_mb(2048),
            prefetch_buffer: ByteSize::from_mb(256),
        }
    }
}

impl MemoryBudget {
    pub fn from_system_ram(total_bytes: u64) -> Self {
        let total_mb = total_bytes / (1024 * 1024);
        if total_mb <= 6144 {
            // Tight 6GB profile (Development machine)
            Self {
                total_system_ram: ByteSize::from_bytes(total_bytes),
                os_reserved: ByteSize::from_mb(1536),
                runtime_base: ByteSize::from_mb(256),
                kv_cache_budget: ByteSize::from_mb(512),
                weight_streaming_budget: ByteSize::from_mb(2048),
                prefetch_buffer: ByteSize::from_mb(256),
            }
        } else if total_mb <= 16384 {
            // 8GB - 16GB profile
            Self {
                total_system_ram: ByteSize::from_bytes(total_bytes),
                os_reserved: ByteSize::from_mb(2048),
                runtime_base: ByteSize::from_mb(512),
                kv_cache_budget: ByteSize::from_mb(2048),
                weight_streaming_budget: ByteSize::from_mb(total_mb.saturating_sub(6000)),
                prefetch_buffer: ByteSize::from_mb(512),
            }
        } else {
            // >16GB profile
            Self {
                total_system_ram: ByteSize::from_bytes(total_bytes),
                os_reserved: ByteSize::from_mb(4096),
                runtime_base: ByteSize::from_mb(1024),
                kv_cache_budget: ByteSize::from_mb(4096),
                weight_streaming_budget: ByteSize::from_mb(total_mb.saturating_sub(10000)),
                prefetch_buffer: ByteSize::from_mb(1024),
            }
        }
    }

    pub fn total_budgeted_working_set(&self) -> u64 {
        self.runtime_base.as_bytes()
            + self.kv_cache_budget.as_bytes()
            + self.weight_streaming_budget.as_bytes()
            + self.prefetch_buffer.as_bytes()
    }
}
