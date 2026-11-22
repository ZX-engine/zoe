use super::windows::query_win32_memory;
use crate::core::ByteSize;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub total_physical_bytes: Option<u64>,
    pub available_physical_bytes: Option<u64>,
    pub used_physical_bytes: Option<u64>,
    pub memory_load_percent: Option<u32>,
    pub total_page_file_bytes: Option<u64>,
    pub available_page_file_bytes: Option<u64>,
}

impl MemoryInfo {
    pub fn query_live() -> Self {
        match query_win32_memory() {
            Some(win) => {
                let used = win.total_phys_bytes.saturating_sub(win.avail_phys_bytes);
                Self {
                    total_physical_bytes: Some(win.total_phys_bytes),
                    available_physical_bytes: Some(win.avail_phys_bytes),
                    used_physical_bytes: Some(used),
                    memory_load_percent: Some(win.memory_load_percent),
                    total_page_file_bytes: Some(win.total_page_file_bytes),
                    available_page_file_bytes: Some(win.avail_page_file_bytes),
                }
            }
            None => Self {
                total_physical_bytes: None,
                available_physical_bytes: None,
                used_physical_bytes: None,
                memory_load_percent: None,
                total_page_file_bytes: None,
                available_page_file_bytes: None,
            },
        }
    }

    pub fn display_total(&self) -> String {
        self.total_physical_bytes
            .map(|b| ByteSize::from_bytes(b).to_string())
            .unwrap_or_else(|| "N/A".to_string())
    }

    pub fn display_available(&self) -> String {
        self.available_physical_bytes
            .map(|b| ByteSize::from_bytes(b).to_string())
            .unwrap_or_else(|| "N/A".to_string())
    }

    pub fn display_used(&self) -> String {
        self.used_physical_bytes
            .map(|b| ByteSize::from_bytes(b).to_string())
            .unwrap_or_else(|| "N/A".to_string())
    }

    pub fn display_load(&self) -> String {
        self.memory_load_percent
            .map(|p| format!("{}%", p))
            .unwrap_or_else(|| "N/A".to_string())
    }
}
