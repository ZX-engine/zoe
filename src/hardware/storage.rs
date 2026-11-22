use super::windows::query_win32_disk;
use crate::core::ByteSize;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageInfo {
    pub mount_point: PathBuf,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
}

impl StorageInfo {
    pub fn query_for_path<P: AsRef<Path>>(path: P) -> Self {
        let p = path.as_ref();
        let root = p
            .components()
            .next()
            .map(|c| c.as_os_str())
            .unwrap_or_else(|| p.as_os_str());
        let root_path = PathBuf::from(root).join(std::path::MAIN_SEPARATOR_STR);

        match query_win32_disk(&root_path) {
            Some(disk) => Self {
                mount_point: root_path,
                total_bytes: Some(disk.total_bytes),
                free_bytes: Some(disk.total_free_bytes),
                available_bytes: Some(disk.free_bytes_available_to_caller),
            },
            None => Self {
                mount_point: root_path,
                total_bytes: None,
                free_bytes: None,
                available_bytes: None,
            },
        }
    }

    pub fn display_total(&self) -> String {
        self.total_bytes
            .map(|b| ByteSize::from_bytes(b).to_string())
            .unwrap_or_else(|| "N/A".to_string())
    }

    pub fn display_free(&self) -> String {
        self.free_bytes
            .map(|b| ByteSize::from_bytes(b).to_string())
            .unwrap_or_else(|| "N/A".to_string())
    }
}
