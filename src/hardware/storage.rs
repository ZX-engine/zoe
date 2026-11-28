use super::windows::{query_win32_disk, query_win32_storage_media};
use crate::core::ByteSize;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Media class reported by the operating system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageMediaType {
    /// The device reports that it incurs a seek penalty (rotational media).
    Hdd,
    /// The device reports no seek penalty (solid-state or equivalent).
    Ssd,
    /// Windows did not report the property; do not guess from the model name.
    Unknown,
}

impl StorageMediaType {
    pub fn label(self) -> &'static str {
        match self {
            Self::Hdd => "HDD",
            Self::Ssd => "SSD",
            Self::Unknown => "Unknown",
        }
    }

    pub fn from_seek_penalty(incurs_seek_penalty: Option<bool>) -> Self {
        match incurs_seek_penalty {
            Some(true) => Self::Hdd,
            Some(false) => Self::Ssd,
            None => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageInfo {
    pub mount_point: PathBuf,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    /// Media class derived from the Windows seek-penalty property.
    pub media_type: StorageMediaType,
    /// Physical drive number backing the volume, when Windows reports it.
    pub physical_disk_number: Option<u32>,
    /// Raw `DEVICE_SEEK_PENALTY_DESCRIPTOR.IncursSeekPenalty` value.
    pub incurs_seek_penalty: Option<bool>,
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
        let media = query_win32_storage_media(&root_path);

        match query_win32_disk(&root_path) {
            Some(disk) => Self {
                mount_point: root_path,
                total_bytes: Some(disk.total_bytes),
                free_bytes: Some(disk.total_free_bytes),
                available_bytes: Some(disk.free_bytes_available_to_caller),
                media_type: StorageMediaType::from_seek_penalty(media.incurs_seek_penalty),
                physical_disk_number: media.physical_disk_number,
                incurs_seek_penalty: media.incurs_seek_penalty,
            },
            None => Self {
                mount_point: root_path,
                total_bytes: None,
                free_bytes: None,
                available_bytes: None,
                media_type: StorageMediaType::from_seek_penalty(media.incurs_seek_penalty),
                physical_disk_number: media.physical_disk_number,
                incurs_seek_penalty: media.incurs_seek_penalty,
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

    /// Honest, source-qualified description of the media class.
    pub fn display_media(&self) -> String {
        match self.media_type {
            StorageMediaType::Hdd => "HDD (Windows reports a seek penalty)".to_string(),
            StorageMediaType::Ssd => "SSD (Windows reports no seek penalty)".to_string(),
            StorageMediaType::Unknown => {
                "Unknown (Windows did not report a seek penalty)".to_string()
            }
        }
    }

    pub fn display_physical_disk(&self) -> String {
        self.physical_disk_number
            .map(|number| format!("PhysicalDrive{number}"))
            .unwrap_or_else(|| "N/A".to_string())
    }
}
