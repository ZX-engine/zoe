pub mod downloader;
pub mod http;
pub use downloader::HfDownloader;
pub use http::{download_file, http_get};

#[derive(Debug, Clone)]
pub struct HfModelFile {
    pub path: String,
    pub size: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct HfSearchResult {
    pub id: String,
    pub downloads: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum DownloadStatus {
    Queued,
    Downloading,
    Paused,
    Cancelled,
    Completed,
    Failed,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DownloadState {
    pub id: String,
    pub repo: String,
    pub filename: String,
    pub dest: String,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    pub speed_bps: u64,
    pub status: DownloadStatus,
    pub error: Option<String>,
}
