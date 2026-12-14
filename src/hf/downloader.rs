use crate::core::{Result, ZoeError};
use crate::hf::http::{download_file, http_get};
use crate::hf::{DownloadState, DownloadStatus};
use crate::model::ModelImporter;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

type DownloadMap = Arc<Mutex<HashMap<String, (DownloadState, Arc<AtomicBool>)>>>;

pub struct HfDownloader {
    state: DownloadMap,
}

impl Default for HfDownloader {
    fn default() -> Self {
        Self::new()
    }
}

impl HfDownloader {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn search(&self, query: &str) -> Result<Vec<String>> {
        let url = format!(
            "https://huggingface.co/api/models?search={}&limit=20&full=false",
            urlencoding(query)
        );
        let body = http_get(&url, None)?;
        let json: Value = serde_json::from_str(&body)?;
        let mut out = Vec::new();
        if let Some(arr) = json.as_array() {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                    out.push(id.to_string());
                }
            }
        }
        Ok(out)
    }

    pub fn model_info(&self, repo: &str) -> Result<Value> {
        let url = format!("https://huggingface.co/api/models/{}", repo);
        let body = http_get(&url, None)?;
        Ok(serde_json::from_str(&body)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_download(
        &self,
        repo: String,
        filename: String,
        revision: String,
        dest_dir: PathBuf,
        token: Option<String>,
        working_set_budget: u64,
        registry: Arc<tokio::sync::RwLock<crate::model::ModelRegistry>>,
    ) -> Result<String> {
        let id = format!("{}-{}", repo.replace('/', "_"), filename.replace('/', "_"));
        let dest = dest_dir.join(&filename);
        // path traversal guard
        if filename.contains("..") || dest_dir.as_os_str().is_empty() {
            return Err(ZoeError::Validation("unsafe path".into()));
        }
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let state = DownloadState {
            id: id.clone(),
            repo: repo.clone(),
            filename: filename.clone(),
            dest: dest.display().to_string(),
            total_bytes: 0,
            downloaded_bytes: 0,
            speed_bps: 0,
            status: DownloadStatus::Queued,
            error: None,
        };
        {
            let mut map = self.state.lock().unwrap();
            map.insert(id.clone(), (state, cancel.clone()));
        }

        let state_arc = self.state.clone();
        let id2 = id.clone();
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            repo, revision, filename
        );
        std::thread::spawn(move || {
            let entry = state_arc.lock().unwrap().get(&id2).cloned();
            let Some((_, cancel)) = entry else {
                return;
            };
            // update status to downloading
            if let Some((s, _)) = state_arc.lock().unwrap().get_mut(&id2) {
                s.status = DownloadStatus::Downloading;
            }
            let shared_state = Arc::new(Mutex::new(
                state_arc.lock().unwrap().get(&id2).unwrap().0.clone(),
            ));
            let res = download_file(
                &url,
                token.as_deref(),
                &dest,
                shared_state.clone(),
                cancel.clone(),
            );
            // sync back
            let mut final_state = shared_state.lock().unwrap().clone();
            if res.is_ok() {
                final_state.status = DownloadStatus::Completed;
                // import
                let imported = ModelImporter::import_file(&dest, working_set_budget);
                if let Ok(desc) = imported {
                    let mut reg = futures_block_on(registry.write());
                    let _ = reg.register(desc);
                } else if let Err(e) = imported {
                    final_state.status = DownloadStatus::Failed;
                    final_state.error = Some(e.to_string());
                }
            } else if let Err(e) = res {
                if e.to_string().contains("cancelled") {
                    final_state.status = DownloadStatus::Cancelled;
                } else {
                    final_state.status = DownloadStatus::Failed;
                }
                final_state.error = Some(e.to_string());
            }
            let mut map = state_arc.lock().unwrap();
            if let Some((s, _)) = map.get_mut(&id2) {
                *s = final_state;
            }
        });

        Ok(id)
    }

    pub fn list(&self) -> Vec<DownloadState> {
        self.state
            .lock()
            .unwrap()
            .values()
            .map(|(s, _)| s.clone())
            .collect()
    }

    pub fn cancel(&self, id: &str) -> bool {
        let map = self.state.lock().unwrap();
        if let Some((_, cancel)) = map.get(id) {
            cancel.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    pub fn pause(&self, id: &str) -> bool {
        let mut map = self.state.lock().unwrap();
        if let Some((s, _)) = map.get_mut(id) {
            s.status = DownloadStatus::Paused;
            true
        } else {
            false
        }
    }

    pub fn resume(&self, id: &str) -> bool {
        let mut map = self.state.lock().unwrap();
        if let Some((s, _)) = map.get_mut(id) {
            s.status = DownloadStatus::Downloading;
            true
        } else {
            false
        }
    }
}

fn urlencoding(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == '.' || c == '~' {
                c.to_string()
            } else {
                format!("%{:02X}", c as u32)
            }
        })
        .collect()
}

// helper to block on async rwlock write from sync thread
fn futures_block_on<F: std::future::Future>(f: F) -> F::Output {
    // Use a new runtime? Simpler: tokio handle
    tokio::runtime::Handle::current().block_on(f)
}
