use super::backend::{BackendStatus, InferenceBackend};
use super::unavailable::UnavailableBackend;
use std::sync::Arc;
use tokio::sync::RwLock;

pub struct BackendLifecycle {
    backend: Arc<RwLock<Box<dyn InferenceBackend>>>,
}

impl Default for BackendLifecycle {
    fn default() -> Self {
        Self::new()
    }
}

impl BackendLifecycle {
    pub fn new() -> Self {
        Self {
            backend: Arc::new(RwLock::new(Box::new(UnavailableBackend::default()))),
        }
    }

    pub async fn current_status(&self) -> BackendStatus {
        let b = self.backend.read().await;
        b.status()
    }

    pub async fn is_available(&self) -> bool {
        matches!(self.current_status().await, BackendStatus::Ready)
    }
}
