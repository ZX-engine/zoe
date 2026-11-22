use crate::core::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct PrefetchRequest {
    pub group_index: usize,
    pub offset: u64,
    pub size_bytes: usize,
}

pub struct PrefetchController {
    tx: mpsc::Sender<PrefetchRequest>,
    is_active: Arc<AtomicBool>,
}

impl PrefetchController {
    pub fn new(channel_capacity: usize) -> (Self, mpsc::Receiver<PrefetchRequest>) {
        let (tx, rx) = mpsc::channel(channel_capacity);
        let is_active = Arc::new(AtomicBool::new(true));
        (Self { tx, is_active }, rx)
    }

    pub async fn request_prefetch(&self, req: PrefetchRequest) -> Result<()> {
        if !self.is_active.load(Ordering::Relaxed) {
            return Ok(());
        }
        let _ = self.tx.send(req).await;
        Ok(())
    }

    pub fn stop(&self) {
        self.is_active.store(false, Ordering::Relaxed);
    }
}
