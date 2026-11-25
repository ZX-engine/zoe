use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Process-lifetime counters exposed by `/metrics` and `/api/status`.
///
/// These are real counters incremented by the request and inference paths.
/// They are not derived from configuration values.
#[derive(Debug, Default)]
pub struct RuntimeMetrics {
    started_at_epoch_ms: AtomicU64,
    pub inference_requests_total: AtomicU64,
    pub inference_errors_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub generated_tokens_total: AtomicU64,
    pub model_loads_total: AtomicU64,
    pub model_unloads_total: AtomicU64,
    pub rejected_requests_total: AtomicU64,
    pub cancelled_requests_total: AtomicU64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub uptime_seconds: u64,
    pub inference_requests_total: u64,
    pub inference_errors_total: u64,
    pub prompt_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub model_loads_total: u64,
    pub model_unloads_total: u64,
    pub rejected_requests_total: u64,
    pub cancelled_requests_total: u64,
}

impl RuntimeMetrics {
    pub fn new() -> Self {
        let metrics = Self::default();
        metrics
            .started_at_epoch_ms
            .store(now_epoch_ms(), Ordering::Relaxed);
        metrics
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let started = self.started_at_epoch_ms.load(Ordering::Relaxed);
        let now = now_epoch_ms();
        MetricsSnapshot {
            uptime_seconds: now.saturating_sub(started) / 1000,
            inference_requests_total: self.inference_requests_total.load(Ordering::Relaxed),
            inference_errors_total: self.inference_errors_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            generated_tokens_total: self.generated_tokens_total.load(Ordering::Relaxed),
            model_loads_total: self.model_loads_total.load(Ordering::Relaxed),
            model_unloads_total: self.model_unloads_total.load(Ordering::Relaxed),
            rejected_requests_total: self.rejected_requests_total.load(Ordering::Relaxed),
            cancelled_requests_total: self.cancelled_requests_total.load(Ordering::Relaxed),
        }
    }

    pub fn inc(&self, counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn add(&self, counter: &AtomicU64, value: u64) {
        counter.fetch_add(value, Ordering::Relaxed);
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
