use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// Immutable description of one loaded ZOE-managed streaming model.
///
/// These values are measured or read from the model file during load. They are
/// not inferred from the CPU name or from the execution map alone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingInfo {
    pub model_path: String,
    pub shard_count: u32,
    pub architecture: String,
    pub parameter_count: u64,
    pub requested_context: u32,
    pub effective_context: u32,
    pub context_clamped_by_kv_budget: bool,
    pub n_ctx_train: u32,
    pub n_embd: u32,
    pub n_layer: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub n_ff: u32,
    pub n_vocab: u32,
    pub head_dim: u32,
    pub max_chunk: u32,
    pub rope_type: i32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub threads: u32,
    pub kv_bytes: u64,
    pub arena_bytes: u64,
    pub total_weight_bytes: u64,
    pub max_group_bytes: u64,
    pub group_count: u32,
    pub resident_budget_bytes: u64,
    pub kv_budget_bytes: u64,
    pub pin_output_head: bool,
    pub pinned_head_bytes: u64,
    pub estimated_peak_bytes: u64,
    pub read_strategy: String,
}

/// Lock-free counters updated by the streaming executor.
///
/// Status and API handlers read these while a generation owns the backend
/// lock, so they must not require the backend mutex.
#[derive(Debug)]
pub struct StreamingTelemetry {
    pub info: StreamingInfo,
    groups_loaded: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    evictions: AtomicU64,
    bytes_read: AtomicU64,
    resident_bytes: AtomicU64,
    peak_resident_bytes: AtomicU64,
    read_micros: AtomicU64,
    layers_executed: AtomicU64,
    tokens_generated: AtomicU64,
    cancellations: AtomicU64,
    read_errors: AtomicU64,
    execution_errors: AtomicU64,
    generations: AtomicU64,
    last_prompt_tokens: AtomicU64,
    last_generated_tokens: AtomicU64,
    last_prefill_micros: AtomicU64,
    last_ttft_micros: AtomicU64,
    last_decode_micros: AtomicU64,
    last_total_micros: AtomicU64,
}

impl StreamingTelemetry {
    pub fn new(info: StreamingInfo) -> Self {
        Self {
            info,
            groups_loaded: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            resident_bytes: AtomicU64::new(0),
            peak_resident_bytes: AtomicU64::new(0),
            read_micros: AtomicU64::new(0),
            layers_executed: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            cancellations: AtomicU64::new(0),
            read_errors: AtomicU64::new(0),
            execution_errors: AtomicU64::new(0),
            generations: AtomicU64::new(0),
            last_prompt_tokens: AtomicU64::new(0),
            last_generated_tokens: AtomicU64::new(0),
            last_prefill_micros: AtomicU64::new(0),
            last_ttft_micros: AtomicU64::new(0),
            last_decode_micros: AtomicU64::new(0),
            last_total_micros: AtomicU64::new(0),
        }
    }

    pub fn record_group_load(&self, bytes: u64, micros: u64) {
        self.groups_loaded.fetch_add(1, Ordering::Relaxed);
        self.read_micros.fetch_add(micros, Ordering::Relaxed);
        self.add_bytes_read(bytes);
    }

    pub fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cache_miss(&self) {
        self.cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_eviction(&self, bytes: u64) {
        self.evictions.fetch_add(1, Ordering::Relaxed);
        self.remove_resident(bytes);
    }

    pub fn add_resident(&self, bytes: u64) {
        let now = self.resident_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak_resident_bytes.fetch_max(now, Ordering::Relaxed);
    }

    pub fn remove_resident(&self, bytes: u64) {
        // Saturating subtraction: the counter must never wrap if a future
        // refactor double-evicts a group.
        let _ = self
            .resident_bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                Some(current.saturating_sub(bytes))
            });
    }

    pub fn add_bytes_read(&self, bytes: u64) {
        self.bytes_read.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn record_layer(&self) {
        self.layers_executed.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_token(&self) {
        self.tokens_generated.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cancellation(&self) {
        self.cancellations.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_read_error(&self) {
        self.read_errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_execution_error(&self) {
        self.execution_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record the measured timing of the most recent completed generation.
    ///
    /// `prefill` covers tokenization and prompt processing up to the final
    /// logits; `ttft` additionally includes the first token selection; `decode`
    /// is the remainder of the token loop.
    #[allow(clippy::too_many_arguments)]
    pub fn record_generation(
        &self,
        prefill_micros: u64,
        ttft_micros: u64,
        decode_micros: u64,
        total_micros: u64,
        prompt_tokens: u64,
        generated_tokens: u64,
    ) {
        self.generations.fetch_add(1, Ordering::Relaxed);
        self.last_prompt_tokens
            .store(prompt_tokens, Ordering::Relaxed);
        self.last_generated_tokens
            .store(generated_tokens, Ordering::Relaxed);
        self.last_prefill_micros
            .store(prefill_micros, Ordering::Relaxed);
        self.last_ttft_micros.store(ttft_micros, Ordering::Relaxed);
        self.last_decode_micros
            .store(decode_micros, Ordering::Relaxed);
        self.last_total_micros
            .store(total_micros, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StreamingStats {
        StreamingStats {
            info: self.info.clone(),
            groups_loaded: self.groups_loaded.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            resident_bytes: self.resident_bytes.load(Ordering::Relaxed),
            peak_resident_bytes: self.peak_resident_bytes.load(Ordering::Relaxed),
            read_micros: self.read_micros.load(Ordering::Relaxed),
            layers_executed: self.layers_executed.load(Ordering::Relaxed),
            tokens_generated: self.tokens_generated.load(Ordering::Relaxed),
            cancellations: self.cancellations.load(Ordering::Relaxed),
            read_errors: self.read_errors.load(Ordering::Relaxed),
            execution_errors: self.execution_errors.load(Ordering::Relaxed),
            generations: self.generations.load(Ordering::Relaxed),
            last_prompt_tokens: self.last_prompt_tokens.load(Ordering::Relaxed),
            last_generated_tokens: self.last_generated_tokens.load(Ordering::Relaxed),
            last_prefill_micros: self.last_prefill_micros.load(Ordering::Relaxed),
            last_ttft_micros: self.last_ttft_micros.load(Ordering::Relaxed),
            last_decode_micros: self.last_decode_micros.load(Ordering::Relaxed),
            last_total_micros: self.last_total_micros.load(Ordering::Relaxed),
        }
    }
}

/// Serializable snapshot of the streaming counters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingStats {
    pub info: StreamingInfo,
    pub groups_loaded: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    pub read_micros: u64,
    pub layers_executed: u64,
    pub tokens_generated: u64,
    pub cancellations: u64,
    pub read_errors: u64,
    pub execution_errors: u64,
    /// Number of completed generations observed by this telemetry instance.
    pub generations: u64,
    /// Prompt tokens of the most recent generation.
    pub last_prompt_tokens: u64,
    /// Tokens produced by the most recent generation.
    pub last_generated_tokens: u64,
    /// Tokenization + prompt evaluation time of the most recent generation.
    pub last_prefill_micros: u64,
    /// Time from generation start to the first sampled token (includes prefill).
    pub last_ttft_micros: u64,
    /// Time spent after the first sampled token until generation returned.
    pub last_decode_micros: u64,
    /// End-to-end wall time of the most recent generation.
    pub last_total_micros: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> StreamingInfo {
        StreamingInfo {
            model_path: "test.gguf".into(),
            shard_count: 1,
            architecture: "qwen2".into(),
            parameter_count: 1,
            requested_context: 128,
            effective_context: 128,
            context_clamped_by_kv_budget: false,
            n_ctx_train: 128,
            n_embd: 4,
            n_layer: 1,
            n_head: 1,
            n_head_kv: 1,
            n_ff: 4,
            n_vocab: 4,
            head_dim: 4,
            max_chunk: 32,
            rope_type: 0,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            threads: 1,
            kv_bytes: 0,
            arena_bytes: 0,
            total_weight_bytes: 1,
            max_group_bytes: 1,
            group_count: 1,
            resident_budget_bytes: 1 << 20,
            kv_budget_bytes: 1 << 20,
            pin_output_head: false,
            pinned_head_bytes: 0,
            estimated_peak_bytes: 0,
            read_strategy: "test".into(),
        }
    }

    #[test]
    fn records_the_timing_of_the_last_generation() {
        let telemetry = StreamingTelemetry::new(info());
        telemetry.record_generation(120, 180, 900, 1_080, 12, 3);
        let stats = telemetry.snapshot();
        assert_eq!(stats.generations, 1);
        assert_eq!(stats.last_prompt_tokens, 12);
        assert_eq!(stats.last_generated_tokens, 3);
        assert_eq!(stats.last_prefill_micros, 120);
        assert_eq!(stats.last_ttft_micros, 180);
        assert_eq!(stats.last_decode_micros, 900);
        assert_eq!(stats.last_total_micros, 1_080);
    }
}
