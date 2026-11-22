use super::config::KvCacheConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCacheBudgetAnalysis {
    pub bytes_per_token: u64,
    pub total_required_bytes: u64,
    pub budget_limit_bytes: u64,
    pub max_supportable_context_tokens: usize,
    pub fits_within_budget: bool,
}

pub struct KvCacheBudgetCalculator;

impl KvCacheBudgetCalculator {
    /// Formula: 2 * n_layers * n_heads_kv * head_dimension * element_size_bytes
    pub fn bytes_per_token(config: &KvCacheConfig) -> u64 {
        2 * (config.n_layers as u64)
            * (config.n_heads_kv as u64)
            * (config.head_dimension as u64)
            * (config.element_size_bytes as u64)
    }

    pub fn total_bytes_for_context(config: &KvCacheConfig, context_tokens: usize) -> u64 {
        Self::bytes_per_token(config) * (context_tokens as u64)
    }

    pub fn analyze(config: &KvCacheConfig, budget_limit_bytes: u64) -> KvCacheBudgetAnalysis {
        let bpt = Self::bytes_per_token(config);
        let total_req = bpt * (config.max_context_length as u64);
        let max_tokens = budget_limit_bytes.checked_div(bpt).unwrap_or(0) as usize;

        KvCacheBudgetAnalysis {
            bytes_per_token: bpt,
            total_required_bytes: total_req,
            budget_limit_bytes,
            max_supportable_context_tokens: max_tokens,
            fits_within_budget: total_req <= budget_limit_bytes,
        }
    }
}
