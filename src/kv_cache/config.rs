use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvCacheConfig {
    pub max_context_length: usize,
    pub n_layers: usize,
    pub n_heads_kv: usize,
    pub head_dimension: usize,
    pub element_size_bytes: usize, // e.g. 2 for F16, 1 for Q8_0
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            max_context_length: 2048,
            n_layers: 28,
            n_heads_kv: 4,
            head_dimension: 128,
            element_size_bytes: 2, // F16 default
        }
    }
}
