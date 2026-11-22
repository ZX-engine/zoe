use crate::core::types::ModelId;
use crate::core::ByteSize;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: ModelId,
    pub name: String,
    pub file_path: String,
    pub file_size: ByteSize,
    pub architecture: String,
    pub parameter_count: u64,
    pub context_length: u64,
    pub quant_type: String,
    pub fingerprint: String,
    pub execution_map_path: Option<String>,
    pub created_at_epoch_ms: u64,
}
