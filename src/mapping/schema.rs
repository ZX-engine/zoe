use crate::architecture::TensorRole;
use crate::core::types::{DeviceTarget, LogicalStage, ModelId};
use crate::formats::gguf::GgufDType;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageShardInfo {
    pub shard_index: usize,
    pub path: String,
    /// Sum of the tensor byte ranges stored in this shard. The GGUF tensor
    /// data section starts at `data_offset`; the file may contain padding
    /// after the last tensor.
    pub size_bytes: u64,
    /// Byte offset of the tensor-data section within this shard.
    ///
    /// Maps written before split-shard support have no per-shard offset and
    /// fall back to [`ModelExecutionMap::data_offset`].
    #[serde(default)]
    pub data_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeTile {
    pub tile_index: usize,
    pub tensor_name: String,
    pub byte_offset_in_tensor: u64,
    pub dimensions: Vec<u64>,
    pub tile_bytes: u64,
    pub is_supported_by_backend: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorRecord {
    pub name: String,
    pub role: TensorRole,
    pub layer_index: Option<usize>,
    pub dimensions: Vec<u64>,
    pub dtype: GgufDType,
    pub offset: u64,
    pub size_bytes: u64,
    #[serde(default)]
    pub storage_shard_index: usize,
    pub is_tied_weight: bool,
    pub tied_to_tensor: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionGroup {
    pub group_index: usize,
    pub name: String,
    pub stage: LogicalStage,
    pub tensor_names: Vec<String>,
    pub total_weight_bytes: u64,
    pub dependencies: Vec<usize>,
    pub tiles: Vec<ComputeTile>,
    pub can_tile: bool,
    pub target_device: DeviceTarget,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidencyGroup {
    pub residency_index: usize,
    pub execution_group_indices: Vec<usize>,
    pub peak_memory_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelExecutionMap {
    pub model_id: ModelId,
    pub architecture: String,
    #[serde(default)]
    pub context_length: u64,
    pub total_parameters: u64,
    pub total_weight_bytes: u64,
    /// Byte offset of the tensor-data section within the storage shard(s).
    ///
    /// GGUF tensor offsets are relative to this boundary. This value always
    /// describes the first shard; split maps also carry the offset of every
    /// shard in [`StorageShardInfo::data_offset`].
    #[serde(default)]
    pub data_offset: u64,
    pub storage_shards: Vec<StorageShardInfo>,
    pub tensors: Vec<TensorRecord>,
    pub execution_groups: Vec<ExecutionGroup>,
    pub residency_groups: Vec<ResidencyGroup>,
    pub max_group_weight_bytes: u64,
    pub working_set_limit_bytes: u64,
    pub created_at_epoch_ms: u64,
}
