use super::schema::{
    ExecutionGroup, ModelExecutionMap, ResidencyGroup, StorageShardInfo, TensorRecord,
};
use crate::architecture::{ArchitectureAdapter, TensorRole};
use crate::core::types::{DeviceTarget, LogicalStage, ModelId};
use crate::core::{Result, ZoeError};
use crate::formats::gguf::GgufFileSummary;
use std::collections::HashMap;

pub struct ExecutionMapCompiler;

impl ExecutionMapCompiler {
    pub fn compile(
        model_id: ModelId,
        file_path: &str,
        summary: &GgufFileSummary,
        adapter: &dyn ArchitectureAdapter,
        working_set_limit_bytes: u64,
    ) -> Result<ModelExecutionMap> {
        let mut tensor_records = Vec::with_capacity(summary.tensors.len());
        let mut tensors_by_name = HashMap::new();

        // 1. Convert GgufTensorInfo to TensorRecord
        for t in &summary.tensors {
            let role = adapter.identify_tensor_role(&t.name);
            let layer_idx = adapter.extract_layer_index(&t.name);

            let record = TensorRecord {
                name: t.name.clone(),
                role,
                layer_index: layer_idx,
                dimensions: t.dimensions.clone(),
                dtype: t.dtype,
                offset: t.offset,
                size_bytes: t.size_bytes,
                storage_shard_index: 0,
                is_tied_weight: false,
                tied_to_tensor: None,
            };
            tensors_by_name.insert(t.name.clone(), record.clone());
            tensor_records.push(record);
        }

        // 2. Detect tied weights (e.g. lm_head tied to token_embd)
        let mut embedding_tensor: Option<String> = None;
        let mut output_head_tensor: Option<String> = None;

        for t in &tensor_records {
            if t.role == TensorRole::TokenEmbedding {
                embedding_tensor = Some(t.name.clone());
            } else if t.role == TensorRole::OutputHead {
                output_head_tensor = Some(t.name.clone());
            }
        }

        if let (Some(emb_name), Some(head_name)) = (embedding_tensor, output_head_tensor) {
            let emb = &tensors_by_name[&emb_name];
            let head = &tensors_by_name[&head_name];
            // If identical offset or tied
            if emb.offset == head.offset && emb.size_bytes == head.size_bytes {
                for t in &mut tensor_records {
                    if t.name == head_name {
                        t.is_tied_weight = true;
                        t.tied_to_tensor = Some(emb_name.clone());
                    }
                }
            }
        }

        // 3. Partition tensors into ordered execution stages
        let mut pre_layer_tensors = Vec::new();
        let mut layer_tensors_map: HashMap<usize, Vec<String>> = HashMap::new();
        let mut post_layer_tensors = Vec::new();

        for t in &tensor_records {
            if let Some(layer_idx) = t.layer_index {
                layer_tensors_map
                    .entry(layer_idx)
                    .or_default()
                    .push(t.name.clone());
            } else {
                match t.role {
                    TensorRole::TokenEmbedding => pre_layer_tensors.push(t.name.clone()),
                    TensorRole::FinalNorm | TensorRole::OutputHead => {
                        post_layer_tensors.push(t.name.clone())
                    }
                    _ => {
                        // Place unassigned tensors with post-layer or pre-layer
                        post_layer_tensors.push(t.name.clone());
                    }
                }
            }
        }

        let mut execution_groups = Vec::new();
        let mut group_idx = 0;

        // Group 0: Pre-layer (Token Embedding)
        if !pre_layer_tensors.is_empty() {
            let total_bytes: u64 = pre_layer_tensors
                .iter()
                .map(|name| tensors_by_name[name].size_bytes)
                .sum();

            execution_groups.push(ExecutionGroup {
                group_index: group_idx,
                name: "stage.0.embedding".into(),
                stage: LogicalStage::TokenEmbedding,
                tensor_names: pre_layer_tensors,
                total_weight_bytes: total_bytes,
                dependencies: vec![],
                tiles: vec![],
                can_tile: false,
                target_device: DeviceTarget::Cpu,
            });
            group_idx += 1;
        }

        // Groups 1..N: Sequential Transformer Layers
        let block_count = summary.architecture.block_count.unwrap_or_else(|| {
            layer_tensors_map
                .keys()
                .max()
                .map(|m| *m as u64 + 1)
                .unwrap_or(0)
        }) as usize;

        for layer_i in 0..block_count {
            let names = layer_tensors_map.remove(&layer_i).unwrap_or_default();
            let total_bytes: u64 = names
                .iter()
                .map(|name| tensors_by_name[name].size_bytes)
                .sum();

            let deps = if group_idx > 0 {
                vec![group_idx - 1]
            } else {
                vec![]
            };

            execution_groups.push(ExecutionGroup {
                group_index: group_idx,
                name: format!("stage.{}.layer.{}", group_idx, layer_i),
                stage: LogicalStage::Layer(layer_i),
                tensor_names: names,
                total_weight_bytes: total_bytes,
                dependencies: deps,
                tiles: vec![],
                can_tile: false,
                target_device: DeviceTarget::Cpu,
            });
            group_idx += 1;
        }

        // Group N+1: Post-layer (Final Norm & Output Head)
        if !post_layer_tensors.is_empty() {
            let total_bytes: u64 = post_layer_tensors
                .iter()
                .map(|name| {
                    let rec = &tensors_by_name[name];
                    if rec.is_tied_weight {
                        0 // Don't double count tied weight bytes in allocation
                    } else {
                        rec.size_bytes
                    }
                })
                .sum();

            let deps = if group_idx > 0 {
                vec![group_idx - 1]
            } else {
                vec![]
            };

            execution_groups.push(ExecutionGroup {
                group_index: group_idx,
                name: format!("stage.{}.post_norm_head", group_idx),
                stage: LogicalStage::FinalNorm,
                tensor_names: post_layer_tensors,
                total_weight_bytes: total_bytes,
                dependencies: deps,
                tiles: vec![],
                can_tile: false,
                target_device: DeviceTarget::Cpu,
            });
        }

        // Check single group memory limits
        let max_group_bytes = execution_groups
            .iter()
            .map(|g| g.total_weight_bytes)
            .max()
            .unwrap_or(0);

        if max_group_bytes > working_set_limit_bytes {
            return Err(ZoeError::MemoryBudgetExceeded {
                required: max_group_bytes,
                limit: working_set_limit_bytes,
            });
        }

        // 4. Build Residency Groups bounded by working_set_limit_bytes
        let mut residency_groups = Vec::new();
        let mut cur_indices = Vec::new();
        let mut cur_bytes = 0u64;
        let mut res_idx = 0;

        for g in &execution_groups {
            if !cur_indices.is_empty()
                && (cur_bytes + g.total_weight_bytes > working_set_limit_bytes)
            {
                residency_groups.push(ResidencyGroup {
                    residency_index: res_idx,
                    execution_group_indices: std::mem::take(&mut cur_indices),
                    peak_memory_bytes: cur_bytes,
                });
                res_idx += 1;
                cur_bytes = 0;
            }
            cur_indices.push(g.group_index);
            cur_bytes += g.total_weight_bytes;
        }

        if !cur_indices.is_empty() {
            residency_groups.push(ResidencyGroup {
                residency_index: res_idx,
                execution_group_indices: cur_indices,
                peak_memory_bytes: cur_bytes,
            });
        }

        let shards = vec![StorageShardInfo {
            shard_index: 0,
            path: file_path.to_string(),
            size_bytes: summary.total_tensor_bytes,
        }];

        let created_at_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Ok(ModelExecutionMap {
            model_id,
            architecture: summary.architecture.architecture.clone(),
            context_length: summary.architecture.context_length.unwrap_or(2048),
            total_parameters: summary.unique_parameters,
            total_weight_bytes: summary.total_tensor_bytes,
            data_offset: summary.data_offset,
            storage_shards: shards,
            tensors: tensor_records,
            execution_groups,
            residency_groups,
            max_group_weight_bytes: max_group_bytes,
            working_set_limit_bytes,
            created_at_epoch_ms,
        })
    }
}
