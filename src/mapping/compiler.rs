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
        Self::compile_shards(
            model_id,
            &[file_path.to_string()],
            std::slice::from_ref(summary),
            adapter,
            working_set_limit_bytes,
        )
    }

    /// Compile a map for one or more GGUF shards.
    ///
    /// Each tensor keeps its shard-relative offset from the GGUF header and is
    /// tagged with the index of the shard that stores it. Readers combine the
    /// per-shard data offset with that relative offset, so a transformer layer
    /// whose tensors live in different shards is still one execution group.
    pub fn compile_shards(
        model_id: ModelId,
        shard_paths: &[String],
        summaries: &[GgufFileSummary],
        adapter: &dyn ArchitectureAdapter,
        working_set_limit_bytes: u64,
    ) -> Result<ModelExecutionMap> {
        if shard_paths.is_empty() || summaries.is_empty() {
            return Err(ZoeError::Validation(
                "execution map compilation requires at least one shard".into(),
            ));
        }
        if shard_paths.len() != summaries.len() {
            return Err(ZoeError::Validation(format!(
                "{} shard paths do not match {} GGUF summaries",
                shard_paths.len(),
                summaries.len()
            )));
        }

        let mut tensor_records = Vec::new();
        let mut tensors_by_name = HashMap::new();

        // 1. Convert GgufTensorInfo to TensorRecord, preserving the physical
        //    shard that owns each tensor.
        for (shard_index, summary) in summaries.iter().enumerate() {
            tensor_records
                .try_reserve(summary.tensors.len())
                .map_err(|_| ZoeError::MemoryBudgetExceeded {
                    required: summary.tensors.len() as u64,
                    limit: 0,
                })?;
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
                    storage_shard_index: shard_index,
                    is_tied_weight: false,
                    tied_to_tensor: None,
                };
                if tensors_by_name
                    .insert(t.name.clone(), record.clone())
                    .is_some()
                {
                    return Err(ZoeError::Gguf(format!(
                        "duplicate tensor name '{}' across GGUF shards",
                        t.name
                    )));
                }
                tensor_records.push(record);
            }
        }

        // 2. Detect tied weights (e.g. lm_head tied to token_embd). Storage is
        //    only shared when both records point at the same bytes of the same
        //    shard.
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
            if emb.offset == head.offset
                && emb.size_bytes == head.size_bytes
                && emb.storage_shard_index == head.storage_shard_index
            {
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
        let block_count = summaries[0].architecture.block_count.unwrap_or_else(|| {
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

        let mut storage_shards = Vec::with_capacity(summaries.len());
        let mut total_weight_bytes = 0u64;
        let mut total_parameters = 0u64;
        for (shard_index, (path, summary)) in shard_paths.iter().zip(summaries).enumerate() {
            total_weight_bytes = total_weight_bytes
                .checked_add(summary.total_tensor_bytes)
                .ok_or_else(|| ZoeError::Validation("total weight bytes overflow u64".into()))?;
            total_parameters = total_parameters
                .checked_add(summary.unique_parameters)
                .ok_or_else(|| {
                    ZoeError::Validation("total parameter count overflows u64".into())
                })?;
            storage_shards.push(StorageShardInfo {
                shard_index,
                path: path.clone(),
                size_bytes: summary.total_tensor_bytes,
                data_offset: summary.data_offset,
            });
        }

        let created_at_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Ok(ModelExecutionMap {
            model_id,
            architecture: summaries[0].architecture.architecture.clone(),
            context_length: summaries[0].architecture.context_length.unwrap_or(2048),
            total_parameters,
            total_weight_bytes,
            data_offset: summaries[0].data_offset,
            storage_shards,
            tensors: tensor_records,
            execution_groups,
            residency_groups,
            max_group_weight_bytes: max_group_bytes,
            working_set_limit_bytes,
            created_at_epoch_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::gguf::GgufDType;
    use crate::formats::gguf::{GgufHeader, GgufTensorInfo, ModelArchitectureMetadata};
    use crate::mapping::ExecutionMapValidator;
    use std::collections::HashMap;

    fn f32_tensor(name: &str, dimensions: Vec<u64>, offset: u64) -> GgufTensorInfo {
        GgufTensorInfo::new(name.to_string(), dimensions, GgufDType::F32, offset)
    }

    fn shard_summary(tensors: Vec<GgufTensorInfo>, data_offset: u64) -> GgufFileSummary {
        let total_tensor_bytes = tensors.iter().map(|tensor| tensor.size_bytes).sum();
        let total_parameters = tensors.iter().map(|tensor| tensor.num_elements).sum();
        GgufFileSummary {
            header: GgufHeader {
                version: 3,
                tensor_count: tensors.len() as u64,
                metadata_kv_count: 0,
            },
            metadata: HashMap::new(),
            architecture: ModelArchitectureMetadata {
                architecture: "qwen2".into(),
                name: Some("split-test".into()),
                context_length: Some(128),
                embedding_length: Some(4),
                block_count: Some(1),
                feed_forward_length: Some(4),
                head_count: Some(1),
                head_count_kv: Some(1),
                rope_freq_base: Some(10_000.0),
                quantization_version: None,
            },
            tensors,
            total_tensor_bytes,
            total_parameters,
            unique_parameters: total_parameters,
            data_offset,
        }
    }

    fn split_summaries() -> Vec<GgufFileSummary> {
        vec![
            shard_summary(
                vec![
                    f32_tensor("token_embd.weight", vec![4, 4], 0),
                    f32_tensor("blk.0.attn_norm.weight", vec![4], 64),
                    f32_tensor("blk.0.attn_q.weight", vec![4, 4], 80),
                    f32_tensor("blk.0.attn_k.weight", vec![4, 4], 144),
                    f32_tensor("blk.0.attn_v.weight", vec![4, 4], 208),
                ],
                4096,
            ),
            shard_summary(
                vec![
                    f32_tensor("blk.0.attn_output.weight", vec![4, 4], 0),
                    f32_tensor("blk.0.ffn_norm.weight", vec![4], 64),
                    f32_tensor("blk.0.ffn_gate.weight", vec![4, 4], 80),
                    f32_tensor("blk.0.ffn_up.weight", vec![4, 4], 144),
                    f32_tensor("blk.0.ffn_down.weight", vec![4, 4], 208),
                    f32_tensor("output_norm.weight", vec![4], 272),
                    f32_tensor("output.weight", vec![4, 4], 288),
                ],
                8192,
            ),
        ]
    }

    #[test]
    fn compile_shards_tags_each_tensor_with_its_physical_shard() {
        let summaries = split_summaries();
        let paths = vec!["shard-1.gguf".to_string(), "shard-2.gguf".to_string()];
        let map = ExecutionMapCompiler::compile_shards(
            ModelId::from("split-test"),
            &paths,
            &summaries,
            &crate::architecture::Qwen2Adapter,
            1 << 20,
        )
        .expect("split map compiles");

        assert_eq!(map.storage_shards.len(), 2);
        assert_eq!(map.storage_shards[0].data_offset, 4096);
        assert_eq!(map.storage_shards[1].data_offset, 8192);
        assert_eq!(map.data_offset, 4096);
        assert_eq!(
            map.storage_shards[0].size_bytes,
            summaries[0].total_tensor_bytes
        );
        assert_eq!(
            map.storage_shards[1].size_bytes,
            summaries[1].total_tensor_bytes
        );
        assert_eq!(
            map.total_weight_bytes,
            summaries[0].total_tensor_bytes + summaries[1].total_tensor_bytes
        );
        assert_eq!(
            map.total_parameters,
            summaries[0].unique_parameters + summaries[1].unique_parameters
        );

        let q = map
            .tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.attn_q.weight")
            .expect("q tensor");
        let output = map
            .tensors
            .iter()
            .find(|tensor| tensor.name == "blk.0.attn_output.weight")
            .expect("output tensor");
        assert_eq!(q.storage_shard_index, 0);
        assert_eq!(output.storage_shard_index, 1);

        ExecutionMapValidator::validate(&map).expect("split map validates");
        ExecutionMapValidator::validate_required_tensors(&map).expect("roles complete");
    }

    #[test]
    fn old_storage_shard_json_defaults_data_offset_to_zero() {
        let shard: StorageShardInfo =
            serde_json::from_str(r#"{"shard_index":0,"path":"old.gguf","size_bytes":123}"#)
                .expect("legacy shard deserializes");
        assert_eq!(shard.data_offset, 0);
    }
}
