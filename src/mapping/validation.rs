use super::schema::ModelExecutionMap;
use crate::architecture::TensorRole;
use crate::core::{Result, ZoeError};
use std::collections::{BTreeMap, HashSet};

pub struct ExecutionMapValidator;

impl ExecutionMapValidator {
    pub fn validate(map: &ModelExecutionMap) -> Result<()> {
        // 1. Validate topological dependency order
        for (i, group) in map.execution_groups.iter().enumerate() {
            if group.group_index != i {
                return Err(ZoeError::InvalidExecutionMap(format!(
                    "Execution group index mismatch: expected {}, got {}",
                    i, group.group_index
                )));
            }
            for &dep in &group.dependencies {
                if dep >= i {
                    return Err(ZoeError::InvalidExecutionMap(format!(
                        "Circular or forward dependency detected: group {} depends on forward group {}",
                        i, dep
                    )));
                }
            }
        }

        // 2. Validate memory budget invariants
        for group in &map.execution_groups {
            if group.total_weight_bytes > map.working_set_limit_bytes && !group.can_tile {
                return Err(ZoeError::MemoryBudgetExceeded {
                    required: group.total_weight_bytes,
                    limit: map.working_set_limit_bytes,
                });
            }
        }

        for res in &map.residency_groups {
            if res.peak_memory_bytes > map.working_set_limit_bytes {
                return Err(ZoeError::MemoryBudgetExceeded {
                    required: res.peak_memory_bytes,
                    limit: map.working_set_limit_bytes,
                });
            }
        }

        // 3. Ensure all execution groups are referenced in residency groups
        let mut covered_groups = HashSet::new();
        for res in &map.residency_groups {
            for &idx in &res.execution_group_indices {
                covered_groups.insert(idx);
            }
        }

        for group in &map.execution_groups {
            if !covered_groups.contains(&group.group_index) {
                return Err(ZoeError::InvalidExecutionMap(format!(
                    "Execution group {} is not scheduled in any residency group",
                    group.group_index
                )));
            }
        }

        Ok(())
    }

    /// Validate that the tensor inventory is sufficient to execute a
    /// transformer forward pass.
    ///
    /// An execution map can be internally consistent yet still be impossible
    /// to run: a missing embedding, final norm, attention projection, or FFN
    /// matrix would otherwise fail deep inside the backend with a shape error.
    /// This check fails closed at import time with the specific missing role.
    pub fn validate_required_tensors(map: &ModelExecutionMap) -> Result<()> {
        let mut has_embedding = false;
        let mut has_final_norm = false;
        let mut layers: BTreeMap<usize, HashSet<TensorRole>> = BTreeMap::new();

        for tensor in &map.tensors {
            match tensor.role {
                TensorRole::TokenEmbedding => has_embedding = true,
                TensorRole::FinalNorm => has_final_norm = true,
                _ => {}
            }
            if let Some(layer) = tensor.layer_index {
                layers.entry(layer).or_default().insert(tensor.role);
            }
        }

        if !has_embedding {
            return Err(ZoeError::InvalidExecutionMap(
                "model has no token embedding tensor (token_embd.weight)".into(),
            ));
        }
        if !has_final_norm {
            return Err(ZoeError::InvalidExecutionMap(
                "model has no final normalization tensor (output_norm.weight)".into(),
            ));
        }
        if layers.is_empty() {
            return Err(ZoeError::InvalidExecutionMap(
                "model has no transformer layer tensors".into(),
            ));
        }

        let expected_layers = layers.keys().next_back().map(|max| max + 1).unwrap_or(0);
        if layers.len() != expected_layers {
            return Err(ZoeError::InvalidExecutionMap(format!(
                "transformer layers are not contiguous: found {} distinct layers, highest index {}",
                layers.len(),
                expected_layers.saturating_sub(1)
            )));
        }

        for (layer, roles) in &layers {
            let has_attention = roles.contains(&TensorRole::AttentionQ)
                || roles.contains(&TensorRole::AttentionQkv);
            if !has_attention {
                return Err(ZoeError::InvalidExecutionMap(format!(
                    "layer {layer} has no query projection (attn_q.weight)"
                )));
            }
            if !roles.contains(&TensorRole::AttentionOutput) {
                return Err(ZoeError::InvalidExecutionMap(format!(
                    "layer {layer} has no attention output projection (attn_output.weight)"
                )));
            }
            let has_ffn = roles.contains(&TensorRole::FfnGate)
                || roles.contains(&TensorRole::FfnUp)
                || roles.contains(&TensorRole::FfnDown);
            if !has_ffn {
                return Err(ZoeError::InvalidExecutionMap(format!(
                    "layer {layer} has no feed-forward tensor"
                )));
            }
        }

        Ok(())
    }
}
