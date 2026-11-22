use super::schema::ModelExecutionMap;
use crate::core::{Result, ZoeError};
use std::collections::HashSet;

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
}
