use crate::mapping::ModelExecutionMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamStep {
    PrefetchGroup(usize),
    LoadGroup(usize),
    ExecuteGroup(usize),
    EvictGroup(usize),
}

pub struct StreamingPlanner;

impl StreamingPlanner {
    pub fn plan_forward_pass(map: &ModelExecutionMap) -> Vec<StreamStep> {
        let mut steps = Vec::new();
        let total_groups = map.execution_groups.len();

        for i in 0..total_groups {
            // Trigger prefetch for next group if available
            if i + 1 < total_groups {
                steps.push(StreamStep::PrefetchGroup(i + 1));
            }

            // Ensure current group is loaded
            steps.push(StreamStep::LoadGroup(i));

            // Execute current group
            steps.push(StreamStep::ExecuteGroup(i));

            // Evict current group once completed (unless it's needed again or tied)
            steps.push(StreamStep::EvictGroup(i));
        }

        steps
    }
}
