use super::residency::ResidencyTracker;

#[derive(Debug, Default)]
pub struct SequentialEvictionPolicy;

impl SequentialEvictionPolicy {
    pub fn new() -> Self {
        Self
    }

    /// When advancing to target_group, evict previous groups that are no longer needed
    pub fn evict_before(
        &self,
        tracker: &mut ResidencyTracker,
        current_group: usize,
        group_sizes: &[u64],
    ) {
        for prev in 0..current_group {
            if tracker.is_resident(prev) {
                let size = group_sizes.get(prev).copied().unwrap_or(0);
                tracker.mark_evicted(prev, size);
            }
        }
    }
}
