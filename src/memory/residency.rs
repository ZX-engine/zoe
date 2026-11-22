use crate::core::ByteSize;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Default)]
pub struct ResidencyTracker {
    resident_groups: HashSet<usize>,
    /// Residency order, oldest first. Eviction consumes this order so the
    /// least recently loaded group leaves first.
    resident_order: Vec<usize>,
    allocated_weight_bytes: u64,
    peak_allocated_bytes: u64,
}

impl ResidencyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_resident(&mut self, group_index: usize, group_bytes: u64) {
        if self.resident_groups.insert(group_index) {
            self.resident_order.push(group_index);
            self.allocated_weight_bytes = self.allocated_weight_bytes.saturating_add(group_bytes);
            if self.allocated_weight_bytes > self.peak_allocated_bytes {
                self.peak_allocated_bytes = self.allocated_weight_bytes;
            }
        }
    }

    pub fn mark_evicted(&mut self, group_index: usize, group_bytes: u64) {
        if self.resident_groups.remove(&group_index) {
            self.resident_order.retain(|index| *index != group_index);
            self.allocated_weight_bytes = self.allocated_weight_bytes.saturating_sub(group_bytes);
        }
    }

    /// Evict oldest resident groups until the allocation fits the budget.
    ///
    /// Returns the evicted group indices in eviction order. `group_bytes` must
    /// describe the byte size each resident group was admitted with.
    pub fn evict_until_within_budget(
        &mut self,
        budget_bytes: u64,
        group_bytes: &HashMap<usize, u64>,
    ) -> Vec<usize> {
        let mut evicted = Vec::new();
        while self.allocated_weight_bytes > budget_bytes {
            let Some(group_index) = self.resident_order.first().copied() else {
                break;
            };
            let bytes = group_bytes.get(&group_index).copied().unwrap_or(0);
            self.mark_evicted(group_index, bytes);
            evicted.push(group_index);
        }
        evicted
    }

    pub fn is_resident(&self, group_index: usize) -> bool {
        self.resident_groups.contains(&group_index)
    }

    pub fn resident_count(&self) -> usize {
        self.resident_groups.len()
    }

    pub fn resident_order(&self) -> &[usize] {
        &self.resident_order
    }

    pub fn allocated_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.allocated_weight_bytes)
    }

    pub fn peak_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.peak_allocated_bytes)
    }

    pub fn clear(&mut self) {
        self.resident_groups.clear();
        self.resident_order.clear();
        self.allocated_weight_bytes = 0;
    }
}
