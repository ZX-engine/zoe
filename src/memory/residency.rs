use crate::core::ByteSize;
use std::collections::HashSet;

#[derive(Debug, Default)]
pub struct ResidencyTracker {
    resident_groups: HashSet<usize>,
    allocated_weight_bytes: u64,
    peak_allocated_bytes: u64,
}

impl ResidencyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mark_resident(&mut self, group_index: usize, group_bytes: u64) {
        if self.resident_groups.insert(group_index) {
            self.allocated_weight_bytes += group_bytes;
            if self.allocated_weight_bytes > self.peak_allocated_bytes {
                self.peak_allocated_bytes = self.allocated_weight_bytes;
            }
        }
    }

    pub fn mark_evicted(&mut self, group_index: usize, group_bytes: u64) {
        if self.resident_groups.remove(&group_index) {
            self.allocated_weight_bytes = self.allocated_weight_bytes.saturating_sub(group_bytes);
        }
    }

    pub fn is_resident(&self, group_index: usize) -> bool {
        self.resident_groups.contains(&group_index)
    }

    pub fn allocated_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.allocated_weight_bytes)
    }

    pub fn peak_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.peak_allocated_bytes)
    }

    pub fn clear(&mut self) {
        self.resident_groups.clear();
        self.allocated_weight_bytes = 0;
    }
}
