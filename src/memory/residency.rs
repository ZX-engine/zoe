use crate::core::ByteSize;
use std::collections::{HashMap, HashSet, VecDeque};

/// Tracks which execution groups currently have their weights resident and
/// accounts for the bytes those groups occupy.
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

/// A single residency group whose weight bytes are currently held in memory.
#[derive(Debug)]
struct ResidentGroup {
    data: Vec<u8>,
}

/// Why a residency group could not be admitted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResidencyError {
    #[error(
        "residency group {group_index} needs {group_bytes} bytes, which exceeds the {budget_bytes}-byte cache budget"
    )]
    GroupExceedsBudget {
        group_index: usize,
        group_bytes: u64,
        budget_bytes: u64,
    },
    #[error(
        "residency group {group_index} declared {declared_bytes} bytes but supplied {actual_bytes} bytes"
    )]
    SizeMismatch {
        group_index: usize,
        declared_bytes: u64,
        actual_bytes: u64,
    },
    #[error("residency group {group_index} is already resident")]
    AlreadyResident { group_index: usize },
}

/// A bounded, deterministic weight cache keyed by residency-group index.
///
/// This is ZOE's own residency accounting. It is deliberately not used by the
/// native llama.cpp backend, which maps the complete GGUF with `use_mmap=true`
/// and lets the operating system page it. P3-03 exercises this cache through
/// `MultiShardModelSource` and `BoundedBufferPool` so that eviction, byte
/// accounting, and chunked reads are verified against the real GGUF without
/// claiming that native inference performs SSD streaming.
///
/// The cache owns the group buffers. `make_room` evicts least-recently-admitted
/// groups and returns their buffers so the caller can release them to the
/// buffer pool; `insert` then takes ownership of the newly read buffer. This
/// keeps peak allocation at one incoming group plus the groups that fit the
/// budget, with no hidden copies.
#[derive(Debug, Default)]
pub struct WeightResidencyCache {
    budget_bytes: u64,
    groups: HashMap<usize, ResidentGroup>,
    order: VecDeque<usize>,
    allocated_bytes: u64,
    peak_allocated_bytes: u64,
    admissions_total: u64,
    evictions_total: u64,
    rejected_total: u64,
}

impl WeightResidencyCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            ..Self::default()
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn allocated_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.allocated_bytes)
    }

    pub fn peak_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.peak_allocated_bytes)
    }

    pub fn resident_count(&self) -> usize {
        self.groups.len()
    }

    pub fn admissions_total(&self) -> u64 {
        self.admissions_total
    }

    pub fn evictions_total(&self) -> u64 {
        self.evictions_total
    }

    pub fn rejected_total(&self) -> u64 {
        self.rejected_total
    }

    pub fn is_resident(&self, group_index: usize) -> bool {
        self.groups.contains_key(&group_index)
    }

    pub fn resident_order(&self) -> Vec<usize> {
        self.order.iter().copied().collect()
    }

    pub fn get(&self, group_index: usize) -> Option<&[u8]> {
        self.groups
            .get(&group_index)
            .map(|group| group.data.as_slice())
    }

    /// Evict least-recently-admitted groups until `incoming_bytes` fits.
    ///
    /// Returns the evicted `(group_index, buffer)` pairs in eviction order so
    /// the caller can return the buffers to its pool. A group that is already
    /// resident still counts against the budget; callers should check
    /// [`Self::is_resident`] before reading it again.
    pub fn make_room(
        &mut self,
        group_index: usize,
        incoming_bytes: u64,
    ) -> Result<Vec<(usize, Vec<u8>)>, ResidencyError> {
        if incoming_bytes > self.budget_bytes {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(ResidencyError::GroupExceedsBudget {
                group_index,
                group_bytes: incoming_bytes,
                budget_bytes: self.budget_bytes,
            });
        }
        let mut evicted = Vec::new();
        while self.allocated_bytes.saturating_add(incoming_bytes) > self.budget_bytes {
            let Some(group_index) = self.order.pop_front() else {
                break;
            };
            if let Some(group) = self.groups.remove(&group_index) {
                self.allocated_bytes = self.allocated_bytes.saturating_sub(group.data.len() as u64);
                self.evictions_total = self.evictions_total.saturating_add(1);
                evicted.push((group_index, group.data));
            }
        }
        Ok(evicted)
    }

    /// Insert a group that has already been made room for.
    pub fn insert(
        &mut self,
        group_index: usize,
        declared_bytes: u64,
        data: Vec<u8>,
    ) -> Result<(), ResidencyError> {
        let actual_bytes = data.len() as u64;
        if actual_bytes != declared_bytes {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(ResidencyError::SizeMismatch {
                group_index,
                declared_bytes,
                actual_bytes,
            });
        }
        if self.groups.contains_key(&group_index) {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(ResidencyError::AlreadyResident { group_index });
        }
        if self.allocated_bytes.saturating_add(actual_bytes) > self.budget_bytes {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(ResidencyError::GroupExceedsBudget {
                group_index,
                group_bytes: actual_bytes,
                budget_bytes: self.budget_bytes,
            });
        }
        self.allocated_bytes = self.allocated_bytes.saturating_add(actual_bytes);
        if self.allocated_bytes > self.peak_allocated_bytes {
            self.peak_allocated_bytes = self.allocated_bytes;
        }
        self.order.push_back(group_index);
        self.groups.insert(group_index, ResidentGroup { data });
        self.admissions_total = self.admissions_total.saturating_add(1);
        Ok(())
    }

    /// Evict one group and return its buffer.
    pub fn evict(&mut self, group_index: usize) -> Option<Vec<u8>> {
        let group = self.groups.remove(&group_index)?;
        self.order.retain(|index| *index != group_index);
        self.allocated_bytes = self.allocated_bytes.saturating_sub(group.data.len() as u64);
        self.evictions_total = self.evictions_total.saturating_add(1);
        Some(group.data)
    }

    /// Evict every resident group and return the buffers.
    pub fn drain(&mut self) -> Vec<(usize, Vec<u8>)> {
        let mut drained = Vec::with_capacity(self.groups.len());
        while let Some(group_index) = self.order.pop_front() {
            if let Some(group) = self.groups.remove(&group_index) {
                self.allocated_bytes = self.allocated_bytes.saturating_sub(group.data.len() as u64);
                self.evictions_total = self.evictions_total.saturating_add(1);
                drained.push((group_index, group.data));
            }
        }
        // Defensive: the order and map are maintained together, but never leak
        // a buffer if they ever diverge.
        for (group_index, group) in self.groups.drain() {
            self.evictions_total = self.evictions_total.saturating_add(1);
            drained.push((group_index, group.data));
        }
        self.order.clear();
        self.allocated_bytes = 0;
        drained
    }
}
