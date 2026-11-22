use crate::core::{ByteSize, Result, ZoeError};

pub struct BoundedBufferPool {
    max_capacity_bytes: usize,
    current_allocated_bytes: usize,
}

impl BoundedBufferPool {
    pub fn new(max_capacity_bytes: usize) -> Self {
        Self {
            max_capacity_bytes,
            current_allocated_bytes: 0,
        }
    }

    pub fn allocate_buffer(&mut self, size_bytes: usize) -> Result<Vec<u8>> {
        if self.current_allocated_bytes + size_bytes > self.max_capacity_bytes {
            return Err(ZoeError::MemoryBudgetExceeded {
                required: (self.current_allocated_bytes + size_bytes) as u64,
                limit: self.max_capacity_bytes as u64,
            });
        }
        self.current_allocated_bytes += size_bytes;
        Ok(vec![0u8; size_bytes])
    }

    pub fn release_buffer(&mut self, size_bytes: usize) {
        self.current_allocated_bytes = self.current_allocated_bytes.saturating_sub(size_bytes);
    }

    pub fn available_capacity(&self) -> ByteSize {
        ByteSize::from_bytes((self.max_capacity_bytes - self.current_allocated_bytes) as u64)
    }

    pub fn allocated_bytes(&self) -> ByteSize {
        ByteSize::from_bytes(self.current_allocated_bytes as u64)
    }
}
