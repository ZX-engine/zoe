use super::adapter::{ArchitectureAdapter, GenericTransformerAdapter, LlamaAdapter, Qwen2Adapter};
use std::sync::Arc;

pub struct ArchitectureRegistry {
    adapters: Vec<Arc<dyn ArchitectureAdapter>>,
}

impl Default for ArchitectureRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ArchitectureRegistry {
    pub fn new() -> Self {
        Self {
            adapters: vec![
                Arc::new(Qwen2Adapter),
                Arc::new(LlamaAdapter),
                Arc::new(GenericTransformerAdapter),
            ],
        }
    }

    pub fn find_adapter(&self, arch_name: &str) -> Arc<dyn ArchitectureAdapter> {
        let normalized = arch_name.to_lowercase();
        for adapter in &self.adapters {
            if adapter.architecture_name() == normalized {
                return Arc::clone(adapter);
            }
        }
        // Fallback to generic adapter
        Arc::new(GenericTransformerAdapter)
    }
}
