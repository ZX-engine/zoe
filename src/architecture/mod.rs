pub mod adapter;
pub mod registry;

pub use adapter::{
    ArchitectureAdapter, GenericTransformerAdapter, LlamaAdapter, Qwen2Adapter, TensorRole,
};
pub use registry::ArchitectureRegistry;
