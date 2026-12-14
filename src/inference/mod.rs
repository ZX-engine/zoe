pub mod backend;
pub mod lifecycle;
#[cfg(zoe_native_available)]
pub mod native;
#[cfg(zoe_native_available)]
pub mod selecting;
#[cfg(zoe_native_available)]
pub mod streaming;
pub mod streaming_stats;
pub mod unavailable;

pub use backend::{
    BackendMode, BackendRuntimeConfig, BackendStatus, ChatMessage, ExecutionMode, GenerationParams,
    GenerationResult, InferenceBackend, LoadedModelMetrics, MAX_BACKEND_CONTEXT_LENGTH,
    MAX_BACKEND_THREADS, MAX_STREAMING_BUDGET_BYTES, MIN_BACKEND_CONTEXT_LENGTH,
    MIN_STREAMING_BUDGET_BYTES, NATIVE_BACKEND_COMPILED,
};
pub use lifecycle::BackendLifecycle;
pub use streaming_stats::{StreamingInfo, StreamingStats, StreamingTelemetry};
pub use unavailable::UnavailableBackend;
