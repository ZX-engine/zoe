use thiserror::Error;

#[derive(Error, Debug)]
pub enum ZoeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("TOML deserialization error: {0}")]
    TomlDe(#[from] toml::de::Error),

    #[error("GGUF parser error: {0}")]
    Gguf(String),

    #[error("Unsupported model architecture: {0}")]
    UnsupportedArchitecture(String),

    #[error("Invalid execution map: {0}")]
    InvalidExecutionMap(String),

    #[error("Memory budget exceeded: required {required} bytes, budget limit is {limit} bytes")]
    MemoryBudgetExceeded { required: u64, limit: u64 },

    #[error("Inference unavailable in Phase 1: {0}")]
    InferenceUnavailable(String),

    #[error("Operation cancelled: {0}")]
    Cancelled(String),

    #[error("Network error: {0}")]
    Network(String),

    #[error("Model not found in registry: {0}")]
    ModelNotFound(String),

    #[error("Hardware telemetry detection failed: {0}")]
    HardwareDetectionFailed(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("Validation failed: {0}")]
    Validation(String),
}

pub type Result<T> = std::result::Result<T, ZoeError>;
