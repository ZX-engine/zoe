use crate::core::Result;
use crate::mapping::ModelExecutionMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendStatus {
    Unloaded,
    Ready,
    Busy,
    Error(String),
    Unavailable(String),
}

pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &str;
    fn status(&self) -> BackendStatus;
    fn load_model(&mut self, map: &ModelExecutionMap) -> Result<()>;
    fn forward_step(&mut self, token: u32) -> Result<Vec<f32>>;
    fn unload(&mut self) -> Result<()>;
}
