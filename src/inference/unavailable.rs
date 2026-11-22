use super::backend::{BackendStatus, InferenceBackend};
use crate::core::{Result, ZoeError};
use crate::mapping::ModelExecutionMap;

pub struct UnavailableBackend {
    reason: String,
}

impl Default for UnavailableBackend {
    fn default() -> Self {
        Self::new(
            "Phase 1 Runtime Foundation: Inference backend is not attached. Real model execution and weight streaming will be implemented in Phase 2.",
        )
    }
}

impl UnavailableBackend {
    pub fn new<S: Into<String>>(reason: S) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl InferenceBackend for UnavailableBackend {
    fn name(&self) -> &str {
        "unavailable_backend"
    }

    fn status(&self) -> BackendStatus {
        BackendStatus::Unavailable(self.reason.clone())
    }

    fn load_model(&mut self, _map: &ModelExecutionMap) -> Result<()> {
        Err(ZoeError::InferenceUnavailable(format!(
            "Cannot load model into unavailable backend: {}",
            self.reason
        )))
    }

    fn forward_step(&mut self, _token: u32) -> Result<Vec<f32>> {
        Err(ZoeError::InferenceUnavailable(format!(
            "Cannot execute forward step: {}",
            self.reason
        )))
    }

    fn unload(&mut self) -> Result<()> {
        Ok(())
    }
}
