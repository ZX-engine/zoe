use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeState {
    Starting,
    Initializing,
    Ready,
    Degraded,
    Stopping,
    Stopped,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsystemStatus {
    pub name: String,
    pub ready: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemReadiness {
    pub state: RuntimeState,
    pub hardware_detected: bool,
    pub registry_ready: bool,
    pub api_listening: bool,
    pub inference_backend_ready: bool,
    pub inference_message: String,
    pub subsystems: Vec<SubsystemStatus>,
}

impl Default for SystemReadiness {
    fn default() -> Self {
        Self {
            state: RuntimeState::Starting,
            hardware_detected: false,
            registry_ready: false,
            api_listening: false,
            inference_backend_ready: false,
            inference_message: "Inference backend unavailable in Phase 1 foundation".into(),
            subsystems: Vec::new(),
        }
    }
}
