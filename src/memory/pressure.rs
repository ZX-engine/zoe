use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryPressureLevel {
    Normal,
    Moderate,
    Critical,
    Unknown,
}

impl fmt::Display for MemoryPressureLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normal => write!(f, "Normal"),
            Self::Moderate => write!(f, "Moderate"),
            Self::Critical => write!(f, "Critical"),
            Self::Unknown => write!(f, "N/A"),
        }
    }
}

pub struct MemoryPressureMonitor {
    moderate_threshold_percent: u32,
    critical_threshold_percent: u32,
}

impl Default for MemoryPressureMonitor {
    fn default() -> Self {
        Self {
            moderate_threshold_percent: 80,
            critical_threshold_percent: 90,
        }
    }
}

impl MemoryPressureMonitor {
    pub fn new(moderate_threshold_percent: u32, critical_threshold_percent: u32) -> Self {
        Self {
            moderate_threshold_percent,
            critical_threshold_percent,
        }
    }

    pub fn evaluate(&self, memory_load_percent: Option<u32>) -> MemoryPressureLevel {
        match memory_load_percent {
            Some(load) => {
                if load >= self.critical_threshold_percent {
                    MemoryPressureLevel::Critical
                } else if load >= self.moderate_threshold_percent {
                    MemoryPressureLevel::Moderate
                } else {
                    MemoryPressureLevel::Normal
                }
            }
            None => MemoryPressureLevel::Unknown,
        }
    }
}
