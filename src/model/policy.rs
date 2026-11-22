use crate::core::{Result, ZoeError};

/// Test-stage parameter ceiling.
///
/// This is deliberately a policy object rather than a constant baked into the
/// runtime. The current stage permits at most 1,000,000,000 parameters; a later
/// stage can supply a different policy without changing model parsing or
/// execution code.
#[derive(Debug, Clone)]
pub struct ModelImportPolicy {
    pub stage_label: String,
    pub max_parameters: Option<u64>,
}

impl ModelImportPolicy {
    pub fn test_stage_1b() -> Self {
        Self {
            stage_label: "test-stage-1b".into(),
            max_parameters: Some(1_000_000_000),
        }
    }

    pub fn unrestricted() -> Self {
        Self {
            stage_label: "unrestricted".into(),
            max_parameters: None,
        }
    }

    pub fn enforce(&self, parameter_count: u64) -> Result<()> {
        if parameter_count == 0 {
            return Err(ZoeError::Validation(
                "parameter count is unknown or zero; refusing to import (fail closed)".into(),
            ));
        }
        if let Some(limit) = self.max_parameters {
            if parameter_count > limit {
                return Err(ZoeError::Validation(format!(
                    "model has {} parameters, exceeding the {} policy limit of {}",
                    parameter_count, self.stage_label, limit
                )));
            }
        }
        Ok(())
    }
}

impl Default for ModelImportPolicy {
    fn default() -> Self {
        Self::test_stage_1b()
    }
}
