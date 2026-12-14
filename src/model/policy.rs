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
    /// When set, only a model whose combined shard fingerprint matches this
    /// value may be imported. This scopes a temporary ceiling exception to one
    /// explicitly authorized artifact instead of raising the global limit.
    pub authorized_fingerprint: Option<String>,
}

impl ModelImportPolicy {
    pub fn test_stage_1b() -> Self {
        Self {
            stage_label: "test-stage-1b".into(),
            max_parameters: Some(1_000_000_000),
            authorized_fingerprint: None,
        }
    }

    pub fn unrestricted() -> Self {
        Self {
            stage_label: "unrestricted".into(),
            max_parameters: None,
            authorized_fingerprint: None,
        }
    }

    /// Policy for the explicitly authorized Phase 5 Qwen2.5-14B test only.
    ///
    /// The parameter ceiling is wide enough for this artifact and the
    /// fingerprint pins the import to the exact shard set supplied for the
    /// test. It is not a general large-model allowance.
    pub fn phase5_authorized_14b(fingerprint: &str) -> Self {
        Self {
            stage_label: "phase5-authorized-14b".into(),
            max_parameters: Some(16_000_000_000),
            authorized_fingerprint: Some(fingerprint.to_ascii_lowercase()),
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

    /// Apply the ceiling and, when present, the artifact fingerprint pin.
    pub fn enforce_identity(&self, parameter_count: u64, fingerprint: &str) -> Result<()> {
        self.enforce(parameter_count)?;
        if let Some(expected) = &self.authorized_fingerprint {
            if expected.trim().is_empty() {
                return Err(ZoeError::Validation(
                    "authorized fingerprint policy is empty; refusing to import".into(),
                ));
            }
            if !expected.eq_ignore_ascii_case(fingerprint) {
                return Err(ZoeError::Validation(format!(
                    "model fingerprint {fingerprint} does not match the authorized {} artifact",
                    self.stage_label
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_still_rejects_the_14b_parameter_count() {
        let policy = ModelImportPolicy::test_stage_1b();
        assert!(policy.enforce_identity(14_766_000_000, "any").is_err());
    }

    #[test]
    fn phase5_policy_is_scoped_to_the_authorized_fingerprint() {
        let policy = ModelImportPolicy::phase5_authorized_14b("AbCdEf");
        assert_eq!(policy.stage_label, "phase5-authorized-14b");
        assert!(policy.enforce_identity(14_766_000_000, "abcdef").is_ok());
        assert!(policy.enforce_identity(14_766_000_000, "ABCDEF").is_ok());
        assert!(policy.enforce_identity(14_766_000_000, "deadbeef").is_err());
        assert!(policy.enforce_identity(20_000_000_000, "abcdef").is_err());
    }

    #[test]
    fn empty_authorized_fingerprint_fails_closed() {
        let policy = ModelImportPolicy::phase5_authorized_14b("   ");
        assert!(policy.enforce_identity(14_766_000_000, "").is_err());
    }
}
