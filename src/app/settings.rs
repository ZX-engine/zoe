//! Persisted runtime settings.
//!
//! Settings describe the *next* model load. They are validated before they are
//! accepted, written through a same-directory temporary file followed by an
//! atomic replace, and never applied to an already loaded backend (the
//! lifecycle rejects that, so the reported execution mode always matches the
//! running model).

use crate::core::{Result, ZoeError};
use crate::inference::{BackendRuntimeConfig, MIN_BACKEND_CONTEXT_LENGTH};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Default on-disk location, alongside `data/models.json`.
pub const DEFAULT_SETTINGS_PATH: &str = "data/runtime-settings.json";

/// Root document of `data/runtime-settings.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeSettings {
    pub backend: BackendRuntimeConfig,
}

impl RuntimeSettings {
    pub fn from_backend(backend: BackendRuntimeConfig) -> Self {
        Self { backend }
    }

    pub fn validate(&self) -> Result<()> {
        self.backend.validate()?;
        // A context smaller than the backend minimum can never load, so reject
        // it instead of persisting a value that is guaranteed to fail later.
        if let Some(context) = self.backend.context_length {
            if context < MIN_BACKEND_CONTEXT_LENGTH {
                return Err(ZoeError::Validation(format!(
                    "context length {context} is below the minimum {MIN_BACKEND_CONTEXT_LENGTH}"
                )));
            }
        }
        Ok(())
    }

    /// Read and validate settings.
    ///
    /// A missing file is not an error: a fresh installation uses the
    /// documented defaults. A file that exists but cannot be parsed or fails
    /// validation is an error; callers that must keep serving (startup) use
    /// [`Self::load_or_default`] and log the fallback instead.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(ZoeError::Io(error)),
        };
        let settings: Self = serde_json::from_slice(&bytes).map_err(|error| {
            ZoeError::Validation(format!(
                "runtime settings '{}' are not valid JSON: {error}",
                path.display()
            ))
        })?;
        settings.validate()?;
        Ok(settings)
    }

    /// Load settings for startup, falling back to safe defaults on any error.
    ///
    /// The fallback is logged with the real reason; it is never silent.
    pub fn load_or_default(path: &Path) -> Self {
        match Self::load(path) {
            Ok(settings) => settings,
            Err(error) => {
                tracing::warn!(
                    "runtime settings '{}' could not be used ({error}); starting with defaults",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Atomically replace the settings file.
    ///
    /// The payload is written and synced to a temporary file in the same
    /// directory, then renamed over the destination. `std::fs::rename` uses
    /// `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` on Windows, so a reader
    /// sees either the previous complete file or the new complete file.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(directory)?;

        let payload = serde_json::to_vec_pretty(self)?;
        let unique = format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        );
        let file_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "runtime-settings.json".into());
        let temporary: PathBuf = directory.join(format!(".{file_name}.{unique}.tmp"));

        let write_result = (|| -> Result<()> {
            let mut file = std::fs::File::create(&temporary)?;
            file.write_all(&payload)?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temporary);
            return Err(error);
        }
        if let Err(error) = std::fs::rename(&temporary, path) {
            let _ = std::fs::remove_file(&temporary);
            return Err(ZoeError::Io(error));
        }
        Ok(())
    }

    /// Save to the documented default location.
    pub fn save_default(&self) -> Result<()> {
        self.save_atomic(Path::new(DEFAULT_SETTINGS_PATH))
    }
}
