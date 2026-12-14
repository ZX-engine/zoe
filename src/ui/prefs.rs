//! Interface preferences.
//!
//! The desktop interface keeps two preferences of its own: the theme and the
//! language. They live in a small document next to the runtime settings, so
//! `data/runtime-settings.json` stays exactly as the backend defines it and
//! the interface preferences never reach the inference path.

use crate::core::{Result, ZoeError};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::i18n::Locale;

/// Default on-disk location of the interface preferences.
pub const DEFAULT_UI_PREFS_PATH: &str = "data/ui-preferences.json";

/// The theme the user selected.
///
/// `System` follows the Windows theme preference and is re-read whenever the
/// operating system reports a change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThemePreference {
    /// The dark theme.
    #[default]
    Dark,
    /// The light theme.
    Light,
    /// Follow the Windows theme preference.
    System,
}

impl ThemePreference {
    /// The stable wire name, also used as the persisted value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
            Self::System => "system",
        }
    }

    /// Parse a persisted or wire value. Unknown values fall back to the dark
    /// theme, which is the primary theme of the product.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            "system" => Some(Self::System),
            _ => None,
        }
    }
}

/// The preferences the interface owns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPreferences {
    /// The selected theme.
    pub theme: ThemePreference,
    /// The selected language.
    pub language: Locale,
}

impl UiPreferences {
    /// Read the preferences, falling back to the documented defaults.
    ///
    /// A missing file is not an error: a fresh installation uses the dark
    /// theme and English. A file that cannot be parsed is logged and replaced
    /// in memory by the defaults rather than preventing the interface from
    /// starting.
    pub fn load_or_default(path: &Path) -> Self {
        match Self::load(path) {
            Ok(preferences) => preferences,
            Err(error) => {
                tracing::warn!(
                    "interface preferences '{}' could not be used ({error}); starting with defaults",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Read and validate the preferences.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(ZoeError::Io(error)),
        };
        let preferences: Self = serde_json::from_slice(&bytes).map_err(|error| {
            ZoeError::Validation(format!(
                "interface preferences '{}' are not valid JSON: {error}",
                path.display()
            ))
        })?;
        Ok(preferences)
    }

    /// Atomically replace the preferences file.
    ///
    /// The payload is written to a temporary file in the same directory and
    /// then renamed over the destination, so a reader always sees a complete
    /// document.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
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
            .unwrap_or_else(|| "ui-preferences.json".into());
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
}
