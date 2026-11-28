//! Phase 4: persistent backend settings and honest storage classification.

use std::path::PathBuf;
use zoe::app::RuntimeSettings;
use zoe::hardware::storage::StorageMediaType;
use zoe::hardware::StorageInfo;
use zoe::inference::{BackendMode, BackendRuntimeConfig};

fn scratch_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from("target")
        .join("p4-settings-tests")
        .join(format!("{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory must be creatable");
    dir
}

#[test]
fn test_p4_settings_round_trip_and_atomic_replace() {
    let dir = scratch_dir("round-trip");
    let path = dir.join("runtime-settings.json");

    let first = RuntimeSettings::from_backend(BackendRuntimeConfig {
        mode: BackendMode::Streaming,
        context_length: Some(1024),
        resident_budget_bytes: 192 * 1024 * 1024,
        kv_budget_bytes: 64 * 1024 * 1024,
        pin_output_head: true,
        allow_fallback: false,
        threads: Some(2),
    });
    first.save_atomic(&path).expect("first save");
    assert_eq!(
        RuntimeSettings::load(&path).expect("first load"),
        first,
        "saved settings must round-trip exactly"
    );

    let second = RuntimeSettings::from_backend(BackendRuntimeConfig {
        mode: BackendMode::NativeMmap,
        context_length: None,
        resident_budget_bytes: 256 * 1024 * 1024,
        kv_budget_bytes: 128 * 1024 * 1024,
        pin_output_head: false,
        allow_fallback: true,
        threads: None,
    });
    second.save_atomic(&path).expect("replacement save");
    assert_eq!(
        RuntimeSettings::load(&path).expect("replacement load"),
        second,
        "the replacement must be complete, never a partial merge"
    );

    // Only the settings file remains: the temporary file was renamed.
    let entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("scratch directory must be readable")
        .map(|entry| entry.expect("directory entry").file_name())
        .collect();
    assert_eq!(entries.len(), 1, "unexpected leftover files: {entries:?}");
    assert_eq!(entries[0], "runtime-settings.json");

    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn test_p4_settings_missing_and_malformed_files_are_handled_explicitly() {
    let dir = scratch_dir("malformed");
    let missing = dir.join("missing.json");
    assert_eq!(
        RuntimeSettings::load(&missing).expect("a missing file means defaults"),
        RuntimeSettings::default()
    );

    let malformed = dir.join("malformed.json");
    std::fs::write(&malformed, b"{ this is not json").expect("write malformed file");
    let error = RuntimeSettings::load(&malformed).expect_err("malformed JSON must be rejected");
    assert!(
        error.to_string().contains("not valid JSON"),
        "unexpected error: {error}"
    );
    // Startup keeps serving with documented defaults and logs the reason.
    assert_eq!(
        RuntimeSettings::load_or_default(&malformed),
        RuntimeSettings::default()
    );

    // Well-formed JSON with an unsafe value is still rejected.
    let invalid = dir.join("invalid.json");
    std::fs::write(
        &invalid,
        br#"{"backend":{"mode":"streaming","resident_budget_bytes":0}}"#,
    )
    .expect("write invalid file");
    let error = RuntimeSettings::load(&invalid).expect_err("invalid values must be rejected");
    assert!(
        error.to_string().contains("resident budget"),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn test_p4_backend_config_validation_and_wire_names() {
    let defaults = BackendRuntimeConfig::default();
    defaults.validate().expect("documented defaults are valid");

    for (field, config) in [
        (
            "resident budget",
            BackendRuntimeConfig {
                resident_budget_bytes: 0,
                ..defaults.clone()
            },
        ),
        (
            "KV budget",
            BackendRuntimeConfig {
                kv_budget_bytes: 0,
                ..defaults.clone()
            },
        ),
        (
            "context length",
            BackendRuntimeConfig {
                context_length: Some(64),
                ..defaults.clone()
            },
        ),
        (
            "context length",
            BackendRuntimeConfig {
                context_length: Some(32_769),
                ..defaults.clone()
            },
        ),
        (
            "thread count",
            BackendRuntimeConfig {
                threads: Some(0),
                ..defaults.clone()
            },
        ),
        (
            "thread count",
            BackendRuntimeConfig {
                threads: Some(257),
                ..defaults.clone()
            },
        ),
    ] {
        let error = config
            .validate()
            .expect_err(&format!("{field} must be rejected"));
        assert!(
            error.to_string().contains(field),
            "expected '{field}' in {error}"
        );
    }

    // Wire names are exact and stable for the API and settings file.
    assert_eq!(BackendMode::Auto.as_str(), "auto");
    assert_eq!(BackendMode::NativeMmap.as_str(), "native_mmap");
    assert_eq!(BackendMode::Streaming.as_str(), "streaming");
    for (raw, expected) in [
        ("auto", BackendMode::Auto),
        ("native_mmap", BackendMode::NativeMmap),
        ("streaming", BackendMode::Streaming),
    ] {
        assert_eq!(BackendMode::parse(raw), Some(expected));
    }
    assert_eq!(BackendMode::parse("turbo"), None);

    // A partial JSON document keeps documented defaults for omitted fields.
    let partial: BackendRuntimeConfig =
        serde_json::from_str(r#"{"mode":"streaming"}"#).expect("partial settings are accepted");
    assert_eq!(partial.mode, BackendMode::Streaming);
    assert_eq!(
        partial.resident_budget_bytes,
        defaults.resident_budget_bytes
    );
    assert_eq!(partial.kv_budget_bytes, defaults.kv_budget_bytes);
    assert!(partial.pin_output_head);
    assert!(!partial.allow_fallback);

    let serialized = serde_json::to_string(&partial).expect("settings serialize");
    assert!(serialized.contains("\"mode\":\"streaming\""));
}

#[test]
fn test_p4_storage_media_classification_matches_reported_property() {
    let current = std::env::current_dir().expect("current directory");
    let info = StorageInfo::query_for_path(&current);
    assert!(!info.mount_point.as_os_str().is_empty());

    match info.media_type {
        StorageMediaType::Hdd => {
            assert_eq!(info.incurs_seek_penalty, Some(true));
            assert!(info.display_media().starts_with("HDD"));
        }
        StorageMediaType::Ssd => {
            assert_eq!(info.incurs_seek_penalty, Some(false));
            assert!(info.display_media().starts_with("SSD"));
        }
        StorageMediaType::Unknown => {
            assert!(
                info.incurs_seek_penalty.is_none() || info.physical_disk_number.is_none(),
                "an unknown class must not carry a contradictory seek-penalty claim"
            );
            assert!(info.display_media().starts_with("Unknown"));
        }
    }

    // The classification function never invents a value.
    assert_eq!(
        StorageMediaType::from_seek_penalty(Some(true)),
        StorageMediaType::Hdd
    );
    assert_eq!(
        StorageMediaType::from_seek_penalty(Some(false)),
        StorageMediaType::Ssd
    );
    assert_eq!(
        StorageMediaType::from_seek_penalty(None),
        StorageMediaType::Unknown
    );
}
