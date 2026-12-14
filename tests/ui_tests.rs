//! Tests for the ZOE desktop interface.
//!
//! The interface is verified in three layers: the localisation catalogue, the
//! theme and preference engine, and the published runtime view. Every
//! assertion is made against real data; nothing here fabricates a value the
//! runtime would not produce.

use std::collections::BTreeSet;
use std::path::PathBuf;

use zoe::ui::i18n::Locale;
use zoe::ui::prefs::{ThemePreference, UiPreferences};
use zoe::ui::view_state::{
    build_model_entry, format_bytes, format_millis, format_parameters, format_uptime, resolve_dark,
};
use zoe::ui::UiStrings;

// ---------------------------------------------------------------------------
// Localisation
// ---------------------------------------------------------------------------

/// Every catalogue entry has a wording in English.
#[test]
fn english_catalogue_is_complete() {
    let catalogue = UiStrings::english();
    let mut empty = Vec::new();
    for (key, value) in catalogue_entries(&catalogue) {
        if value.trim().is_empty() {
            empty.push(key);
        }
    }
    assert!(empty.is_empty(), "empty English wording: {empty:?}");
}

/// Every catalogue entry has a wording in Arabic.
#[test]
fn arabic_catalogue_is_complete() {
    let catalogue = UiStrings::arabic();
    let mut empty = Vec::new();
    for (key, value) in catalogue_entries(&catalogue) {
        if value.trim().is_empty() {
            empty.push(key);
        }
    }
    assert!(empty.is_empty(), "empty Arabic wording: {empty:?}");
}

/// The two catalogues describe the same set of keys.
#[test]
fn both_catalogues_have_the_same_keys() {
    let english: BTreeSet<String> = catalogue_entries(&UiStrings::english())
        .into_iter()
        .map(|(key, _)| key)
        .collect();
    let arabic: BTreeSet<String> = catalogue_entries(&UiStrings::arabic())
        .into_iter()
        .map(|(key, _)| key)
        .collect();
    assert_eq!(english, arabic, "the catalogues disagree about the keys");
}

/// The Arabic catalogue really is Arabic: it must contain Arabic script.
#[test]
fn arabic_catalogue_uses_arabic_script() {
    let catalogue = UiStrings::arabic();
    let mut without_arabic = Vec::new();
    for (key, value) in catalogue_entries(&catalogue) {
        // The language codes are intentionally not translated. The product
        // name is a brand, not translated either.
        if key == "language_code_en" || key == "language_code_ar" || key == "app_name" {
            continue;
        }
        if !value
            .chars()
            .any(|c| ('\u{0600}'..='\u{06FF}').contains(&c))
        {
            without_arabic.push(key);
        }
    }
    assert!(
        without_arabic.is_empty(),
        "these entries carry no Arabic wording: {without_arabic:?}"
    );
}

/// The generated key list is in step with the Rust catalogue.
///
/// `ui/strings.slint` is generated from `src/ui/i18n.rs`. When the two drift
/// apart, the interface would show a blank label, so the drift is caught here
/// instead of at runtime.
#[test]
fn generated_string_keys_match_the_catalogue() {
    let root = repository_root();
    let catalogue = std::fs::read_to_string(root.join("src/ui/i18n.rs"))
        .expect("the catalogue source must be readable");
    let generated =
        std::fs::read_to_string(root.join("ui/strings.slint")).expect("the key list must exist");

    // Restrict extraction to the catalogue!{} block, as the generator does in
    // parse_entries, so `=>` arms elsewhere in the file (e.g. `_ => None`) are
    // not picked up as catalogue keys.
    let block_start = catalogue
        .find("catalogue! {")
        .expect("the catalogue block must exist");
    let block_end = catalogue[block_start..]
        .find("\n}\n")
        .or_else(|| catalogue[block_start..].find("\n}\r\n"))
        .expect("the catalogue block must be terminated")
        + block_start;
    let catalogue_block = &catalogue[block_start..block_end];

    let catalogue_keys: BTreeSet<String> = catalogue_block
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if !trimmed.contains("=>") {
                return None;
            }
            let key = trimmed.split("=>").next()?.trim();
            if key.is_empty()
                || !key
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit())
            {
                return None;
            }
            Some(key.to_string())
        })
        .collect();

    let generated_keys: BTreeSet<String> = generated
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            let rest = trimmed.strip_suffix(",")?;
            let name = rest.split(':').next()?.trim();
            if name.is_empty() {
                return None;
            }
            Some(name.to_string())
        })
        .collect();

    let missing: Vec<&String> = catalogue_keys.difference(&generated_keys).collect();
    let extra: Vec<&String> = generated_keys.difference(&catalogue_keys).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "ui/strings.slint is out of date; missing {missing:?}, extra {extra:?}. \
         Run scripts/generate-ui-strings.py."
    );

    // The test walks the catalogue field by field, so the number of fields it
    // walks has to match the number of keys the catalogue holds.
    assert_eq!(
        catalogue_entries(&UiStrings::english()).len(),
        catalogue_keys.len(),
        "the catalogue holds a key that this test does not walk"
    );
}

/// The catalogue entries as key and wording pairs.
fn catalogue_entries(catalogue: &UiStrings) -> Vec<(String, String)> {
    let mut entries = Vec::new();
    for (key, value) in catalogue_entries_impl(catalogue) {
        entries.push((key, value));
    }
    entries
}

/// The catalogue entries, written out once so the test can walk them.
fn catalogue_entries_impl(catalogue: &UiStrings) -> Vec<(String, String)> {
    macro_rules! entry {
        ($field:ident) => {
            (stringify!($field).to_string(), catalogue.$field.to_string())
        };
    }
    vec![
        entry!(app_name),
        entry!(app_tagline),
        entry!(ok),
        entry!(cancel),
        entry!(copy),
        entry!(copied),
        entry!(close),
        entry!(refresh),
        entry!(loading),
        entry!(none),
        entry!(unknown),
        entry!(enabled),
        entry!(disabled),
        entry!(apply),
        entry!(save),
        entry!(saved),
        entry!(error),
        entry!(warning),
        entry!(temperature_unavailable),
        entry!(show_more),
        entry!(show_less),
        entry!(not_available),
        entry!(label_state),
        entry!(label_execution_mode),
        entry!(label_execution_note),
        entry!(label_backend),
        entry!(label_active_model),
        entry!(label_loaded_model),
        entry!(label_total),
        entry!(label_available),
        entry!(label_used),
        entry!(label_load),
        entry!(label_capacity),
        entry!(label_free),
        entry!(label_media),
        entry!(label_device),
        entry!(label_cpu_model),
        entry!(label_logical_processors),
        entry!(label_instruction_set),
        entry!(label_prompt_tokens),
        entry!(label_generated_tokens),
        entry!(label_errors),
        entry!(label_base_url),
        entry!(label_host),
        entry!(label_port),
        entry!(label_model_id),
        entry!(label_health),
        entry!(label_none_selected),
        entry!(label_not_exposed),
        entry!(state_ready),
        entry!(state_unloaded),
        entry!(state_busy),
        entry!(state_error),
        entry!(state_unavailable),
        entry!(state_idle),
        entry!(state_running),
        entry!(state_done),
        entry!(language_code_en),
        entry!(language_code_ar),
        entry!(topbar_theme),
        entry!(nav_overview),
        entry!(nav_models),
        entry!(nav_ai_test),
        entry!(nav_performance),
        entry!(nav_memory),
        entry!(nav_api),
        entry!(nav_settings),
        entry!(nav_collapse),
        entry!(nav_expand),
        entry!(nav_label),
        entry!(topbar_runtime),
        entry!(topbar_language),
        entry!(topbar_refresh),
        entry!(topbar_model),
        entry!(overview_title),
        entry!(overview_subtitle),
        entry!(overview_model_title),
        entry!(overview_model_subtitle),
        entry!(overview_ram_title),
        entry!(overview_ram_subtitle),
        entry!(overview_cpu_title),
        entry!(overview_cpu_subtitle),
        entry!(overview_storage_title),
        entry!(overview_storage_subtitle),
        entry!(overview_perf_title),
        entry!(overview_perf_subtitle),
        entry!(overview_api_title),
        entry!(overview_api_subtitle),
        entry!(overview_events_title),
        entry!(overview_events_subtitle),
        entry!(overview_actions_title),
        entry!(overview_actions_subtitle),
        entry!(overview_load_model),
        entry!(overview_unload_model),
        entry!(overview_manage_models),
        entry!(overview_open_ai_test),
        entry!(overview_open_settings),
        entry!(overview_open_api),
        entry!(overview_pressure),
        entry!(overview_working_set),
        entry!(overview_available_ram),
        entry!(overview_requests),
        entry!(overview_tokens),
        entry!(overview_errors),
        entry!(overview_uptime),
        entry!(overview_last_latency),
        entry!(overview_no_events),
        entry!(overview_no_events_body),
        entry!(overview_memory_tight),
        entry!(overview_memory_tight_body),
        entry!(models_title),
        entry!(models_subtitle),
        entry!(models_import_title),
        entry!(models_import_subtitle),
        entry!(models_import_placeholder),
        entry!(models_import_action),
        entry!(models_list_title),
        entry!(models_list_subtitle),
        entry!(models_empty_title),
        entry!(models_empty_body),
        entry!(models_architecture),
        entry!(models_parameters),
        entry!(models_size),
        entry!(models_context),
        entry!(models_quantization),
        entry!(models_path),
        entry!(models_created),
        entry!(models_select),
        entry!(models_make_active),
        entry!(models_load),
        entry!(models_unload),
        entry!(models_state_imported),
        entry!(models_state_ready),
        entry!(models_state_loading),
        entry!(models_state_failed),
        entry!(models_state_unavailable),
        entry!(models_import_ok),
        entry!(models_import_failed),
        entry!(models_load_ok),
        entry!(models_load_failed),
        entry!(models_unload_ok),
        entry!(models_unload_failed),
        entry!(models_no_map),
        entry!(models_active_badge),
        entry!(models_loaded_badge),
        entry!(models_count),
        entry!(models_hf_title),
        entry!(models_hf_subtitle),
        entry!(models_hf_search_label),
        entry!(models_hf_search_placeholder),
        entry!(models_hf_search_action),
        entry!(models_hf_repositories),
        entry!(models_hf_files),
        entry!(models_hf_file_size),
        entry!(models_hf_destination),
        entry!(models_hf_destination_placeholder),
        entry!(models_hf_download_action),
        entry!(models_hf_downloads_title),
        entry!(models_hf_downloads_subtitle),
        entry!(models_hf_no_results),
        entry!(models_hf_no_files),
        entry!(models_hf_pause),
        entry!(models_hf_resume),
        entry!(models_hf_cancel),
        entry!(models_hf_status),
        entry!(models_hf_speed),
        entry!(models_hf_progress),
        entry!(models_hf_error),
        entry!(models_hf_searching),
        entry!(models_hf_loading),
        entry!(aitest_title),
        entry!(aitest_subtitle),
        entry!(aitest_prompt_label),
        entry!(aitest_prompt_placeholder),
        entry!(aitest_send),
        entry!(aitest_cancel),
        entry!(aitest_clear),
        entry!(aitest_copy_result),
        entry!(aitest_response_label),
        entry!(aitest_response_empty),
        entry!(aitest_state_ready),
        entry!(aitest_state_running),
        entry!(aitest_state_done),
        entry!(aitest_state_failed),
        entry!(aitest_state_cancelled),
        entry!(aitest_elapsed),
        entry!(aitest_tokens),
        entry!(aitest_prompt_tokens),
        entry!(aitest_max_tokens),
        entry!(aitest_max_tokens_hint),
        entry!(aitest_temperature),
        entry!(aitest_temperature_hint),
        entry!(aitest_model_required),
        entry!(aitest_result_copied),
        entry!(aitest_generation_note),
        entry!(aitest_response_placeholder),
        entry!(perf_title),
        entry!(perf_subtitle),
        entry!(perf_main_title),
        entry!(perf_main_subtitle),
        entry!(perf_advanced_title),
        entry!(perf_advanced_subtitle),
        entry!(perf_cpu),
        entry!(perf_ram),
        entry!(perf_ram_available),
        entry!(perf_process_memory),
        entry!(perf_weight_residency),
        entry!(perf_storage_activity),
        entry!(perf_inference_speed),
        entry!(perf_working_set),
        entry!(perf_private_memory),
        entry!(perf_weight_budget),
        entry!(perf_resident_weights),
        entry!(perf_evictions),
        entry!(perf_cache_hits),
        entry!(perf_cache_misses),
        entry!(perf_disk_read),
        entry!(perf_disk_write),
        entry!(perf_kv_cache),
        entry!(perf_context),
        entry!(perf_native_buffers),
        entry!(perf_tokens_per_second),
        entry!(perf_requests_total),
        entry!(perf_prompt_tokens),
        entry!(perf_generated_tokens),
        entry!(perf_loads),
        entry!(perf_unloads),
        entry!(perf_rejected),
        entry!(perf_cancelled),
        entry!(perf_page_faults),
        entry!(perf_commit),
        entry!(perf_stream_groups),
        entry!(perf_stream_bytes),
        entry!(perf_stream_read_time),
        entry!(perf_stream_layers),
        entry!(perf_stream_cancellations),
        entry!(perf_stream_active),
        entry!(perf_stream_inactive),
        entry!(perf_live),
        entry!(memory_title),
        entry!(memory_subtitle),
        entry!(memory_auto_title),
        entry!(memory_auto_subtitle),
        entry!(memory_budget_title),
        entry!(memory_budget_subtitle),
        entry!(memory_residency_title),
        entry!(memory_residency_subtitle),
        entry!(memory_cache_title),
        entry!(memory_cache_subtitle),
        entry!(memory_prefetch_title),
        entry!(memory_prefetch_subtitle),
        entry!(memory_disk_title),
        entry!(memory_disk_subtitle),
        entry!(memory_context_title),
        entry!(memory_context_subtitle),
        entry!(memory_safety_title),
        entry!(memory_safety_subtitle),
        entry!(memory_budget_weight),
        entry!(memory_budget_kv),
        entry!(memory_budget_prefetch),
        entry!(memory_budget_scratch),
        entry!(memory_safety_reserve),
        entry!(memory_commit_reserve),
        entry!(memory_resident_hint),
        entry!(memory_kv_hint),
        entry!(memory_prefetch_hint),
        entry!(memory_disk_hint),
        entry!(memory_context_hint),
        entry!(memory_safety_hint),
        entry!(memory_storage_type),
        entry!(memory_storage_value),
        entry!(memory_pagefile_note),
        entry!(memory_pressure_now),
        entry!(memory_apply),
        entry!(memory_saved),
        entry!(memory_rejected),
        entry!(memory_requires_unload),
        entry!(memory_mode_auto),
        entry!(memory_mode_native),
        entry!(memory_mode_streaming),
        entry!(memory_mode_label),
        entry!(memory_context_length),
        entry!(memory_threads),
        entry!(memory_pin_head),
        entry!(memory_pin_head_hint),
        entry!(memory_allow_fallback),
        entry!(memory_allow_fallback_hint),
        entry!(api_title),
        entry!(api_subtitle),
        entry!(api_state_title),
        entry!(api_state_subtitle),
        entry!(api_base_url),
        entry!(api_host),
        entry!(api_port),
        entry!(api_model_id),
        entry!(api_auth),
        entry!(api_auth_value),
        entry!(api_health_title),
        entry!(api_health_subtitle),
        entry!(api_test_connection),
        entry!(api_copy_url),
        entry!(api_url_copied),
        entry!(api_examples_title),
        entry!(api_examples_subtitle),
        entry!(api_example_python),
        entry!(api_example_javascript),
        entry!(api_example_powershell),
        entry!(api_example_openai),
        entry!(api_endpoints_title),
        entry!(api_endpoints_subtitle),
        entry!(api_probe_running),
        entry!(api_probe_ok),
        entry!(api_probe_failed),
        entry!(api_security_note),
        entry!(api_loopback_note),
        entry!(api_stream_note),
        entry!(api_console_note),
        entry!(settings_title),
        entry!(settings_subtitle),
        entry!(settings_general_title),
        entry!(settings_general_subtitle),
        entry!(settings_language),
        entry!(settings_language_hint),
        entry!(settings_language_en),
        entry!(settings_language_ar),
        entry!(settings_appearance),
        entry!(settings_appearance_hint),
        entry!(settings_theme_dark),
        entry!(settings_theme_light),
        entry!(settings_theme_system),
        entry!(settings_model_title),
        entry!(settings_model_subtitle),
        entry!(settings_default_model),
        entry!(settings_default_model_hint),
        entry!(settings_context_length),
        entry!(settings_context_length_hint),
        entry!(settings_generation),
        entry!(settings_generation_hint),
        entry!(settings_threads),
        entry!(settings_threads_hint),
        entry!(settings_inference_mode),
        entry!(settings_inference_mode_hint),
        entry!(settings_memory_title),
        entry!(settings_memory_subtitle),
        entry!(settings_api_title),
        entry!(settings_api_subtitle),
        entry!(settings_diagnostics_title),
        entry!(settings_diagnostics_subtitle),
        entry!(settings_version),
        entry!(settings_backend_info),
        entry!(settings_settings_path),
        entry!(settings_runtime_status),
        entry!(settings_logs),
        entry!(settings_logs_hint),
        entry!(settings_troubleshooting),
        entry!(settings_troubleshooting_hint),
        entry!(settings_save),
        entry!(settings_saved),
        entry!(settings_rejected),
        entry!(settings_reload_hint),
    ]
}

// ---------------------------------------------------------------------------
// Theme and preferences
// ---------------------------------------------------------------------------

/// The theme preference selects the theme the interface uses.
#[test]
fn theme_preference_selects_the_palette() {
    assert!(resolve_dark(ThemePreference::Dark, false));
    assert!(resolve_dark(ThemePreference::Dark, true));

    assert!(!resolve_dark(ThemePreference::Light, false));
    assert!(!resolve_dark(ThemePreference::Light, true));

    // The system theme follows the Windows preference.
    assert!(resolve_dark(ThemePreference::System, false));
    assert!(!resolve_dark(ThemePreference::System, true));
}

/// The theme preference survives a round trip through its wire name.
#[test]
fn theme_preference_round_trips() {
    for preference in [
        ThemePreference::Dark,
        ThemePreference::Light,
        ThemePreference::System,
    ] {
        assert_eq!(
            ThemePreference::parse(preference.as_str()),
            Some(preference),
            "the wire name of {preference:?} must parse back"
        );
    }
    assert_eq!(ThemePreference::parse("unknown"), None);
}

/// The interface preferences survive a round trip through the document.
#[test]
fn ui_preferences_round_trip() {
    let directory = std::env::temp_dir().join(format!(
        "zoe-ui-prefs-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&directory).expect("the temporary directory must be creatable");
    let path = directory.join("ui-preferences.json");

    let preferences = UiPreferences {
        theme: ThemePreference::Light,
        language: Locale::Arabic,
    };
    preferences
        .save_atomic(&path)
        .expect("the preferences must be writable");
    let loaded = UiPreferences::load(&path).expect("the preferences must be readable");
    assert_eq!(loaded, preferences);
    assert_eq!(loaded.theme, ThemePreference::Light);
    assert_eq!(loaded.language, Locale::Arabic);

    // A missing document falls back to the documented defaults.
    let missing = UiPreferences::load(&directory.join("does-not-exist.json"))
        .expect("a missing document is not an error");
    assert_eq!(missing.theme, ThemePreference::Dark);
    assert_eq!(missing.language, Locale::English);

    let _ = std::fs::remove_dir_all(&directory);
}

/// A document that cannot be parsed does not stop the interface.
#[test]
fn broken_ui_preferences_fall_back_to_the_defaults() {
    let directory = std::env::temp_dir().join(format!(
        "zoe-ui-prefs-broken-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&directory).expect("the temporary directory must be creatable");
    let path = directory.join("ui-preferences.json");
    std::fs::write(&path, b"{ not json").expect("the document must be writable");

    assert!(UiPreferences::load(&path).is_err());
    let recovered = UiPreferences::load_or_default(&path);
    assert_eq!(recovered.theme, ThemePreference::Dark);
    assert_eq!(recovered.language, Locale::English);

    let _ = std::fs::remove_dir_all(&directory);
}

/// The language selection knows which direction it is written in.
#[test]
fn locale_reports_its_direction() {
    assert!(!Locale::English.is_rtl());
    assert!(Locale::Arabic.is_rtl());
    assert_eq!(Locale::parse("ar"), Some(Locale::Arabic));
    assert_eq!(Locale::parse("EN"), Some(Locale::English));
    assert_eq!(Locale::parse("klingon"), None);
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

/// The byte formatter uses binary units.
#[test]
fn byte_formatting_uses_binary_units() {
    assert_eq!(format_bytes(512), "512 B");
    assert_eq!(format_bytes(1024), "1.0 KiB");
    assert_eq!(format_bytes(1024 * 1024), "1.0 MiB");
    assert_eq!(format_bytes(3 * 1024 * 1024 * 1024), "3.0 GiB");
}

/// The uptime formatter always shows hours, minutes and seconds.
#[test]
fn uptime_formatting_is_stable() {
    assert_eq!(format_uptime(0), "00:00:00");
    assert_eq!(format_uptime(61), "00:01:01");
    assert_eq!(format_uptime(3661), "01:01:01");
}

/// The duration formatter switches to seconds for long generations.
#[test]
fn duration_formatting_switches_to_seconds() {
    assert_eq!(format_millis(12), "12 ms");
    assert_eq!(format_millis(1500), "1.50 s");
}

/// The parameter formatter uses a short unit.
#[test]
fn parameter_formatting_uses_short_units() {
    assert_eq!(format_parameters(630_167_424), "630.2M");
    assert_eq!(format_parameters(14_770_033_664), "14.8B");
    assert_eq!(format_parameters(512), "512");
}

// ---------------------------------------------------------------------------
// The published view
// ---------------------------------------------------------------------------

/// A registered model is described by the row the interface shows.
#[test]
fn model_row_reports_the_real_facts() {
    let descriptor = zoe::model::ModelDescriptor {
        id: zoe::core::types::ModelId("qwen2.5-0.5b-instruct".into()),
        name: "qwen2.5-0.5b-instruct".into(),
        file_path: "C:\\models\\qwen.gguf".into(),
        file_size: zoe::core::types::ByteSize(491_400_032),
        architecture: "qwen2".into(),
        parameter_count: 630_167_424,
        context_length: 32_768,
        quant_type: "Q8_0".into(),
        fingerprint: "f35d".into(),
        execution_map_path: Some("C:\\models\\qwen.map.json".into()),
        created_at_epoch_ms: 1_795_373_331_104,
    };

    let strings = UiStrings::english();
    let row = build_model_entry(&descriptor, None, None, &strings);
    assert_eq!(row.name, "qwen2.5-0.5b-instruct");
    assert_eq!(row.architecture, "qwen2");
    assert_eq!(row.quantization, "Q8_0");
    assert_eq!(row.context, "32768");
    assert_eq!(row.parameters, "630.2M");
    assert_eq!(row.size, "468.6 MiB");
    assert!(row.loadable, "a model with an execution map can be loaded");
    assert!(!row.active, "the model was not selected");
    assert!(!row.loaded, "the model was not loaded");

    let active = build_model_entry(
        &descriptor,
        Some("qwen2.5-0.5b-instruct"),
        Some("qwen2.5-0.5b-instruct"),
        &strings,
    );
    assert!(active.active, "the selected model is marked");
    assert!(active.loaded, "the loaded model is marked");
}

/// The repository root, found from the location of the crate.
fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}
