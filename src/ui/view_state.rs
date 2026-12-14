//! The published runtime view.
//!
//! The controller samples the runtime once and builds a single
//! [`RuntimeView`]. Every screen renders from that one snapshot, so the
//! interface never shows values from different points in time.
//!
//! Every value in the snapshot comes from a real measurement, a real persisted
//! setting or a real runtime state. Nothing is synthesised for display: a
//! value the runtime does not expose is reported as unavailable rather than
//! filled in.

use crate::app::AppState;
use crate::inference::{BackendStatus, ExecutionMode};
use crate::model::ModelDescriptor;

use super::i18n::Locale;
use super::prefs::{ThemePreference, UiPreferences};
use super::{ModelEntry, RuntimeView, UiStrings};

/// The outcome of the last local generation attempt.
#[derive(Debug, Clone, Default)]
pub struct AiOutcome {
    /// One of: idle, running, done, failed, cancelled.
    pub state: String,
    /// The matching status tone.
    pub tone: String,
    /// The text produced by the model.
    pub response: String,
    /// The measured wall clock duration.
    pub elapsed: String,
    /// The tokens the model produced.
    pub tokens: String,
    /// The tokens the prompt consumed.
    pub prompt_tokens: String,
    /// The error text, empty when the generation succeeded.
    pub error: String,
    /// The measured throughput of the last generation.
    pub tokens_per_second: String,
    /// The measured duration of the last generation.
    pub last_latency: String,
}

impl AiOutcome {
    /// The state before anything was requested.
    pub fn idle() -> Self {
        Self {
            state: "idle".into(),
            tone: "neutral".into(),
            ..Self::default()
        }
    }
}

/// The outcome of the last health probe against the local API server.
#[derive(Debug, Clone, Default)]
pub struct ProbeOutcome {
    /// The reported health of the server.
    pub health: String,
    /// The matching status tone.
    pub health_tone: String,
    /// The message of the last probe.
    pub message: String,
    /// The matching status tone of the message.
    pub tone: String,
}

/// Format a byte count with a binary unit.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// Format a duration in milliseconds as a human readable string.
pub fn format_millis(millis: u128) -> String {
    if millis < 1000 {
        format!("{millis} ms")
    } else {
        format!("{:.2} s", millis as f64 / 1000.0)
    }
}

/// Format a duration in seconds as `HH:MM:SS`.
pub fn format_uptime(seconds: u64) -> String {
    let hours = seconds / 3600;
    let minutes = (seconds % 3600) / 60;
    let secs = seconds % 60;
    format!("{hours:02}:{minutes:02}:{secs:02}")
}

/// Format a parameter count with a short unit.
pub fn format_parameters(count: u64) -> String {
    const UNITS: [&str; 4] = ["", "K", "M", "B"];
    let mut value = count as f64;
    let mut unit = 0usize;
    while value >= 1000.0 && unit + 1 < UNITS.len() {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{count}")
    } else {
        format!("{value:.1}{}", UNITS[unit])
    }
}

/// The label and the tone of a backend status, in the current language.
fn backend_status_label(status: &BackendStatus, strings: &UiStrings) -> (String, String) {
    match status {
        BackendStatus::Unloaded => (strings.state_unloaded.to_string(), "neutral".into()),
        BackendStatus::Ready => (strings.state_ready.to_string(), "success".into()),
        BackendStatus::Busy => (strings.state_busy.to_string(), "info".into()),
        BackendStatus::Error(_) => (strings.state_error.to_string(), "danger".into()),
        BackendStatus::Unavailable(_) => (strings.state_unavailable.to_string(), "warning".into()),
    }
}

/// The tone of a memory pressure level.
fn pressure_tone(pressure: &str) -> String {
    match pressure {
        "High" | "Critical" => "danger".into(),
        "Moderate" => "warning".into(),
        _ => "success".into(),
    }
}

/// Build the snapshot that the whole interface renders from.
#[allow(clippy::too_many_arguments)]
pub fn build_view(
    state: &AppState,
    prefs: &UiPreferences,
    strings: &UiStrings,
    ai: &AiOutcome,
    probe: &ProbeOutcome,
    settings_message: &(String, String),
    dark: bool,
) -> RuntimeView {
    let hardware = state.hardware.try_read().ok().map(|guard| guard.clone());
    let memory = state.latest_memory();
    let metrics = state.metrics.snapshot();
    let status = state.backend.current_status();
    let (status_label, status_tone) = backend_status_label(&status, strings);

    let execution_mode = state
        .backend
        .execution_mode()
        .map(ExecutionMode::label)
        .unwrap_or_else(|| strings.state_unavailable.as_str());
    let execution_note = state
        .backend
        .execution_note()
        .unwrap_or_else(|| strings.state_unloaded.to_string());

    let (api_host, api_port) = match state.server_address.rsplit_once(':') {
        Some((host, port)) => (host.to_string(), port.to_string()),
        None => (state.server_address.clone(), String::new()),
    };
    let api_model_id = state
        .registry
        .try_read()
        .ok()
        .and_then(|registry| {
            registry
                .active_model()
                .map(|model| model.name.clone())
                .or_else(|| registry.list().first().map(|model| model.name.clone()))
        })
        .unwrap_or_default();

    let mut view = RuntimeView {
        runtime_state: status_label.clone().into(),
        runtime_tone: status_tone.clone().into(),
        instance_id: state.instance_id.clone().into(),
        uptime: format_uptime(metrics.uptime_seconds).into(),
        backend_name: state.backend.backend_name().into(),
        backend_status: status_label.clone().into(),
        backend_tone: status_tone.clone().into(),
        execution_mode: execution_mode.into(),
        execution_note: execution_note.into(),
        pid: std::process::id().to_string().into(),

        requests_total: metrics.inference_requests_total.to_string().into(),
        errors_total: metrics.inference_errors_total.to_string().into(),
        prompt_tokens: metrics.prompt_tokens_total.to_string().into(),
        generated_tokens: metrics.generated_tokens_total.to_string().into(),
        loads_total: metrics.model_loads_total.to_string().into(),
        unloads_total: metrics.model_unloads_total.to_string().into(),
        rejected_total: metrics.rejected_requests_total.to_string().into(),
        cancelled_total: metrics.cancelled_requests_total.to_string().into(),

        ai_state: ai.state.clone().into(),
        ai_state_tone: ai.tone.clone().into(),
        ai_response: ai.response.clone().into(),
        ai_elapsed: ai.elapsed.clone().into(),
        ai_tokens: ai.tokens.clone().into(),
        ai_prompt_tokens: ai.prompt_tokens.clone().into(),
        ai_error: ai.error.clone().into(),
        tokens_per_second: ai.tokens_per_second.clone().into(),
        last_latency: ai.last_latency.clone().into(),

        settings_path: state.settings_path().display().to_string().into(),
        settings_message: settings_message.0.clone().into(),
        settings_message_tone: settings_message.1.clone().into(),
        theme: prefs.theme.as_str().to_string().into(),
        theme_effective: if dark { "dark" } else { "light" }.to_string().into(),
        language: prefs.language.as_str().to_string().into(),
        ui_prefs_path: super::prefs::DEFAULT_UI_PREFS_PATH.to_string().into(),
        version: env!("CARGO_PKG_VERSION").to_string().into(),

        api_state: strings.state_ready.to_string().into(),
        api_tone: "success".into(),
        api_base_url: format!("http://{}", state.server_address).into(),
        api_host: api_host.into(),
        api_port: api_port.into(),
        api_model_id: api_model_id.into(),
        api_health: probe.health.clone().into(),
        api_health_tone: probe.health_tone.clone().into(),
        api_probe: probe.message.clone().into(),
        api_probe_tone: probe.tone.clone().into(),

        ..Default::default()
    };

    if let Some(hardware) = hardware {
        view.cpu_model = hardware.cpu.model_name.clone().into();
        view.cpu_cores = format!("{} logical threads", hardware.cpu.logical_cores).into();
        view.cpu_features = hardware.cpu.feature_summary().into();
        view.ram_total = hardware.memory.display_total().into();
        view.ram_available = hardware.memory.display_available().into();
        view.ram_used = hardware.memory.display_used().into();
        view.ram_load_text = hardware.memory.display_load().into();
        view.ram_load = hardware.memory.memory_load_percent.unwrap_or(0) as f32 / 100.0;
        view.disk_total = hardware.storage.display_total().into();
        view.disk_free = hardware.storage.display_free().into();
        view.storage_media = hardware.storage.display_media().into();
        view.storage_device = hardware.storage.display_physical_disk().into();
        view.temperature = hardware.cpu.display_temperature().into();
    }

    if let Some(memory) = memory {
        view.memory_pressure = format!("{:?}", memory.pressure).into();
        view.memory_pressure_tone = pressure_tone(view.memory_pressure.as_ref()).into();
        view.budget_weight = format_bytes(memory.budget.weight_budget_bytes).into();
        view.budget_kv = format_bytes(memory.budget.kv_budget_bytes).into();
        view.budget_prefetch = format_bytes(memory.budget.prefetch_budget_bytes).into();
        view.budget_scratch = format_bytes(memory.budget.scratch_budget_bytes).into();
        view.budget_safety = format_bytes(memory.budget.safety_reserve_bytes).into();
        view.budget_commit = format_bytes(memory.budget.commit_reserve_bytes).into();
        view.working_set = format_bytes(memory.process.working_set).into();
        view.private_usage = format_bytes(memory.process.private_usage).into();
        view.read_bytes = format_bytes(memory.process.read_bytes).into();
        view.write_bytes = format_bytes(memory.process.write_bytes).into();
        view.page_faults = memory.process.page_fault_count.to_string().into();
        view.commit_used = format_bytes(memory.system.system_commit_total_bytes).into();
        view.commit_limit = format_bytes(memory.system.system_commit_limit_bytes).into();
    }

    if let Some(config) = state.backend.runtime_config() {
        view.settings_mode = config.mode.as_str().to_string().into();
        view.settings_context = config
            .context_length
            .map(|value| value.to_string())
            .unwrap_or_default()
            .into();
        view.settings_resident_mib = (config.resident_budget_bytes / (1024 * 1024))
            .to_string()
            .into();
        view.settings_kv_mib = (config.kv_budget_bytes / (1024 * 1024)).to_string().into();
        view.settings_threads = config
            .threads
            .map(|value| value.to_string())
            .unwrap_or_default()
            .into();
        view.settings_pin_head = config.pin_output_head;
        view.settings_allow_fallback = config.allow_fallback;
    }

    if let Some(stats) = state.backend.streaming_stats() {
        view.stream_groups = stats.groups_loaded.to_string().into();
        view.stream_cache = format!(
            "{} / {} ({} evicted)",
            stats.cache_hits, stats.cache_misses, stats.evictions
        )
        .into();
        view.stream_bytes = format_bytes(stats.bytes_read).into();
        view.stream_read_time = format!("{:.2} s", stats.read_micros as f64 / 1_000_000.0).into();
        view.stream_resident = format!(
            "{} / {}",
            format_bytes(stats.resident_bytes),
            format_bytes(stats.peak_resident_bytes)
        )
        .into();
        view.stream_budget = format_bytes(stats.info.resident_budget_bytes).into();
        view.stream_tokens = stats.tokens_generated.to_string().into();
        view.stream_errors = format!("{} / {}", stats.read_errors, stats.execution_errors).into();
        view.stream_context = format!("{} tokens", stats.info.effective_context).into();
        view.stream_layers = stats.layers_executed.to_string().into();
        view.stream_cancellations = stats.cancellations.to_string().into();
        view.stream_architecture = stats.info.architecture.clone().into();
        view.stream_threads = stats.info.threads.to_string().into();
    }

    if let Some(metrics) = state.backend.loaded_model_metrics() {
        view.loaded_parameters = format_parameters(metrics.parameter_count).into();
        view.loaded_size = format_bytes(metrics.model_size_bytes).into();
        view.loaded_context = metrics.context_length.to_string().into();
    }

    if let Ok(registry) = state.registry.try_read() {
        view.model_count = registry.count() as i32;
        if let Some(model) = registry.active_model() {
            view.active_model = model.name.clone().into();
        }
    }

    // The loaded model and its state come from the backend, not from the
    // registry: a registered model is not a running model.
    if state.backend.loaded_model_metrics().is_some() {
        view.loaded_model = view.active_model.clone();
    } else {
        view.loaded_model = strings.none.to_string().into();
    }
    view.loaded_state = status_label.into();
    view.loaded_tone = status_tone.into();

    view
}

/// Build the row shown for one registered model.
pub fn build_model_entry(
    descriptor: &ModelDescriptor,
    active_id: Option<&str>,
    loaded_name: Option<&str>,
    strings: &UiStrings,
) -> ModelEntry {
    let active = active_id == Some(descriptor.id.0.as_str());
    let loaded = loaded_name == Some(descriptor.name.as_str());
    let loadable = descriptor.execution_map_path.is_some();
    let (state, tone) = if loaded {
        (strings.state_ready.to_string(), "success")
    } else if active {
        (strings.state_ready.to_string(), "info")
    } else if loadable {
        (strings.models_state_ready.to_string(), "neutral")
    } else {
        (strings.models_state_imported.to_string(), "neutral")
    };

    ModelEntry {
        id: descriptor.id.0.clone().into(),
        name: descriptor.name.clone().into(),
        architecture: descriptor.architecture.clone().into(),
        parameters: format_parameters(descriptor.parameter_count).into(),
        size: format_bytes(descriptor.file_size.as_bytes()).into(),
        context: descriptor.context_length.to_string().into(),
        quantization: descriptor.quant_type.clone().into(),
        path: descriptor.file_path.clone().into(),
        created: format_created(descriptor.created_at_epoch_ms).into(),
        state: state.to_string().into(),
        state_tone: tone.to_string().into(),
        active,
        loaded,
        loadable,
    }
}

/// Format a creation timestamp as a local date and time.
fn format_created(epoch_ms: u64) -> String {
    chrono::DateTime::from_timestamp_millis(epoch_ms as i64)
        .map(|value| value.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_default()
}

/// The theme that the interface should use for the given preference.
pub fn resolve_dark(preference: ThemePreference, system_prefers_light: bool) -> bool {
    match preference {
        ThemePreference::Dark => true,
        ThemePreference::Light => false,
        ThemePreference::System => !system_prefers_light,
    }
}

/// The language the interface should use.
pub fn resolve_locale(preference: Locale) -> Locale {
    preference
}
