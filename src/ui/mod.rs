//! The ZOE desktop administrative interface.
//!
//! The controller owns the Slint window and connects it to the runtime. It
//! publishes one coherent snapshot per sample, so every screen shows values
//! from the same observation, and it never renders a value the runtime does
//! not actually report.
//!
//! The backend is not modified by this module. The controller reads the
//! existing registries, the existing telemetry and the existing inference
//! lifecycle, and it calls the very same functions the API calls.

pub mod i18n;
pub mod prefs;
pub mod view_state;

slint::include_modules!();

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::app::{AppState, RuntimeSettings};
use crate::core::types::ModelId;
use crate::core::{Result, ZoeError};
use crate::inference::{BackendMode, BackendRuntimeConfig, ChatMessage, GenerationParams};
use crate::mapping::{ExecutionMapPersistence, ExecutionMapValidator};
use crate::model::ModelImporter;

use prefs::{ThemePreference, UiPreferences};
use slint::{ComponentHandle, SharedString};
use view_state::{AiOutcome, ProbeOutcome};

/// The state of the Hugging Face panel.
#[derive(Default)]
struct HfPanelState {
    repositories: Vec<HfRepo>,
    files: Vec<HfFile>,
    selected_repository: String,
    selected_file: String,
    message: String,
    message_tone: String,
    status: String,
    busy: bool,
}

/// The state the callbacks and the periodic publisher share.
struct SharedState {
    state: AppState,
    preferences: Mutex<UiPreferences>,
    preferences_path: PathBuf,
    strings: Mutex<UiStrings>,
    ai: Mutex<AiOutcome>,
    probe: Mutex<ProbeOutcome>,
    /// The message of the last attempt to change the runtime settings.
    settings_message: Mutex<(String, String)>,
    hf: Mutex<HfPanelState>,
    /// The theme the native title bar was last tinted with, so the Desktop
    /// Window Manager is only asked to change something when it has to.
    caption_theme: Mutex<Option<bool>>,
}

impl SharedState {
    fn preferences(&self) -> UiPreferences {
        self.preferences
            .lock()
            .map(|value| value.clone())
            .unwrap_or_default()
    }

    fn strings(&self) -> UiStrings {
        self.strings
            .lock()
            .map(|value| value.clone())
            .unwrap_or_else(|_| UiStrings::english())
    }

    /// True when the dark theme is on screen.
    fn is_dark(&self) -> bool {
        view_state::resolve_dark(
            self.preferences().theme,
            crate::hardware::windows::system_prefers_light_theme(),
        )
    }
}

/// The desktop administrative controller.
pub struct AdminUiController {
    window: AdminWindow,
    shared: Arc<SharedState>,
    /// Captured while the controller is constructed inside the Tokio runtime,
    /// so callbacks never depend on a thread-local runtime context.
    handle: tokio::runtime::Handle,
}

/// Create the window once and close it again.
///
/// This proves that the interface definition loads and that the Slint backend
/// can create a window, without entering the event loop.
pub fn run_ui_smoke_test() -> Result<()> {
    std::env::set_var("SLINT_BACKEND", "software");
    let _window = AdminWindow::new().map_err(|e| {
        crate::core::ZoeError::Validation(format!("Failed to initialize Slint UI window: {}", e))
    })?;
    Ok(())
}

fn parse_optional_u32(raw: &str, field: &str) -> Result<Option<u32>> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    raw.parse::<u32>()
        .map(Some)
        .map_err(|_| ZoeError::Validation(format!("{field} must be an integer, got '{raw}'")))
}

fn parse_mib(raw: &str, field: &str) -> Result<u64> {
    let raw = raw.trim();
    let value = raw.parse::<u64>().map_err(|_| {
        ZoeError::Validation(format!("{field} must be a positive whole number of MiB"))
    })?;
    value
        .checked_mul(1024 * 1024)
        .ok_or_else(|| ZoeError::Validation(format!("{field} is too large")))
}

fn parse_settings(
    mode: &str,
    context: &str,
    resident_mib: &str,
    kv_mib: &str,
    threads: &str,
    pin_head: bool,
    allow_fallback: bool,
) -> Result<BackendRuntimeConfig> {
    let mode = BackendMode::parse(mode).ok_or_else(|| {
        ZoeError::Validation(format!(
            "mode '{}' is not one of auto, native_mmap, streaming",
            mode.trim()
        ))
    })?;
    let config = BackendRuntimeConfig {
        mode,
        context_length: parse_optional_u32(context, "context")?,
        resident_budget_bytes: parse_mib(resident_mib, "resident budget")?,
        kv_budget_bytes: parse_mib(kv_mib, "KV budget")?,
        pin_output_head: pin_head,
        allow_fallback,
        threads: parse_optional_u32(threads, "threads")?,
    };
    config.validate()?;
    Ok(config)
}

/// Copy text to the Windows clipboard.
///
/// The clipboard helper that ships with Windows is used instead of a direct
/// Win32 call, so the interface keeps no unsafe code of its own.
fn copy_to_clipboard(text: &str) -> Result<()> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let mut child = Command::new("clip")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| {
            ZoeError::Validation(format!(
                "the clipboard helper could not be started: {error}"
            ))
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(text.as_bytes());
        let _ = stdin.flush();
    }
    let status = child
        .wait()
        .map_err(|error| ZoeError::Validation(format!("the clipboard helper failed: {error}")))?;
    if !status.success() {
        return Err(ZoeError::Validation(
            "the clipboard helper did not finish successfully".into(),
        ));
    }
    Ok(())
}

impl AdminUiController {
    /// Create the controller and publish the first snapshot.
    pub fn new(state: AppState) -> Result<Self> {
        // Enforce the software rendering backend for Windows 10 compatibility.
        std::env::set_var("SLINT_BACKEND", "software");

        let window = AdminWindow::new().map_err(|error| {
            ZoeError::Validation(format!("Failed to initialize Slint UI window: {error}"))
        })?;

        let preferences_path = PathBuf::from(prefs::DEFAULT_UI_PREFS_PATH);
        let preferences = UiPreferences::load_or_default(&preferences_path);
        let strings = preferences.language.strings();

        let shared = Arc::new(SharedState {
            state,
            preferences: Mutex::new(preferences),
            preferences_path,
            strings: Mutex::new(strings),
            ai: Mutex::new(AiOutcome::idle()),
            probe: Mutex::new(ProbeOutcome::default()),
            settings_message: Mutex::new((
                "Settings apply at the next model load.".to_string(),
                "neutral".to_string(),
            )),
            hf: Mutex::new(HfPanelState::default()),
            caption_theme: Mutex::new(None),
        });

        let controller = Self {
            window,
            shared,
            handle: tokio::runtime::Handle::current(),
        };
        controller.apply_theme();
        let preferences = controller.shared.preferences();
        controller
            .window
            .set_settings_theme(SharedString::from(preferences.theme.as_str()));
        controller
            .window
            .set_settings_language(SharedString::from(preferences.language.as_str()));
        controller.seed_settings_inputs();
        controller.bind_callbacks();
        publish_snapshot(&controller.shared, &controller.window.as_weak());
        Ok(controller)
    }

    /// Fill the settings inputs with the configuration the backend actually
    /// holds.
    ///
    /// The inputs are seeded once. The periodic publisher never writes them
    /// again, so a value the user is editing is not overwritten while they
    /// work on it.
    fn seed_settings_inputs(&self) {
        let Some(config) = self.shared.state.backend.runtime_config() else {
            return;
        };
        self.window
            .set_memory_mode(SharedString::from(config.mode.as_str()));
        self.window.set_memory_context(SharedString::from(
            config
                .context_length
                .map(|value| value.to_string())
                .unwrap_or_default(),
        ));
        self.window.set_memory_resident_mib(SharedString::from(
            (config.resident_budget_bytes / (1024 * 1024)).to_string(),
        ));
        self.window.set_memory_kv_mib(SharedString::from(
            (config.kv_budget_bytes / (1024 * 1024)).to_string(),
        ));
        self.window.set_memory_threads(SharedString::from(
            config
                .threads
                .map(|value| value.to_string())
                .unwrap_or_default(),
        ));
        self.window.set_memory_pin_head(config.pin_output_head);
        self.window.set_memory_allow_fallback(config.allow_fallback);
    }

    /// Apply the stored theme and language to the interface.
    fn apply_theme(&self) {
        let preferences = self.shared.preferences();
        let dark = view_state::resolve_dark(
            preferences.theme,
            crate::hardware::windows::system_prefers_light_theme(),
        );
        self.window.set_dark_theme(dark);
        self.window.set_rtl_text(preferences.language.is_rtl());
        self.window.global::<Tokens>().set_dark(dark);
        self.window
            .global::<Tokens>()
            .set_rtl(preferences.language.is_rtl());
    }

    /// Connect every control of the interface to the runtime.
    fn bind_callbacks(&self) {
        self.bind_model_callbacks();
        self.bind_settings_callbacks();
        self.bind_ai_callbacks();
        self.bind_api_callbacks();
        self.bind_hf_callbacks();
        self.bind_appearance_callbacks();
    }

    fn bind_model_callbacks(&self) {
        let shared = Arc::clone(&self.shared);

        self.window.on_refresh_telemetry(move || {
            let state = shared.state.clone();
            tokio::spawn(async move {
                state.refresh_telemetry().await;
            });
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_load_model(move || {
            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            tokio::spawn(async move {
                let state = shared.state.clone();
                let descriptor = {
                    let registry = state.registry.read().await;
                    registry
                        .active_model()
                        .cloned()
                        .or_else(|| registry.list().into_iter().next())
                };
                let Some(descriptor) = descriptor else {
                    publish_import_message(&weak, "Load failed: no model is registered", "danger");
                    return;
                };
                let Some(map_path) = descriptor.execution_map_path.clone() else {
                    publish_import_message(
                        &weak,
                        "Load failed: model has no persisted execution map",
                        "danger",
                    );
                    return;
                };

                let backend = state.backend.clone();
                let context_state = state.clone();
                let model_name = descriptor.name.clone();
                let model_id = descriptor.id.clone();
                let loaded = tokio::task::spawn_blocking(move || -> crate::core::Result<()> {
                    let mut map = ExecutionMapPersistence::load_from_file(&map_path)?;
                    // The interface loads the same untrusted persisted map
                    // as the API, so it is validated before the native load.
                    ExecutionMapValidator::validate(&map)?;
                    ExecutionMapValidator::validate_required_tensors(&map)?;
                    context_state.apply_context_override(&mut map)?;
                    backend.load_model(&map)
                })
                .await;

                match loaded {
                    Ok(Ok(())) => {
                        state
                            .metrics
                            .model_loads_total
                            .fetch_add(1, Ordering::Relaxed);
                        let mut registry = state.registry.write().await;
                        if let Err(error) = registry.set_active(model_id) {
                            tracing::warn!("failed to persist active model: {error}");
                        }
                        publish_import_message(
                            &weak,
                            &format!("Model loaded: {model_name}"),
                            "success",
                        );
                    }
                    Ok(Err(error)) => {
                        publish_import_message(&weak, &format!("Load failed: {error}"), "danger");
                    }
                    Err(join_error) => {
                        publish_import_message(
                            &weak,
                            &format!("Load task failed: {join_error}"),
                            "danger",
                        );
                    }
                }
            });
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_unload_model(move || {
            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            tokio::spawn(async move {
                let state = shared.state.clone();
                let backend = state.backend.clone();
                let result = tokio::task::spawn_blocking(move || backend.unload()).await;
                let message = match result {
                    Ok(Ok(())) => {
                        state
                            .metrics
                            .model_unloads_total
                            .fetch_add(1, Ordering::Relaxed);
                        "Model unloaded".to_string()
                    }
                    Ok(Err(error)) => format!("Unload failed: {error}"),
                    Err(join_error) => format!("Unload task failed: {join_error}"),
                };
                publish_import_message(&weak, &message, "neutral");
            });
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_make_active(move |id| {
            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            tokio::spawn(async move {
                let mut registry = shared.state.registry.write().await;
                match registry.set_active(ModelId(id.to_string())) {
                    Ok(()) => publish_import_message(&weak, "Active model updated", "success"),
                    Err(error) => publish_import_message(
                        &weak,
                        &format!("Could not select: {error}"),
                        "danger",
                    ),
                }
            });
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_import_model(move |path| {
            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            let path = path.to_string();
            tokio::spawn(async move {
                let state = shared.state.clone();
                let budget_bytes = {
                    let budget = state.memory_budget.read().await;
                    budget.weight_streaming_budget.as_bytes()
                };
                match ModelImporter::import_file(&path, budget_bytes) {
                    Ok(descriptor) => {
                        let name = descriptor.name.clone();
                        let parameters = descriptor.parameter_count;
                        let mut registry = state.registry.write().await;
                        let _ = registry.register(descriptor);
                        publish_import_message(
                            &weak,
                            &format!("Successfully imported '{name}' ({parameters} parameters)"),
                            "success",
                        );
                    }
                    Err(error) => {
                        publish_import_message(&weak, &format!("Import failed: {error}"), "danger");
                    }
                }
            });
        });
    }

    fn bind_settings_callbacks(&self) {
        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_apply_settings(
            move |mode, context, resident_mib, kv_mib, threads, pin, fallback| {
                let shared = Arc::clone(&shared);
                let weak = weak.clone();
                let config = match parse_settings(
                    &mode,
                    &context,
                    &resident_mib,
                    &kv_mib,
                    &threads,
                    pin,
                    fallback,
                ) {
                    Ok(config) => config,
                    Err(error) => {
                        publish_settings_message(
                            &shared,
                            &weak,
                            &format!("Settings rejected: {error}"),
                            "danger",
                        );
                        return;
                    }
                };
                tokio::spawn(async move {
                    let state = shared.state.clone();
                    let previous = state.backend.runtime_config();
                    let backend = state.backend.clone();
                    let config_for_apply = config.clone();
                    let applied = tokio::task::spawn_blocking(move || {
                        backend.set_runtime_config(config_for_apply)
                    })
                    .await;

                    let message = match applied {
                        Ok(Ok(())) => {
                            let settings = RuntimeSettings::from_backend(config);
                            let path = state.settings_path().to_path_buf();
                            match tokio::task::spawn_blocking(move || settings.save_atomic(&path))
                                .await
                            {
                                Ok(Ok(())) => {
                                    "Settings saved; they apply at the next model load.".to_string()
                                }
                                Ok(Err(error)) => {
                                    if let Some(previous) = previous {
                                        let backend = state.backend.clone();
                                        let _ = tokio::task::spawn_blocking(move || {
                                            backend.set_runtime_config(previous)
                                        })
                                        .await;
                                    }
                                    format!("Settings were not saved: {error}")
                                }
                                Err(join_error) => {
                                    format!("Settings save task failed: {join_error}")
                                }
                            }
                        }
                        Ok(Err(error)) => format!("Settings rejected: {error}"),
                        Err(join_error) => format!("Settings task failed: {join_error}"),
                    };
                    let tone = if message.starts_with("Settings rejected") {
                        "danger"
                    } else if message.starts_with("Settings saved") {
                        "success"
                    } else {
                        "warning"
                    };
                    publish_settings_message(&shared, &weak, &message, tone);
                });
            },
        );
    }

    fn bind_ai_callbacks(&self) {
        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_send_request(move || {
            let Some(window) = weak.upgrade() else {
                return;
            };
            let prompt = window.get_ai_prompt().to_string();
            if prompt.trim().is_empty() {
                publish_ai_error(&shared, &weak, "Write a prompt before sending a request.");
                return;
            }
            let max_tokens = window
                .get_ai_max_tokens()
                .trim()
                .parse::<usize>()
                .unwrap_or(128);
            let temperature = window
                .get_ai_temperature()
                .trim()
                .parse::<f32>()
                .unwrap_or(0.7);

            {
                let mut ai = match shared.ai.lock() {
                    Ok(ai) => ai,
                    Err(_) => return,
                };
                ai.state = "running".into();
                ai.tone = "info".into();
                ai.error.clear();
            }
            let _ = weak.upgrade_in_event_loop(|ui| ui.set_ai_running(true));

            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            tokio::spawn(async move {
                let backend = shared.state.backend.clone();
                let messages = vec![ChatMessage {
                    role: "user".into(),
                    content: prompt,
                }];
                let params = GenerationParams {
                    max_tokens,
                    temperature,
                    ..GenerationParams::default()
                };
                let cancel = Arc::new(std::sync::atomic::AtomicI32::new(0));
                let started = Instant::now();
                let result = tokio::task::spawn_blocking(move || {
                    backend.generate_chat_cancelable(&messages, &params, cancel)
                })
                .await;
                let elapsed = started.elapsed();

                let outcome = match result {
                    Ok(Ok(result)) => {
                        let seconds = elapsed.as_secs_f64();
                        let speed = if seconds > 0.0 {
                            format!("{:.2}", result.generated_tokens as f64 / seconds)
                        } else {
                            "0.00".to_string()
                        };
                        AiOutcome {
                            state: "done".into(),
                            tone: "success".into(),
                            response: result.text,
                            elapsed: view_state::format_millis(elapsed.as_millis()),
                            tokens: result.generated_tokens.to_string(),
                            prompt_tokens: result.prompt_tokens.to_string(),
                            error: String::new(),
                            tokens_per_second: speed,
                            last_latency: view_state::format_millis(elapsed.as_millis()),
                        }
                    }
                    Ok(Err(error)) => {
                        let cancelled = error.to_string().to_lowercase().contains("cancel");
                        AiOutcome {
                            state: if cancelled { "cancelled" } else { "failed" }.into(),
                            tone: "danger".into(),
                            error: error.to_string(),
                            elapsed: view_state::format_millis(elapsed.as_millis()),
                            ..AiOutcome::default()
                        }
                    }
                    Err(join_error) => AiOutcome {
                        state: "failed".into(),
                        tone: "danger".into(),
                        error: format!("the generation task failed: {join_error}"),
                        elapsed: view_state::format_millis(elapsed.as_millis()),
                        ..AiOutcome::default()
                    },
                };
                if let Ok(mut ai) = shared.ai.lock() {
                    *ai = outcome;
                }
                publish_snapshot(&shared, &weak);
            });
        });

        let shared = Arc::clone(&self.shared);
        self.window.on_cancel_request(move || {
            shared.state.backend.cancel_current_generation();
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_clear_response(move || {
            if let Ok(mut ai) = shared.ai.lock() {
                *ai = AiOutcome::idle();
            }
            publish_snapshot(&shared, &weak);
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_copy_response(move || {
            let Some(window) = weak.upgrade() else {
                return;
            };
            let text = window.get_view().ai_response.to_string();
            if text.is_empty() {
                publish_ai_error(&shared, &weak, "There is no response to copy yet.");
                return;
            }
            let message = match copy_to_clipboard(&text) {
                Ok(()) => "The response was copied to the clipboard.".to_string(),
                Err(error) => format!("The response could not be copied: {error}"),
            };
            publish_ai_error(&shared, &weak, &message);
        });
    }

    fn bind_api_callbacks(&self) {
        let probe_shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_test_connection(move || {
            let shared = Arc::clone(&probe_shared);
            let weak = weak.clone();
            tokio::spawn(async move {
                let address = shared.state.server_address.clone();
                let url = format!("http://{address}/health");
                publish_probe(
                    &shared,
                    &weak,
                    "Contacting the local server...",
                    "info",
                    "neutral",
                );
                let result =
                    tokio::task::spawn_blocking(move || crate::hf::http_get(&url, None)).await;
                match result {
                    Ok(Ok(body)) => publish_probe(
                        &shared,
                        &weak,
                        &format!("The server answered: {body}"),
                        "success",
                        "success",
                    ),
                    Ok(Err(error)) => publish_probe(
                        &shared,
                        &weak,
                        &format!("The connection failed: {error}"),
                        "danger",
                        "danger",
                    ),
                    Err(join_error) => publish_probe(
                        &shared,
                        &weak,
                        &format!("The probe task failed: {join_error}"),
                        "danger",
                        "danger",
                    ),
                }
            });
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_copy_url(move || {
            let Some(window) = weak.upgrade() else {
                return;
            };
            let url = window.get_view().api_base_url.to_string();
            let message = match copy_to_clipboard(&url) {
                Ok(()) => "The API URL was copied to the clipboard.".to_string(),
                Err(error) => format!("The API URL could not be copied: {error}"),
            };
            publish_probe(&shared, &weak, &message, "info", "neutral");
        });
    }

    fn bind_hf_callbacks(&self) {
        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_hf_search(move |query| {
            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            let query = query.to_string();
            if query.trim().is_empty() {
                return;
            }
            set_hf_status(&weak, "Searching the Hugging Face Hub...", true);
            tokio::spawn(async move {
                let downloader = shared.state.hf.clone();
                let result = tokio::task::spawn_blocking(move || downloader.search(&query)).await;
                match result {
                    Ok(Ok(repositories)) => {
                        let rows: Vec<HfRepo> = repositories
                            .into_iter()
                            .map(|id| HfRepo { id: id.into() })
                            .collect();
                        set_hf_repositories(&weak, rows);
                        set_hf_status(&weak, "", false);
                    }
                    Ok(Err(error)) => {
                        set_hf_message(&weak, &format!("The search failed: {error}"), "danger");
                        set_hf_status(&weak, "", false);
                    }
                    Err(join_error) => {
                        set_hf_message(
                            &weak,
                            &format!("The search task failed: {join_error}"),
                            "danger",
                        );
                        set_hf_status(&weak, "", false);
                    }
                }
            });
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_hf_select_repo(move |repository| {
            let shared = Arc::clone(&shared);
            let weak = weak.clone();
            let repository = repository.to_string();
            set_hf_selected_repository(&weak, &repository);
            set_hf_status(&weak, "Reading the repository file list...", true);
            tokio::spawn(async move {
                let downloader = shared.state.hf.clone();
                let target = repository.clone();
                let result =
                    tokio::task::spawn_blocking(move || downloader.model_info(&target)).await;
                match result {
                    Ok(Ok(info)) => {
                        let files = gguf_files(&info);
                        set_hf_files(&weak, files);
                        set_hf_status(&weak, "", false);
                    }
                    Ok(Err(error)) => {
                        set_hf_message(&weak, &format!("The file list failed: {error}"), "danger");
                        set_hf_status(&weak, "", false);
                    }
                    Err(join_error) => {
                        set_hf_message(
                            &weak,
                            &format!("The file list task failed: {join_error}"),
                            "danger",
                        );
                        set_hf_status(&weak, "", false);
                    }
                }
            });
        });

        let weak = self.window.as_weak();
        self.window.on_hf_select_file(move |file| {
            set_hf_selected_file(&weak, file.as_ref());
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window
            .on_hf_download(move |repository, file, destination| {
                let shared = Arc::clone(&shared);
                let weak = weak.clone();
                let repository = repository.to_string();
                let file = file.to_string();
                let destination = if destination.trim().is_empty() {
                    "models".to_string()
                } else {
                    destination.to_string()
                };
                tokio::spawn(async move {
                    let state = shared.state.clone();
                    let budget_bytes = {
                        let budget = state.memory_budget.read().await;
                        budget.weight_streaming_budget.as_bytes()
                    };
                    let downloader = state.hf.clone();
                    let registry = state.registry.clone();
                    let repo = repository.clone();
                    let name = file.clone();
                    let folder = PathBuf::from(destination);
                    let result = tokio::task::spawn_blocking(move || {
                        downloader.start_download(
                            repo,
                            name,
                            "main".to_string(),
                            folder,
                            None,
                            budget_bytes,
                            registry,
                        )
                    })
                    .await;
                    match result {
                        Ok(Ok(_id)) => {
                            set_hf_message(&weak, "The download was started.", "success");
                        }
                        Ok(Err(error)) => {
                            set_hf_message(
                                &weak,
                                &format!("The download failed: {error}"),
                                "danger",
                            );
                        }
                        Err(join_error) => {
                            set_hf_message(
                                &weak,
                                &format!("The download task failed: {join_error}"),
                                "danger",
                            );
                        }
                    }
                });
            });

        let shared = Arc::clone(&self.shared);
        self.window.on_hf_pause(move |id| {
            shared.state.hf.pause(id.as_ref());
        });

        let shared = Arc::clone(&self.shared);
        self.window.on_hf_resume(move |id| {
            shared.state.hf.resume(id.as_ref());
        });

        let shared = Arc::clone(&self.shared);
        self.window.on_hf_cancel(move |id| {
            shared.state.hf.cancel(id.as_ref());
        });
    }

    fn bind_appearance_callbacks(&self) {
        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_set_theme(move |theme| {
            let Some(window) = weak.upgrade() else {
                return;
            };
            let Some(preference) = ThemePreference::parse(&theme) else {
                return;
            };
            let mut preferences = shared.preferences();
            preferences.theme = preference;
            window.set_settings_theme(SharedString::from(preference.as_str()));
            let path = shared.preferences_path.clone();
            let saved = preferences.clone();
            if let Err(error) = saved.save_atomic(&path) {
                tracing::warn!("interface preferences could not be saved: {error}");
            }
            if let Ok(mut slot) = shared.preferences.lock() {
                *slot = preferences;
            }
            let dark = view_state::resolve_dark(
                shared.preferences().theme,
                crate::hardware::windows::system_prefers_light_theme(),
            );
            window.set_dark_theme(dark);
            window.global::<Tokens>().set_dark(dark);
        });

        let shared = Arc::clone(&self.shared);
        let weak = self.window.as_weak();
        self.window.on_set_language(move |language| {
            let Some(window) = weak.upgrade() else {
                return;
            };
            let Some(locale) = i18n::Locale::parse(&language) else {
                return;
            };
            let mut preferences = shared.preferences();
            preferences.language = locale;
            let path = shared.preferences_path.clone();
            let saved = preferences.clone();
            if let Err(error) = saved.save_atomic(&path) {
                tracing::warn!("interface preferences could not be saved: {error}");
            }
            if let Ok(mut slot) = shared.preferences.lock() {
                *slot = preferences;
            }
            if let Ok(mut slot) = shared.strings.lock() {
                *slot = locale.strings();
            }
            window.set_rtl_text(locale.is_rtl());
            window.global::<Tokens>().set_rtl(locale.is_rtl());
            window.set_settings_language(SharedString::from(locale.as_str()));
            publish_snapshot(&shared, &weak);
        });
    }

    /// Run the window and publish a fresh snapshot once per second.
    pub fn run(self) -> Result<()> {
        let timer = slint::Timer::default();
        let weak = self.window.as_weak();
        let shared = Arc::clone(&self.shared);
        let handle = self.handle.clone();

        // The telemetry is refreshed by the runtime already; the interface only
        // reads the published snapshot.
        timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(1000),
            move || {
                let state = shared.state.clone();
                let weak = weak.clone();
                handle.spawn(async move {
                    state.refresh_telemetry().await;
                    let _ = weak.upgrade_in_event_loop(|_| {});
                });
            },
        );

        let publisher = slint::Timer::default();
        let weak = self.window.as_weak();
        let shared = Arc::clone(&self.shared);
        publisher.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(1000),
            move || {
                update_compact(&weak);
                publish_snapshot(&shared, &weak);
                apply_caption_theme(&shared, &weak);
            },
        );
        self.window.run().map_err(|error| {
            crate::core::ZoeError::Validation(format!("Slint UI runtime error: {error}"))
        })
    }
}

/// Collapse the navigation column when the window is too narrow.
///
/// The threshold is measured in logical pixels, so the behaviour is the same
/// on every display scale.
fn update_compact(weak: &slint::Weak<AdminWindow>) {
    let Some(window) = weak.upgrade() else {
        return;
    };
    let size = window.window().size();
    let scale = window.window().scale_factor();
    let logical_width = if scale > 0.0 {
        size.width as f32 / scale
    } else {
        size.width as f32
    };
    window.set_compact(logical_width < 1040.0);
}

/// Tint the native title bar so it belongs to the same product as the
/// interface.
///
/// The window keeps the native Windows frame, so minimise, maximise, restore,
/// close, dragging, resizing, display scaling and the task bar entry stay
/// exactly as Windows defines them. Only the colour of the caption that
/// Windows draws above the client area changes.
fn apply_caption_theme(shared: &Arc<SharedState>, weak: &slint::Weak<AdminWindow>) {
    let dark = shared.is_dark();
    let already = shared
        .caption_theme
        .lock()
        .map(|value| *value)
        .unwrap_or(None);
    if already == Some(dark) {
        return;
    }
    let Some(window) = weak.upgrade() else {
        return;
    };
    let handle = {
        use raw_window_handle_06::{HasWindowHandle, RawWindowHandle};
        let native = window.window().window_handle();
        let borrowed = match native.window_handle() {
            Ok(borrowed) => borrowed,
            Err(_) => return,
        };
        match borrowed.as_raw() {
            RawWindowHandle::Win32(window) => window.hwnd.get(),
            _ => return,
        }
    };
    // The caption colour is the application background in `0x00RRGGBB`.
    let background = if dark { 0x0D_0F_12 } else { 0xFA_FA_FB };
    crate::hardware::windows::set_caption_theme(handle, dark, background);
    if let Ok(mut slot) = shared.caption_theme.lock() {
        *slot = Some(dark);
    }
}

/// Build the snapshot and publish it to the window.
fn publish_snapshot(shared: &Arc<SharedState>, weak: &slint::Weak<AdminWindow>) {
    let preferences = shared.preferences();
    let strings = shared.strings();
    let dark = shared.is_dark();
    let ai = shared
        .ai
        .lock()
        .map(|value| value.clone())
        .unwrap_or_else(|_| AiOutcome::idle());
    let probe = shared
        .probe
        .lock()
        .map(|value| value.clone())
        .unwrap_or_default();
    let settings_message = shared
        .settings_message
        .lock()
        .map(|value| value.clone())
        .unwrap_or_default();
    let view = view_state::build_view(
        &shared.state,
        &preferences,
        &strings,
        &ai,
        &probe,
        &settings_message,
        dark,
    );

    let models = model_entries(&shared.state, &strings);
    let transfers = collect_transfers(&shared.state);
    let panel = shared.hf.lock().ok().map(|value| {
        (
            value.repositories.clone(),
            value.files.clone(),
            value.selected_repository.clone(),
            value.selected_file.clone(),
            value.message.clone(),
            value.message_tone.clone(),
            value.status.clone(),
            value.busy,
        )
    });

    let strings_for_window = strings;
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_strings(strings_for_window);
        ui.set_view(view);
        ui.set_models(slint::ModelRc::new(slint::VecModel::from(models)));
        ui.set_hf_transfers(slint::ModelRc::new(slint::VecModel::from(transfers)));
        if let Some((repositories, files, repository, file, message, tone, status, busy)) = panel {
            ui.set_hf_repos(slint::ModelRc::new(slint::VecModel::from(repositories)));
            ui.set_hf_files(slint::ModelRc::new(slint::VecModel::from(files)));
            ui.set_hf_selected_repo(repository.into());
            ui.set_hf_selected_file(file.into());
            ui.set_hf_message(message.into());
            ui.set_hf_message_tone(tone.into());
            ui.set_hf_status(status.into());
            ui.set_hf_busy(busy);
        }
    });
}

/// The rows of the registered model list.
fn model_entries(state: &AppState, strings: &UiStrings) -> Vec<ModelEntry> {
    let Ok(registry) = state.registry.try_read() else {
        return Vec::new();
    };
    let active = registry.active_model().map(|model| model.id.0.clone());
    let loaded = state.backend.is_model_loaded().then(|| {
        registry
            .list()
            .into_iter()
            .find(|model| model.execution_map_path.is_some())
            .map(|model| model.name)
            .unwrap_or_default()
    });
    let mut entries: Vec<ModelEntry> = registry
        .list()
        .iter()
        .map(|descriptor| {
            view_state::build_model_entry(descriptor, active.as_deref(), loaded.as_deref(), strings)
        })
        .collect();
    entries.sort_by(|left, right| left.name.cmp(&right.name));
    entries
}

/// The transfers the Hugging Face downloader currently reports.
fn collect_transfers(state: &AppState) -> Vec<HfTransfer> {
    state
        .hf
        .list()
        .into_iter()
        .map(|transfer| {
            let progress = if transfer.total_bytes > 0 {
                transfer.downloaded_bytes as f32 / transfer.total_bytes as f32
            } else {
                0.0
            };
            let (status, tone, pausable, resumable, cancellable) = match transfer.status {
                crate::hf::DownloadStatus::Queued => ("Queued", "neutral", false, false, true),
                crate::hf::DownloadStatus::Downloading => {
                    ("Downloading", "info", true, false, true)
                }
                crate::hf::DownloadStatus::Paused => ("Paused", "warning", false, true, true),
                crate::hf::DownloadStatus::Cancelled => {
                    ("Cancelled", "neutral", false, false, false)
                }
                crate::hf::DownloadStatus::Completed => {
                    ("Completed", "success", false, false, false)
                }
                crate::hf::DownloadStatus::Failed => ("Failed", "danger", false, false, true),
            };
            HfTransfer {
                id: transfer.id.clone().into(),
                repo: transfer.repo.clone().into(),
                filename: transfer.filename.clone().into(),
                dest: transfer.dest.clone().into(),
                progress,
                progress_text: format!("{:.0}%", progress * 100.0).into(),
                status: status.to_string().into(),
                speed: format!("{}/s", view_state::format_bytes(transfer.speed_bps)).into(),
                error: transfer.error.unwrap_or_default().into(),
                tone: tone.to_string().into(),
                pausable,
                resumable,
                cancellable,
            }
        })
        .collect()
}

/// Publish a message about the model registry.
fn publish_import_message(weak: &slint::Weak<AdminWindow>, message: &str, tone: &str) {
    let message = message.to_string();
    let tone = tone.to_string();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_import_message(SharedString::from(message));
        ui.set_import_message_tone(SharedString::from(tone));
    });
}

/// Publish a message about the runtime settings.
fn publish_settings_message(
    shared: &Arc<SharedState>,
    weak: &slint::Weak<AdminWindow>,
    message: &str,
    tone: &str,
) {
    if let Ok(mut slot) = shared.settings_message.lock() {
        *slot = (message.to_string(), tone.to_string());
    }
    publish_snapshot(shared, weak);
}

/// Publish a message about the local generation.
fn publish_ai_error(shared: &Arc<SharedState>, weak: &slint::Weak<AdminWindow>, message: &str) {
    if let Ok(mut ai) = shared.ai.lock() {
        ai.error = message.to_string();
    }
    publish_snapshot(shared, weak);
}

/// Publish the outcome of a health probe.
fn publish_probe(
    shared: &Arc<SharedState>,
    weak: &slint::Weak<AdminWindow>,
    message: &str,
    tone: &str,
    health: &str,
) {
    if let Ok(mut probe) = shared.probe.lock() {
        probe.message = message.to_string();
        probe.tone = tone.to_string();
        probe.health = health.to_string();
        probe.health_tone = tone.to_string();
    }
    publish_snapshot(shared, weak);
}

/// Set the status line of the Hugging Face panel.
fn set_hf_status(weak: &slint::Weak<AdminWindow>, status: &str, busy: bool) {
    let status = status.to_string();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_hf_status(SharedString::from(status));
        ui.set_hf_busy(busy);
    });
}

/// Set the message of the Hugging Face panel.
fn set_hf_message(weak: &slint::Weak<AdminWindow>, message: &str, tone: &str) {
    let message = message.to_string();
    let tone = tone.to_string();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_hf_message(SharedString::from(message));
        ui.set_hf_message_tone(SharedString::from(tone));
    });
}

/// Replace the repository list of the Hugging Face panel.
fn set_hf_repositories(weak: &slint::Weak<AdminWindow>, repositories: Vec<HfRepo>) {
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_hf_repos(slint::ModelRc::new(slint::VecModel::from(repositories)));
    });
}

/// Replace the file list of the Hugging Face panel.
fn set_hf_files(weak: &slint::Weak<AdminWindow>, files: Vec<HfFile>) {
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_hf_files(slint::ModelRc::new(slint::VecModel::from(files)));
    });
}

/// Remember the selected repository.
fn set_hf_selected_repository(weak: &slint::Weak<AdminWindow>, repository: &str) {
    let repository = repository.to_string();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_hf_selected_repo(SharedString::from(repository));
        ui.set_hf_selected_file(SharedString::from(""));
    });
}

/// Remember the selected file.
fn set_hf_selected_file(weak: &slint::Weak<AdminWindow>, file: &str) {
    let file = file.to_string();
    let _ = weak.upgrade_in_event_loop(move |ui| {
        ui.set_hf_selected_file(SharedString::from(file));
    });
}

/// The GGUF files a repository publishes.
///
/// The Hugging Face model endpoint answers with the file list of the
/// repository. Only the GGUF files are of interest here, because only those
/// can be imported by the runtime.
fn gguf_files(info: &serde_json::Value) -> Vec<HfFile> {
    let Some(siblings) = info.get("siblings").and_then(|value| value.as_array()) else {
        return Vec::new();
    };
    let mut files: Vec<HfFile> = siblings
        .iter()
        .filter_map(|entry| {
            let path = entry.get("rfilename").and_then(|value| value.as_str())?;
            if !path.to_ascii_lowercase().ends_with(".gguf") {
                return None;
            }
            let size = entry
                .get("size")
                .and_then(|value| value.as_u64())
                .map(view_state::format_bytes)
                .unwrap_or_else(|| "-".to_string());
            Some(HfFile {
                path: path.to_string().into(),
                size: size.into(),
            })
        })
        .collect();
    files.sort_by(|left, right| left.path.cmp(&right.path));
    files
}
