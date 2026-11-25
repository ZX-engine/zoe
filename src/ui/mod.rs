slint::include_modules!();

use crate::app::AppState;
use crate::core::Result;
use crate::inference::BackendStatus;
use crate::mapping::{ExecutionMapPersistence, ExecutionMapValidator};
use crate::model::ModelImporter;
use slint::{ComponentHandle, SharedString};

pub struct AdminUiController {
    window: AdminWindow,
    state: AppState,
    /// Captured while the controller is constructed inside the Tokio runtime,
    /// so callbacks never depend on a thread-local runtime context.
    handle: tokio::runtime::Handle,
}

pub fn run_ui_smoke_test() -> Result<()> {
    std::env::set_var("SLINT_BACKEND", "software");
    let _window = AdminWindow::new().map_err(|e| {
        crate::core::ZoeError::Validation(format!("Failed to initialize Slint UI window: {}", e))
    })?;
    Ok(())
}

fn status_label(status: &BackendStatus) -> String {
    match status {
        BackendStatus::Unloaded => "Unloaded".into(),
        BackendStatus::Ready => "Ready".into(),
        BackendStatus::Busy => "Busy".into(),
        BackendStatus::Error(message) => format!("Error: {message}"),
        BackendStatus::Unavailable(message) => format!("Unavailable: {message}"),
    }
}

impl AdminUiController {
    pub fn new(state: AppState) -> Result<Self> {
        // Enforce software rendering backend for Windows 10 compatibility
        std::env::set_var("SLINT_BACKEND", "software");

        let window = AdminWindow::new().map_err(|e| {
            crate::core::ZoeError::Validation(format!(
                "Failed to initialize Slint UI window: {}",
                e
            ))
        })?;

        let controller = Self {
            window,
            state,
            handle: tokio::runtime::Handle::current(),
        };
        controller.bind_callbacks();
        controller.update_telemetry_properties();
        controller.apply_backend_status();

        Ok(controller)
    }

    fn bind_callbacks(&self) {
        let state_clone = self.state.clone();
        let weak = self.window.as_weak();

        self.window.on_refresh_telemetry(move || {
            let state = state_clone.clone();
            let weak_win = weak.clone();
            tokio::spawn(async move {
                state.refresh_telemetry().await;
                let hw = state.hardware.read().await.clone();
                let _ = weak_win.upgrade_in_event_loop(move |ui| {
                    let mem = &hw.memory;
                    ui.set_ram_total(SharedString::from(mem.display_total()));
                    ui.set_ram_available(SharedString::from(mem.display_available()));
                    ui.set_ram_used(SharedString::from(mem.display_used()));
                    ui.set_ram_load(SharedString::from(mem.display_load()));
                    ui.set_disk_total(SharedString::from(hw.storage.display_total()));
                    ui.set_disk_free(SharedString::from(hw.storage.display_free()));
                });
            });
        });

        let state_clone2 = self.state.clone();
        let weak2 = self.window.as_weak();
        let handle2 = self.handle.clone();

        self.window.on_import_model(move |path_str| {
            let state = state_clone2.clone();
            let weak_win = weak2.clone();
            let path = path_str.to_string();

            handle2.spawn(async move {
                let budget_bytes = {
                    let b = state.memory_budget.read().await;
                    b.weight_streaming_budget.as_bytes()
                };

                match ModelImporter::import_file(&path, budget_bytes) {
                    Ok(descriptor) => {
                        let name = descriptor.name.clone();
                        let param_count = descriptor.parameter_count;
                        let mut reg = state.registry.write().await;
                        let _ = reg.register(descriptor);
                        let count = reg.count() as i32;

                        let _ = weak_win.upgrade_in_event_loop(move |ui| {
                            ui.set_import_result_message(SharedString::from(format!(
                                "Successfully imported '{}' ({} params)",
                                name, param_count
                            )));
                            ui.set_model_count(count);
                        });
                    }
                    Err(e) => {
                        let err_msg = format!("Import failed: {}", e);
                        let _ = weak_win.upgrade_in_event_loop(move |ui| {
                            ui.set_import_result_message(SharedString::from(err_msg));
                        });
                    }
                }
            });
        });

        let state_load = self.state.clone();
        let weak_load = self.window.as_weak();
        let handle_load = self.handle.clone();

        self.window.on_load_model(move || {
            let state = state_load.clone();
            let weak_win = weak_load.clone();
            let weak_win_err = weak_load.clone();

            handle_load.spawn(async move {
                let descriptor = {
                    let registry = state.registry.read().await;
                    registry
                        .active_model()
                        .cloned()
                        .or_else(|| registry.list().into_iter().next())
                };

                let Some(descriptor) = descriptor else {
                    let _ = weak_win_err.upgrade_in_event_loop(|ui| {
                        ui.set_import_result_message(SharedString::from(
                            "Load failed: no model is registered",
                        ));
                    });
                    return;
                };

                let Some(map_path) = descriptor.execution_map_path.clone() else {
                    let _ = weak_win_err.upgrade_in_event_loop(|ui| {
                        ui.set_import_result_message(SharedString::from(
                            "Load failed: model has no persisted execution map",
                        ));
                    });
                    return;
                };

                let backend = state.backend.clone();
                let context_state = state.clone();
                let model_name = descriptor.name.clone();
                let model_id = descriptor.id.clone();
                let loaded = tokio::task::spawn_blocking(move || -> crate::core::Result<()> {
                    let mut map = ExecutionMapPersistence::load_from_file(&map_path)?;
                    // The UI load path consumes the same untrusted persisted
                    // map as the API; validate it before native load.
                    ExecutionMapValidator::validate(&map)?;
                    ExecutionMapValidator::validate_required_tensors(&map)?;
                    // Same documented runtime context override as the API.
                    context_state.apply_context_override(&mut map)?;
                    backend.load_model(&map)
                })
                .await;

                let status = state.backend.current_status();
                let label = status_label(&status);
                match loaded {
                    Ok(Ok(())) => {
                        state
                            .metrics
                            .model_loads_total
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let mut registry = state.registry.write().await;
                        if let Err(error) = registry.set_active(model_id) {
                            tracing::warn!("failed to persist active model: {}", error);
                        }
                        let _ = weak_win.upgrade_in_event_loop(move |ui| {
                            ui.set_loaded_model(SharedString::from(model_name));
                            ui.set_backend_status(SharedString::from(label));
                            ui.set_inference_status(SharedString::from("Native backend ready"));
                            ui.set_import_result_message(SharedString::from(
                                "Model loaded into the native backend",
                            ));
                        });
                    }
                    Ok(Err(error)) => {
                        let message = format!("Load failed: {error}");
                        let _ = weak_win.upgrade_in_event_loop(move |ui| {
                            ui.set_backend_status(SharedString::from(label));
                            ui.set_import_result_message(SharedString::from(message));
                        });
                    }
                    Err(join_error) => {
                        let message = format!("Load task failed: {join_error}");
                        let _ = weak_win.upgrade_in_event_loop(move |ui| {
                            ui.set_import_result_message(SharedString::from(message));
                        });
                    }
                }
            });
        });

        let state_unload = self.state.clone();
        let weak_unload = self.window.as_weak();
        let handle_unload = self.handle.clone();

        self.window.on_unload_model(move || {
            let state = state_unload.clone();
            let weak_win = weak_unload.clone();

            handle_unload.spawn(async move {
                let backend = state.backend.clone();
                let result = tokio::task::spawn_blocking(move || backend.unload()).await;
                let status = state.backend.current_status();
                let label = status_label(&status);
                let message = match result {
                    Ok(Ok(())) => {
                        state
                            .metrics
                            .model_unloads_total
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        "Model unloaded".to_string()
                    }
                    Ok(Err(error)) => format!("Unload failed: {error}"),
                    Err(join_error) => format!("Unload task failed: {join_error}"),
                };
                let _ = weak_win.upgrade_in_event_loop(move |ui| {
                    ui.set_loaded_model(SharedString::from("None"));
                    ui.set_backend_status(SharedString::from(label));
                    ui.set_import_result_message(SharedString::from(message));
                });
            });
        });
    }

    fn apply_backend_status(&self) {
        let status = self.state.backend.current_status();
        self.window
            .set_backend_status(SharedString::from(status_label(&status)));
        if self.state.backend.is_model_loaded() {
            self.window
                .set_inference_status(SharedString::from("Native backend ready"));
        }
    }

    /// Populate the window from the last published state without blocking.
    ///
    /// This must never call `Handle::block_on`: the controller is constructed
    /// inside the Tokio runtime, and blocking there panics at startup. The
    /// telemetry loop publishes fresh values once per second.
    pub fn update_telemetry_properties(&self) {
        if let Ok(hw) = self.state.hardware.try_read() {
            self.window
                .set_cpu_model(SharedString::from(&hw.cpu.model_name));
            self.window.set_cpu_cores(SharedString::from(format!(
                "{} logical threads",
                hw.cpu.logical_cores
            )));
            self.window
                .set_cpu_features(SharedString::from(hw.cpu.feature_summary()));

            self.window
                .set_ram_total(SharedString::from(hw.memory.display_total()));
            self.window
                .set_ram_available(SharedString::from(hw.memory.display_available()));
            self.window
                .set_ram_used(SharedString::from(hw.memory.display_used()));
            self.window
                .set_ram_load(SharedString::from(hw.memory.display_load()));

            self.window
                .set_disk_total(SharedString::from(hw.storage.display_total()));
            self.window
                .set_disk_free(SharedString::from(hw.storage.display_free()));
        }

        if let Ok(budget) = self.state.memory_budget.try_read() {
            self.window.set_working_set_budget(SharedString::from(
                budget.weight_streaming_budget.to_string(),
            ));
            self.window.set_streaming_budget(SharedString::from(
                budget.weight_streaming_budget.to_string(),
            ));
            self.window
                .set_kv_cache_budget(SharedString::from(budget.kv_cache_budget.to_string()));
            self.window
                .set_os_reserved(SharedString::from(budget.os_reserved.to_string()));
        }

        if let Some(memory) = self.state.latest_memory() {
            self.window
                .set_memory_pressure(SharedString::from(format!("{:?}", memory.pressure)));
        }

        self.window.set_api_status(SharedString::from(format!(
            "Listening on http://{}",
            self.state.server_address
        )));

        if let Ok(registry) = self.state.registry.try_read() {
            self.window.set_model_count(registry.count() as i32);
            if let Some(model) = registry.active_model() {
                self.window
                    .set_active_model(SharedString::from(&model.name));
            }
        }
    }

    pub fn run(self) -> Result<()> {
        let timer = slint::Timer::default();
        let weak = self.window.as_weak();
        let state = self.state.clone();
        let handle = self.handle.clone();

        // 1000ms periodic refresh timer
        timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(1000),
            move || {
                let st = state.clone();
                let weak_win = weak.clone();
                handle.spawn(async move {
                    st.refresh_telemetry().await;
                    let hw = st.hardware.read().await.clone();
                    let budget = st.memory_budget.read().await.clone();
                    let memory = st.latest_memory();
                    let _ = weak_win.upgrade_in_event_loop(move |ui| {
                        let mem = &hw.memory;
                        ui.set_ram_total(SharedString::from(mem.display_total()));
                        ui.set_ram_available(SharedString::from(mem.display_available()));
                        ui.set_ram_used(SharedString::from(mem.display_used()));
                        ui.set_ram_load(SharedString::from(mem.display_load()));
                        ui.set_disk_total(SharedString::from(hw.storage.display_total()));
                        ui.set_disk_free(SharedString::from(hw.storage.display_free()));
                        ui.set_kv_cache_budget(SharedString::from(
                            budget.kv_cache_budget.to_string(),
                        ));
                        if let Some(memory) = memory {
                            ui.set_memory_pressure(SharedString::from(format!(
                                "{:?}",
                                memory.pressure
                            )));
                        }
                    });
                });
            },
        );

        self.window.run().map_err(|e| {
            crate::core::ZoeError::Validation(format!("Slint UI runtime error: {}", e))
        })?;

        Ok(())
    }
}
