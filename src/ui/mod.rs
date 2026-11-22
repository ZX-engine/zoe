slint::include_modules!();

use crate::app::AppState;
use crate::core::Result;
use crate::memory::MemoryPressureMonitor;
use crate::model::ModelImporter;
use slint::{ComponentHandle, SharedString};

pub struct AdminUiController {
    window: AdminWindow,
    state: AppState,
}

pub fn run_ui_smoke_test() -> Result<()> {
    std::env::set_var("SLINT_BACKEND", "software");
    let _window = AdminWindow::new().map_err(|e| {
        crate::core::ZoeError::Validation(format!("Failed to initialize Slint UI window: {}", e))
    })?;
    Ok(())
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

        let controller = Self { window, state };
        controller.bind_callbacks();
        controller.update_telemetry_properties();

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

        self.window.on_import_model(move |path_str| {
            let state = state_clone2.clone();
            let weak_win = weak2.clone();
            let path = path_str.to_string();

            tokio::spawn(async move {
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
    }

    pub fn update_telemetry_properties(&self) {
        // Read current hardware state
        let rt = tokio::runtime::Handle::current();
        let state = self.state.clone();
        let (hw, budget, reg) = rt.block_on(async {
            (
                state.hardware.read().await.clone(),
                state.memory_budget.read().await.clone(),
                state.registry.read().await.list(),
            )
        });

        // Set CPU properties
        self.window
            .set_cpu_model(SharedString::from(&hw.cpu.model_name));
        self.window.set_cpu_cores(SharedString::from(format!(
            "{} logical threads",
            hw.cpu.logical_cores
        )));
        self.window
            .set_cpu_features(SharedString::from(hw.cpu.feature_summary()));

        // Set RAM properties
        self.window
            .set_ram_total(SharedString::from(hw.memory.display_total()));
        self.window
            .set_ram_available(SharedString::from(hw.memory.display_available()));
        self.window
            .set_ram_used(SharedString::from(hw.memory.display_used()));
        self.window
            .set_ram_load(SharedString::from(hw.memory.display_load()));

        // Set Storage properties
        self.window
            .set_disk_total(SharedString::from(hw.storage.display_total()));
        self.window
            .set_disk_free(SharedString::from(hw.storage.display_free()));

        // Set Memory Budget properties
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

        // Set Memory Pressure
        let pressure_monitor = MemoryPressureMonitor::default();
        let pressure = pressure_monitor.evaluate(hw.memory.memory_load_percent);
        self.window
            .set_memory_pressure(SharedString::from(pressure.to_string()));

        // Set API status & registered models
        self.window.set_api_status(SharedString::from(format!(
            "Listening on http://{}",
            self.state.server_address
        )));
        self.window.set_model_count(reg.len() as i32);
        if let Some(first) = reg.first() {
            self.window
                .set_active_model(SharedString::from(&first.name));
        }
    }

    pub fn run(self) -> Result<()> {
        let timer = slint::Timer::default();
        let weak = self.window.as_weak();
        let state = self.state.clone();

        // 1000ms periodic refresh timer
        timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(1000),
            move || {
                let st = state.clone();
                let weak_win = weak.clone();
                tokio::spawn(async move {
                    st.refresh_telemetry().await;
                    let hw = st.hardware.read().await.clone();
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
            },
        );

        self.window.run().map_err(|e| {
            crate::core::ZoeError::Validation(format!("Slint UI runtime error: {}", e))
        })?;

        Ok(())
    }
}
