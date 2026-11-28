use std::net::SocketAddr;
use std::path::PathBuf;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use zoe::api::ApiServer;
use zoe::app::{AppState, RuntimeLifecycle};
use zoe::model::ModelRegistry;
use zoe::ui::AdminUiController;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Initialize structured logging
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "zoe=info,tower_http=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    tracing::info!("Starting ZOE — Phase 2: Runtime Infrastructure & Native Backend");

    // 2. Enforce software rendering backend for Slint on Windows
    std::env::set_var("SLINT_BACKEND", "software");

    // 3. Load configurations or use sensible defaults
    let host = "127.0.0.1";
    let port: u16 = 8080;
    let server_addr: SocketAddr = format!("{}:{}", host, port).parse()?;

    // 4. Initialize model registry
    let registry_path = PathBuf::from("data").join("models.json");
    let registry = ModelRegistry::new(registry_path);

    // 5. Initialize shared AppState. `ZOE_CONTEXT_LENGTH` is the documented
    //    runtime override for the KV-cache context window; the persisted map
    //    and model file are never modified.
    let context_override =
        AppState::parse_context_override(std::env::var("ZOE_CONTEXT_LENGTH").ok().as_deref())?;
    if let Some(context_length) = context_override {
        tracing::info!("Runtime context length override: {context_length} tokens");
    }
    let state =
        AppState::new_with_context_override(registry, server_addr.to_string(), context_override);

    // 5b. Apply persisted backend settings before any model can be loaded.
    //     Settings are validated on read; an invalid document falls back to
    //     defaults with a logged warning instead of preventing startup.
    match state.apply_persisted_settings() {
        Ok(settings) => tracing::info!(
            "Backend settings: mode={:?}, context={:?}, resident_budget={} bytes, \
             kv_budget={} bytes, pin_output_head={}, allow_fallback={}, threads={:?}",
            settings.backend.mode,
            settings.backend.context_length,
            settings.backend.resident_budget_bytes,
            settings.backend.kv_budget_bytes,
            settings.backend.pin_output_head,
            settings.backend.allow_fallback,
            settings.backend.threads,
        ),
        Err(error) => {
            tracing::warn!("Persisted backend settings could not be applied at startup: {error}")
        }
    }

    // 6. Setup graceful shutdown channel owned by AppState
    let shutdown_rx = state.shutdown_receiver();
    let wait_shutdown_rx = shutdown_rx.clone();

    // 7. Spawn background telemetry loop
    RuntimeLifecycle::spawn_telemetry_loop(state.clone(), shutdown_rx.clone());

    // 8. Spawn Axum API server in background tokio task
    let server = ApiServer::new(server_addr, state.clone());
    let server_handle = tokio::spawn(async move {
        if let Err(e) = server.run(shutdown_rx).await {
            tracing::error!("API server encountered fatal error: {}", e);
        }
    });

    // 9. Check CLI arguments for headless mode
    let args: Vec<String> = std::env::args().collect();
    let is_headless = args
        .iter()
        .any(|arg| arg == "--headless" || arg == "--no-ui");
    let is_ui_smoke = args.iter().any(|arg| arg == "--ui-smoke-test");

    if is_ui_smoke {
        tracing::info!("UI smoke test mode: initializing Slint window and exiting.");
        zoe::ui::run_ui_smoke_test()?;
        tracing::info!("UI smoke test OK");
        state.request_shutdown();
        let _ = server_handle.await;
        return Ok(());
    }

    if is_headless {
        tracing::info!("ZOE running in HEADLESS mode (UI disabled). Press Ctrl+C to terminate.");
        RuntimeLifecycle::wait_for_shutdown_or_signal(wait_shutdown_rx).await;
        state.request_shutdown();
    } else {
        tracing::info!("Initializing administrative desktop UI (Software Renderer)...");
        // Slint UI runs on the current thread
        let ui_controller = AdminUiController::new(state.clone())?;
        if let Err(e) = ui_controller.run() {
            tracing::error!("Administrative UI error: {}", e);
        }
        tracing::info!("Administrative UI closed by user. Initiating runtime shutdown...");
        state.request_shutdown();
    }

    // Wait for server to finish draining connections
    let _ = server_handle.await;
    tracing::info!("ZOE runtime shutdown complete.");

    Ok(())
}
