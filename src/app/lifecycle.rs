use super::state::AppState;
use std::time::Duration;
use tokio::sync::watch;

pub struct RuntimeLifecycle;

impl RuntimeLifecycle {
    pub fn spawn_telemetry_loop(state: AppState, mut shutdown_rx: watch::Receiver<bool>) {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(1000));
            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        state.refresh_telemetry().await;
                    }
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            tracing::debug!("Telemetry loop stopping due to shutdown signal.");
                            break;
                        }
                    }
                }
            }
        });
    }

    pub async fn wait_for_shutdown_signal() {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!("Failed to install CTRL+C signal handler: {}", e);
        } else {
            tracing::info!("Received CTRL+C shutdown signal.");
        }
    }

    /// Wait until either CTRL+C is pressed or the runtime shutdown watch is
    /// signalled (for example by `POST /api/runtime/shutdown`).
    ///
    /// Headless mode uses this so an API-requested shutdown terminates the
    /// process cleanly instead of waiting forever for a console event.
    pub async fn wait_for_shutdown_or_signal(mut shutdown_rx: watch::Receiver<bool>) {
        if *shutdown_rx.borrow() {
            return;
        }
        tokio::select! {
            _ = Self::wait_for_shutdown_signal() => {}
            changed = shutdown_rx.changed() => {
                match changed {
                    Ok(()) if *shutdown_rx.borrow() => {
                        tracing::info!("Runtime shutdown requested via API.");
                    }
                    Ok(()) => {}
                    Err(_) => {
                        tracing::warn!("Shutdown channel closed before a shutdown signal.");
                    }
                }
            }
        }
    }
}
