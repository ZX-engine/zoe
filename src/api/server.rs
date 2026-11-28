use super::routes::create_router;
use crate::app::AppState;
use crate::core::Result;
use std::net::SocketAddr;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tower_http::cors::CorsLayer;

pub struct ApiServer {
    addr: SocketAddr,
    state: AppState,
}

impl ApiServer {
    pub fn new(addr: SocketAddr, state: AppState) -> Self {
        Self { addr, state }
    }

    pub async fn run(self, mut shutdown_rx: watch::Receiver<bool>) -> Result<()> {
        let app = create_router(self.state).layer(CorsLayer::permissive());

        let listener = TcpListener::bind(self.addr).await?;
        tracing::info!("ZOE API server listening on http://{}", self.addr);

        // Connection metadata is what the administrative guard inspects; the
        // listener itself is loopback-only.
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async move {
            while shutdown_rx.changed().await.is_ok() {
                if *shutdown_rx.borrow() {
                    tracing::info!("API server received shutdown signal, draining connections...");
                    break;
                }
            }
        })
        .await?;

        tracing::info!("API server shutdown complete.");
        Ok(())
    }
}
