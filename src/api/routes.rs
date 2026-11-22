use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use super::errors::OpenAiErrorResponse;
use super::models::{ModelListResponse, ModelObject};
use crate::app::AppState;
use crate::core::types::ModelId;
use crate::model::ModelImporter;

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub runtime: String,
    pub phase: u32,
    pub inference_backend: String,
}

#[derive(Debug, Deserialize)]
pub struct ImportModelRequest {
    pub path: String,
}

#[derive(Debug, Serialize)]
pub struct ImportModelResponse {
    pub success: bool,
    pub model_id: String,
    pub parameter_count: u64,
    pub execution_map_path: Option<String>,
}

pub fn create_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/health", get(health_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{model_id}", get(get_model_handler))
        .route(
            "/v1/chat/completions",
            post(chat_completions_unavailable_handler),
        )
        .route("/api/status", get(status_handler))
        .route("/api/telemetry", get(telemetry_handler))
        .route("/api/models/import", post(import_model_handler))
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let backend_status = state.backend.current_status().await;
    Json(HealthResponse {
        status: "ok".into(),
        runtime: "ZOE".into(),
        phase: 1,
        inference_backend: format!("{:?}", backend_status),
    })
}

async fn list_models_handler(State(state): State<AppState>) -> Json<ModelListResponse> {
    let registry = state.registry.read().await;
    let models = registry.list();
    let objects: Vec<ModelObject> = models
        .into_iter()
        .map(|m| ModelObject {
            id: m.id.0,
            object: "model".into(),
            created: m.created_at_epoch_ms / 1000,
            owned_by: "zoe".into(),
        })
        .collect();

    Json(ModelListResponse::new(objects))
}

async fn get_model_handler(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelObject>, (StatusCode, Json<OpenAiErrorResponse>)> {
    let registry = state.registry.read().await;
    let id = ModelId::from(model_id.clone());
    if let Some(m) = registry.get(&id) {
        Ok(Json(ModelObject {
            id: m.id.0.clone(),
            object: "model".into(),
            created: m.created_at_epoch_ms / 1000,
            owned_by: "zoe".into(),
        }))
    } else {
        Err(OpenAiErrorResponse::not_found(format!(
            "Model '{}' not found",
            model_id
        )))
    }
}

/// Phase 1 contract: strictly return error that inference backend is unavailable.
/// Never fake responses or dummy tokens.
async fn chat_completions_unavailable_handler() -> impl IntoResponse {
    OpenAiErrorResponse::inference_unavailable(
        "Inference execution is unavailable in Phase 1 runtime foundation. Real inference and weight streaming will be activated in Phase 2.",
    )
}

async fn status_handler(State(state): State<AppState>) -> impl IntoResponse {
    let hw = state.hardware.read().await;
    let budget = state.memory_budget.read().await;
    let registry = state.registry.read().await;
    let backend_status = state.backend.current_status().await;

    Json(serde_json::json!({
        "runtime": "ZOE",
        "phase": 1,
        "server_address": state.server_address,
        "backend_status": backend_status,
        "registered_models_count": registry.count(),
        "active_model": registry.active_model().map(|m| &m.name),
        "hardware": *hw,
        "memory_budget": *budget,
    }))
}

async fn telemetry_handler(State(state): State<AppState>) -> impl IntoResponse {
    state.refresh_telemetry().await;
    let hw = state.hardware.read().await;
    Json((*hw).clone())
}

async fn import_model_handler(
    State(state): State<AppState>,
    Json(payload): Json<ImportModelRequest>,
) -> Result<Json<ImportModelResponse>, (StatusCode, Json<OpenAiErrorResponse>)> {
    let budget_bytes = {
        let b = state.memory_budget.read().await;
        b.weight_streaming_budget.as_bytes()
    };

    match ModelImporter::import_file(&payload.path, budget_bytes) {
        Ok(descriptor) => {
            let model_id = descriptor.id.0.clone();
            let param_count = descriptor.parameter_count;
            let map_path = descriptor.execution_map_path.clone();

            let mut registry = state.registry.write().await;
            if let Err(e) = registry.register(descriptor) {
                return Err(OpenAiErrorResponse::bad_request(format!(
                    "Failed to register model: {}",
                    e
                )));
            }

            Ok(Json(ImportModelResponse {
                success: true,
                model_id,
                parameter_count: param_count,
                execution_map_path: map_path,
            }))
        }
        Err(e) => Err(OpenAiErrorResponse::bad_request(format!(
            "Failed to import GGUF model: {}",
            e
        ))),
    }
}
