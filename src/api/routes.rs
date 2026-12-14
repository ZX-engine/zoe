use axum::extract::connect_info::ConnectInfo;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequestParts, Path, State};
use axum::http::request::Parts;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

use super::errors::OpenAiErrorResponse;
use super::hf_handlers::{
    hf_cancel_handler, hf_download_handler, hf_downloads_handler, hf_model_handler,
    hf_pause_handler, hf_resume_handler, hf_search_handler,
};
use super::models::{ModelListResponse, ModelObject};
use crate::app::{AppState, RuntimeSettings};
use crate::core::types::ModelId;
use crate::core::ZoeError;
use crate::inference::{
    BackendRuntimeConfig, BackendStatus, ChatMessage, ExecutionMode, GenerationParams,
    GenerationResult,
};
use crate::mapping::{ExecutionMapPersistence, ExecutionMapValidator};
use crate::model::{ModelImportPolicy, ModelImporter};

const PHASE: u32 = 2;
const DEFAULT_MAX_TOKENS: usize = 128;
const MAX_ALLOWED_TOKENS: usize = 4096;

/// Static browser test page, served from the same loopback origin as the API.
const TEST_PAGE_HTML: &str = include_str!("../../ui/web/index.html");
const TEST_PAGE_CSS: &str = include_str!("../../ui/web/styles.css");
const TEST_PAGE_JS: &str = include_str!("../../ui/web/app.js");
const TEST_PAGE_CSP: &str = "default-src 'self'; connect-src 'self'; img-src 'self' data:; \
                             style-src 'self'; script-src 'self'; base-uri 'none'; form-action 'self'";

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub runtime: String,
    pub phase: u32,
    pub inference_backend: String,
    pub instance_id: String,
    pub pid: u32,
}

#[derive(Debug, Deserialize)]
pub struct ImportModelRequest {
    pub path: String,
    /// Explicit Phase 5 authorization: the combined shard fingerprint of the
    /// one 14B test artifact. Absent means the default test-stage 1B policy.
    #[serde(default)]
    pub authorized_14b_fingerprint: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ImportModelResponse {
    pub success: bool,
    pub model_id: String,
    pub parameter_count: u64,
    pub stage_policy: String,
    pub execution_map_path: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub seed: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: ChatUsage,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct LoadModelResponse {
    pub success: bool,
    pub model_id: String,
    pub parameter_count: u64,
    pub backend_status: BackendStatus,
}

/// Restricts mutating administrative endpoints to loopback peers.
///
/// The server already binds `127.0.0.1`, so this is defence in depth against
/// an accidental future bind or a proxy that forwards a non-loopback peer.
/// Requests without connection metadata (in-process tests) are allowed; the
/// listener is the authority in that case.
struct AdminAccess;

impl FromRequestParts<AppState> for AdminAccess {
    type Rejection = (StatusCode, Json<OpenAiErrorResponse>);

    async fn from_request_parts(
        parts: &mut Parts,
        _state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        let peer = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|info| info.0);
        match peer {
            Some(address) if !address.ip().is_loopback() => Err(OpenAiErrorResponse::forbidden(
                "administrative endpoints accept loopback clients only",
            )),
            _ => Ok(Self),
        }
    }
}

pub fn create_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(test_page_handler))
        .route("/ui/app.css", get(test_page_css_handler))
        .route("/ui/app.js", get(test_page_js_handler))
        .route("/health", get(health_handler))
        .route("/v1/health", get(health_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{model_id}", get(get_model_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/api/status", get(status_handler))
        .route("/api/telemetry", get(telemetry_handler))
        .route("/metrics", get(metrics_handler))
        .route(
            "/api/settings",
            get(get_settings_handler).post(update_settings_handler),
        )
        .route("/api/models/import", post(import_model_handler))
        .route("/api/models/{model_id}/load", post(load_model_handler))
        .route("/api/hf/search", get(hf_search_handler))
        .route("/api/hf/model", get(hf_model_handler))
        .route("/api/hf/download", post(hf_download_handler))
        .route("/api/hf/downloads", get(hf_downloads_handler))
        .route("/api/hf/downloads/{id}/cancel", post(hf_cancel_handler))
        .route("/api/hf/downloads/{id}/pause", post(hf_pause_handler))
        .route("/api/hf/downloads/{id}/resume", post(hf_resume_handler))
        .route("/api/runtime/unload", post(unload_model_handler))
        .route("/api/runtime/shutdown", post(shutdown_handler))
        .with_state(state)
}

fn static_response(content_type: &'static str, body: &'static str) -> impl IntoResponse {
    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static(content_type),
    );
    headers.insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(TEST_PAGE_CSP),
    );
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    (headers, body)
}

async fn test_page_handler() -> impl IntoResponse {
    static_response("text/html; charset=utf-8", TEST_PAGE_HTML)
}

async fn test_page_css_handler() -> impl IntoResponse {
    static_response("text/css; charset=utf-8", TEST_PAGE_CSS)
}

async fn test_page_js_handler() -> impl IntoResponse {
    static_response("application/javascript; charset=utf-8", TEST_PAGE_JS)
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    let backend_status = state.backend.current_status();
    Json(HealthResponse {
        status: "ok".into(),
        runtime: "ZOE".into(),
        phase: PHASE,
        inference_backend: format!("{:?}", backend_status),
        instance_id: state.instance_id.clone(),
        pid: std::process::id(),
    })
}

async fn list_models_handler(State(state): State<AppState>) -> Json<ModelListResponse> {
    let registry = state.registry.read().await;
    let objects: Vec<ModelObject> = registry
        .list()
        .into_iter()
        .map(|model| ModelObject {
            id: model.id.0,
            object: "model".into(),
            created: model.created_at_epoch_ms / 1000,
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
    if let Some(model) = registry.get(&id) {
        Ok(Json(ModelObject {
            id: model.id.0.clone(),
            object: "model".into(),
            created: model.created_at_epoch_ms / 1000,
            owned_by: "zoe".into(),
        }))
    } else {
        Err(OpenAiErrorResponse::not_found(format!(
            "Model '{}' not found",
            model_id
        )))
    }
}

fn backend_error(status: BackendStatus) -> (StatusCode, Json<OpenAiErrorResponse>) {
    match status {
        BackendStatus::Unloaded => OpenAiErrorResponse::model_not_loaded(
            "No model is loaded. POST /api/models/{id}/load first.",
        ),
        BackendStatus::Unavailable(reason) => OpenAiErrorResponse::inference_unavailable(reason),
        BackendStatus::Error(message) => OpenAiErrorResponse::inference_unavailable(message),
        BackendStatus::Ready | BackendStatus::Busy => OpenAiErrorResponse::inference_unavailable(
            "Backend reported ready but rejected the request.",
        ),
    }
}

fn validate_chat_request(
    request: &ChatCompletionRequest,
) -> Result<GenerationParams, (StatusCode, Json<OpenAiErrorResponse>)> {
    if request.messages.is_empty() {
        return Err(OpenAiErrorResponse::bad_request(
            "messages must contain at least one entry",
        ));
    }
    for (index, message) in request.messages.iter().enumerate() {
        if message.role != "system" && message.role != "user" && message.role != "assistant" {
            return Err(OpenAiErrorResponse::bad_request(format!(
                "messages[{index}].role '{}' is not one of system, user, assistant",
                message.role
            )));
        }
        if message.content.trim().is_empty() {
            return Err(OpenAiErrorResponse::bad_request(format!(
                "messages[{index}].content must not be empty"
            )));
        }
    }
    if request.stream == Some(true) {
        return Err(OpenAiErrorResponse::unsupported_parameter(
            "stream=true is not implemented. Token-level SSE streaming is not available in this build.",
        ));
    }

    let max_tokens = request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 || max_tokens > MAX_ALLOWED_TOKENS {
        return Err(OpenAiErrorResponse::bad_request(format!(
            "max_tokens must be between 1 and {MAX_ALLOWED_TOKENS}, got {max_tokens}"
        )));
    }

    let temperature = request.temperature.unwrap_or(0.7);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(OpenAiErrorResponse::bad_request(
            "temperature must be a finite value between 0.0 and 2.0",
        ));
    }

    let top_p = request.top_p.unwrap_or(0.95);
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err(OpenAiErrorResponse::bad_request(
            "top_p must be a finite value between 0.0 and 1.0",
        ));
    }

    let top_k = request.top_k.unwrap_or(40);
    if top_k < 0 {
        return Err(OpenAiErrorResponse::bad_request(
            "top_k must be zero (disabled) or positive",
        ));
    }

    Ok(GenerationParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed: request.seed.unwrap_or(0x5EED_1234),
    })
}

/// Sets the cancellation flag when the handler future is dropped.
///
/// Axum drops the response future when the client disconnects. Dropping this
/// guard therefore asks the native decode loop to stop at its next check
/// instead of running a completion nobody will receive.
struct CancellationGuard(Arc<AtomicI32>);

impl Drop for CancellationGuard {
    fn drop(&mut self) {
        self.0.store(1, Ordering::SeqCst);
    }
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(request) = match payload {
        Ok(payload) => payload,
        Err(rejection) => {
            state
                .metrics
                .rejected_requests_total
                .fetch_add(1, Ordering::Relaxed);
            return OpenAiErrorResponse::bad_request(format!("invalid request body: {rejection}"))
                .into_response();
        }
    };

    let params = match validate_chat_request(&request) {
        Ok(params) => params,
        Err(error) => {
            state
                .metrics
                .rejected_requests_total
                .fetch_add(1, Ordering::Relaxed);
            return error.into_response();
        }
    };

    let status = state.backend.current_status();
    if !matches!(status, BackendStatus::Ready | BackendStatus::Busy) {
        state
            .metrics
            .rejected_requests_total
            .fetch_add(1, Ordering::Relaxed);
        return backend_error(status).into_response();
    }

    let model_name = match request.model.clone() {
        Some(name) => name,
        None => {
            let registry = state.registry.read().await;
            registry
                .active_model()
                .map(|model| model.name.clone())
                .unwrap_or_else(|| "zoe".into())
        }
    };

    let backend = state.backend.clone();
    let messages = request.messages.clone();
    let metrics = state.metrics.clone();
    let cancel = Arc::new(AtomicI32::new(0));
    let guard = CancellationGuard(cancel.clone());
    metrics
        .inference_requests_total
        .fetch_add(1, Ordering::Relaxed);

    let join = tokio::task::spawn_blocking(move || -> crate::core::Result<GenerationResult> {
        backend.generate_chat_cancelable(&messages, &params, cancel)
    })
    .await;
    drop(guard);

    let result = match join {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            return match error {
                ZoeError::Cancelled(message) => {
                    metrics
                        .cancelled_requests_total
                        .fetch_add(1, Ordering::Relaxed);
                    OpenAiErrorResponse::cancelled(message).into_response()
                }
                ZoeError::InferenceUnavailable(message) => {
                    metrics
                        .inference_errors_total
                        .fetch_add(1, Ordering::Relaxed);
                    OpenAiErrorResponse::inference_unavailable(message).into_response()
                }
                other => {
                    metrics
                        .inference_errors_total
                        .fetch_add(1, Ordering::Relaxed);
                    OpenAiErrorResponse::inference_unavailable(other.to_string()).into_response()
                }
            };
        }
        Err(join_error) => {
            metrics
                .inference_errors_total
                .fetch_add(1, Ordering::Relaxed);
            return OpenAiErrorResponse::inference_unavailable(format!(
                "inference task failed: {join_error}"
            ))
            .into_response();
        }
    };

    metrics.prompt_tokens_total.fetch_add(
        result.prompt_tokens as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    metrics.generated_tokens_total.fetch_add(
        result.generated_tokens as u64,
        std::sync::atomic::Ordering::Relaxed,
    );

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Json(ChatCompletionResponse {
        id: format!("chatcmpl-{created}-{}", result.generated_tokens),
        object: "chat.completion".into(),
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: result.text,
            },
            finish_reason: result.finish_reason,
        }],
        usage: ChatUsage {
            prompt_tokens: result.prompt_tokens,
            completion_tokens: result.generated_tokens,
            total_tokens: result.prompt_tokens.saturating_add(result.generated_tokens),
        },
    })
    .into_response()
}

async fn status_handler(State(state): State<AppState>) -> impl IntoResponse {
    let hw = state.hardware.read().await;
    let budget = state.memory_budget.read().await;
    let registry = state.registry.read().await;
    let backend_status = state.backend.current_status();
    let backend_name = state.backend.backend_name();
    let memory = state.latest_memory();
    let metrics = state.metrics.snapshot();
    let execution_mode = state.backend.execution_mode();
    let execution_mode_label = execution_mode
        .map(ExecutionMode::label)
        .unwrap_or("Unavailable");
    let execution_note = state.backend.execution_note();
    let streaming = state.backend.streaming_stats();
    let runtime_config = state.backend.runtime_config();
    let backend_available = state.backend.is_operational();
    let model_loaded = state.backend.is_model_loaded();
    let generating = state.backend.is_generating();
    let model_runtime = state.backend.loaded_model_metrics();

    Json(serde_json::json!({
        "runtime": "ZOE",
        "phase": PHASE,
        "instance_id": state.instance_id,
        "pid": std::process::id(),
        "server_address": state.server_address,
        "backend_status": backend_status,
        "backend_name": backend_name,
        "backend_available": backend_available,
        "model_loaded": model_loaded,
        "generating": generating,
        "model_runtime": model_runtime,
        "execution_mode": execution_mode,
        "execution_mode_label": execution_mode_label,
        "execution_note": execution_note,
        "streaming": streaming,
        "runtime_config": runtime_config,
        "registered_models_count": registry.count(),
        "active_model": registry.active_model().map(|m| &m.name),
        "hardware": *hw,
        "memory_budget": *budget,
        "memory": memory,
        "metrics": metrics,
        "model_policy": {
            "stage": ModelImportPolicy::test_stage_1b().stage_label,
            "max_parameters": ModelImportPolicy::test_stage_1b().max_parameters,
        },
    }))
}

async fn get_settings_handler(State(state): State<AppState>) -> impl IntoResponse {
    let config = state.backend.runtime_config().unwrap_or_default();
    let model_loaded = state.backend.is_model_loaded();
    let execution_mode = state.backend.execution_mode();
    let execution_mode_label = execution_mode
        .map(ExecutionMode::label)
        .unwrap_or("Unavailable");
    Json(serde_json::json!({
        "success": true,
        "backend": config,
        "model_loaded": model_loaded,
        "requires_unload": model_loaded,
        "settings_path": state.settings_path().display().to_string(),
        "execution_mode": execution_mode,
        "execution_mode_label": execution_mode_label,
    }))
}

/// Validate, apply and persist backend settings for the next load.
///
/// The in-memory change is applied first so the lifecycle can reject it while
/// a model is loaded. If the disk write fails, the previous configuration is
/// restored; the API never reports success for a setting that was not saved.
async fn update_settings_handler(
    State(state): State<AppState>,
    _admin: AdminAccess,
    payload: Result<Json<BackendRuntimeConfig>, JsonRejection>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<OpenAiErrorResponse>)> {
    let Json(config) = payload.map_err(|rejection| {
        OpenAiErrorResponse::bad_request(format!("invalid request body: {rejection}"))
    })?;
    config.validate().map_err(|error| {
        OpenAiErrorResponse::bad_request(format!("invalid backend settings: {error}"))
    })?;
    if state.backend.is_model_loaded() {
        return Err(OpenAiErrorResponse::conflict(
            "unload the model before changing backend settings; the reported mode must describe the running process",
            "settings_require_unload",
        ));
    }

    let previous = state.backend.runtime_config();
    state
        .backend
        .set_runtime_config(config.clone())
        .map_err(|error| match error {
            ZoeError::Validation(message) => OpenAiErrorResponse::bad_request(message),
            other => OpenAiErrorResponse::inference_unavailable(other.to_string()),
        })?;

    let settings = RuntimeSettings::from_backend(config.clone());
    if let Err(error) = settings.save_atomic(state.settings_path()) {
        if let Some(previous) = previous {
            if let Err(rollback) = state.backend.set_runtime_config(previous) {
                tracing::error!(
                    "failed to restore backend settings after a save error: {rollback}"
                );
            }
        }
        return Err(OpenAiErrorResponse::inference_unavailable(format!(
            "backend settings were not persisted: {error}"
        )));
    }

    Ok(Json(serde_json::json!({
        "success": true,
        "backend": config,
        "settings_path": state.settings_path().display().to_string(),
        "requires_unload": false,
    })))
}

async fn telemetry_handler(State(state): State<AppState>) -> impl IntoResponse {
    state.refresh_telemetry().await;
    let hw = state.hardware.read().await;
    let memory = state.latest_memory();
    Json(serde_json::json!({
        "hardware": *hw,
        "memory": memory,
    }))
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    let metrics = state.metrics.snapshot();
    let backend_status = state.backend.current_status();
    let memory = state.latest_memory();
    let memory_pressure = memory.as_ref().map(|m| m.pressure);
    let memory_sampled_at = memory.as_ref().map(|m| m.sampled_at_epoch_ms);
    Json(serde_json::json!({
        "runtime": "ZOE",
        "phase": PHASE,
        "instance_id": state.instance_id,
        "pid": std::process::id(),
        "metrics": metrics,
        "backend_status": backend_status,
        "model_runtime": state.backend.loaded_model_metrics(),
        "memory_pressure": memory_pressure,
        "memory_sampled_at_epoch_ms": memory_sampled_at,
    }))
}

async fn import_model_handler(
    State(state): State<AppState>,
    _admin: AdminAccess,
    payload: Result<Json<ImportModelRequest>, JsonRejection>,
) -> Result<Json<ImportModelResponse>, (StatusCode, Json<OpenAiErrorResponse>)> {
    let Json(payload) = payload.map_err(|rejection| {
        OpenAiErrorResponse::bad_request(format!("invalid request body: {rejection}"))
    })?;
    let ImportModelRequest {
        path,
        authorized_14b_fingerprint,
    } = payload;
    let policy = match authorized_14b_fingerprint {
        Some(fingerprint) => ModelImportPolicy::phase5_authorized_14b(&fingerprint),
        None => ModelImportPolicy::test_stage_1b(),
    };
    let stage_policy = policy.stage_label.clone();

    let live_budget_bytes = {
        let budget = state.memory_budget.read().await;
        budget.weight_streaming_budget.as_bytes()
    };
    // Compilation validates the largest execution group against this limit,
    // but allocates nothing. Use the configured streaming cache size when it
    // is larger than the live memory share so a split model whose output head
    // exceeds the momentary live share can still be imported; the streaming
    // loader still enforces the real live budget at load time.
    let configured_budget_bytes = state
        .backend
        .runtime_config()
        .map(|config| config.resident_budget_bytes)
        .unwrap_or(live_budget_bytes);
    let budget_bytes = configured_budget_bytes.max(live_budget_bytes);

    let imported = tokio::task::spawn_blocking(move || {
        ModelImporter::import_file_with_policy(&path, budget_bytes, &policy)
    })
    .await
    .map_err(|error| {
        OpenAiErrorResponse::bad_request(format!("model import task failed: {error}"))
    })?;

    match imported {
        Ok(descriptor) => {
            let model_id = descriptor.id.0.clone();
            let parameter_count = descriptor.parameter_count;
            let map_path = descriptor.execution_map_path.clone();

            let mut registry = state.registry.write().await;
            if let Err(error) = registry.register(descriptor) {
                return Err(OpenAiErrorResponse::bad_request(format!(
                    "Failed to register model: {error}"
                )));
            }

            Ok(Json(ImportModelResponse {
                success: true,
                model_id,
                parameter_count,
                stage_policy,
                execution_map_path: map_path,
            }))
        }
        Err(error) => Err(OpenAiErrorResponse::bad_request(format!(
            "Failed to import GGUF model: {error}"
        ))),
    }
}

async fn load_model_handler(
    State(state): State<AppState>,
    _admin: AdminAccess,
    Path(model_id): Path<String>,
) -> Result<Json<LoadModelResponse>, (StatusCode, Json<OpenAiErrorResponse>)> {
    let id = ModelId::from(model_id.clone());
    let descriptor = {
        let registry = state.registry.read().await;
        registry.get(&id).cloned()
    };
    let descriptor = descriptor
        .ok_or_else(|| OpenAiErrorResponse::not_found(format!("Model '{}' not found", model_id)))?;

    let map_path = descriptor.execution_map_path.clone().ok_or_else(|| {
        OpenAiErrorResponse::bad_request(format!(
            "Model '{}' has no persisted execution map; re-import it",
            model_id
        ))
    })?;

    if !state.backend.is_operational() {
        return Err(backend_error(state.backend.current_status()));
    }

    let backend = state.backend.clone();
    let parameter_count = descriptor.parameter_count;
    let context_state = state.clone();
    let loaded = tokio::task::spawn_blocking(move || -> crate::core::Result<()> {
        let mut map = ExecutionMapPersistence::load_from_file(&map_path)?;
        // A persisted map is untrusted input on the load path: it may have
        // been edited, truncated, or produced by a different version. Validate
        // structure, shard bounds, and required tensor roles before handing it
        // to the native backend.
        ExecutionMapValidator::validate(&map)?;
        ExecutionMapValidator::validate_required_tensors(&map)?;
        // Apply the documented runtime context override only after the
        // untrusted persisted map has been validated.
        context_state.apply_context_override(&mut map)?;
        backend.load_model(&map)
    })
    .await
    .map_err(|error| {
        OpenAiErrorResponse::inference_unavailable(format!("model load task failed: {error}"))
    })?;

    match loaded {
        Ok(()) => {
            state
                .metrics
                .model_loads_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut registry = state.registry.write().await;
            if let Err(error) = registry.set_active(id) {
                tracing::warn!("failed to persist active model: {}", error);
            }
            Ok(Json(LoadModelResponse {
                success: true,
                model_id,
                parameter_count,
                backend_status: state.backend.current_status(),
            }))
        }
        Err(ZoeError::ModelNotFound(path)) => Err(OpenAiErrorResponse::not_found(format!(
            "Model file not found: {path}"
        ))),
        Err(error) => Err(OpenAiErrorResponse::inference_unavailable(
            error.to_string(),
        )),
    }
}

async fn unload_model_handler(
    State(state): State<AppState>,
    _admin: AdminAccess,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<OpenAiErrorResponse>)> {
    let backend = state.backend.clone();
    tokio::task::spawn_blocking(move || backend.unload())
        .await
        .map_err(|error| {
            OpenAiErrorResponse::inference_unavailable(format!("unload task failed: {error}"))
        })?
        .map_err(|error| OpenAiErrorResponse::inference_unavailable(error.to_string()))?;

    state
        .metrics
        .model_unloads_total
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    Ok(Json(serde_json::json!({
        "success": true,
        "backend_status": state.backend.current_status(),
    })))
}

/// Request a graceful runtime shutdown.
///
/// The response is returned first; the actual stop signal is delivered after a
/// short delay so the client sees a successful reply. The soak harness uses
/// this endpoint to stop its own server process deterministically.
async fn shutdown_handler(State(state): State<AppState>, _admin: AdminAccess) -> impl IntoResponse {
    tracing::info!("Graceful shutdown requested through the API");
    state.request_shutdown();
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "success": true,
            "message": "shutdown scheduled",
            "instance_id": state.instance_id,
        })),
    )
}
