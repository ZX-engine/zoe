use axum::body::Body;
use axum::extract::connect_info::ConnectInfo;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt; // for collect
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tower::ServiceExt; // for oneshot
use zoe::api::create_router;
use zoe::app::{AppState, RuntimeSettings};
use zoe::core::ZoeError;
use zoe::inference::{
    BackendLifecycle, BackendRuntimeConfig, BackendStatus, ExecutionMode, InferenceBackend,
    LoadedModelMetrics, NATIVE_BACKEND_COMPILED,
};
use zoe::mapping::ModelExecutionMap;
use zoe::model::ModelRegistry;

fn test_state(name: &str) -> AppState {
    let registry = ModelRegistry::new(PathBuf::from("data").join(name));
    AppState::new(registry, "127.0.0.1:8080".into())
}

#[tokio::test]
async fn test_api_health_endpoint() {
    let app = create_router(test_state("test_models_health.json"));

    let response = app
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["runtime"], "ZOE");
    assert_eq!(json["phase"], 2);
}

#[tokio::test]
async fn test_api_models_endpoint() {
    let app = create_router(test_state("test_models_list.json"));

    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert!(json["data"].is_array());
}

#[tokio::test]
async fn test_api_chat_requires_loaded_model() {
    let state = test_state("test_models_chat.json");
    let expected_code = match state.backend.current_status() {
        BackendStatus::Unavailable(_) => "inference_unavailable",
        _ => "model_not_loaded",
    };
    let app = create_router(state);

    let payload = serde_json::json!({
        "model": "qwen2",
        "messages": [{"role": "user", "content": "Hello"}]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], expected_code);
    assert_eq!(json["error"]["type"], "server_error");
    assert!(!json["error"]["message"].as_str().unwrap().is_empty());
}

#[tokio::test]
async fn test_api_chat_rejects_streaming_explicitly() {
    let app = create_router(test_state("test_models_chat_stream.json"));

    let payload = serde_json::json!({
        "model": "qwen2",
        "stream": true,
        "messages": [{"role": "user", "content": "Hello"}]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "unsupported_parameter");
}

#[tokio::test]
async fn test_api_chat_rejects_unknown_role() {
    let app = create_router(test_state("test_models_chat_role.json"));

    let payload = serde_json::json!({
        "messages": [{"role": "wizard", "content": "Hello"}]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "bad_request");
    assert!(json["error"]["message"]
        .as_str()
        .unwrap()
        .contains("messages[0].role"));
}

#[tokio::test]
async fn test_api_metrics_endpoint_reports_real_counters() {
    let app = create_router(test_state("test_models_metrics.json"));

    let response = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["phase"], 2);
    assert_eq!(json["metrics"]["inference_requests_total"], 0);
    assert_eq!(json["metrics"]["generated_tokens_total"], 0);
    assert!(json["metrics"]["uptime_seconds"].is_u64());
}

#[tokio::test]
async fn test_api_status_exposes_test_stage_policy() {
    let app = create_router(test_state("test_models_status.json"));

    let response = app
        .oneshot(
            Request::builder()
                .uri("/api/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["phase"], 2);
    assert_eq!(json["model_policy"]["stage"], "test-stage-1b");
    assert_eq!(json["model_policy"]["max_parameters"], 1_000_000_000u64);
    // Two build modes: with the pinned llama.cpp libraries linked
    // (NATIVE_BACKEND_COMPILED) backend_status is a plain string such as
    // "Unloaded"; without them (CI/clean-clone) it is
    // {"Unavailable": "<reason>"} from UnavailableBackend.
    if NATIVE_BACKEND_COMPILED {
        assert!(json["backend_status"].is_string());
    } else {
        assert!(json["backend_status"].is_object());
        assert!(!json["backend_status"]["Unavailable"]
            .as_str()
            .unwrap_or("")
            .is_empty());
    }
}

#[tokio::test]
async fn test_api_load_unknown_model_returns_404() {
    let app = create_router(test_state("test_models_load.json"));

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/models/does-not-exist/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "model_not_found");
}

// ---------------------------------------------------------------------------
// P3-05: API failure paths
// ---------------------------------------------------------------------------

async fn post_json(app: axum::Router, uri: &str, body: &str) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, json)
}

async fn get_json(app: axum::Router, uri: &str) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, json)
}

/// Malformed JSON must produce an OpenAI-shaped 400, not Axum's plain-text
/// rejection body. The client contract is JSON for every error.
#[tokio::test]
async fn test_p3_05_malformed_json_maps_to_openai_error() {
    let app = create_router(test_state("test_p305_malformed.json"));
    let (status, json) = post_json(app, "/v1/chat/completions", "{not-json").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");
    assert_eq!(json["error"]["type"], "invalid_request_error");
    assert!(json["error"]["message"]
        .as_str()
        .unwrap()
        .contains("invalid request body"));
}

/// Every rejected parameter class must fail before the backend is touched.
#[tokio::test]
async fn test_p3_05_chat_parameter_validation_fails_closed() {
    let app = create_router(test_state("test_p305_validation.json"));
    let cases: Vec<(serde_json::Value, &str)> = vec![
        (serde_json::json!({"messages": []}), "at least one entry"),
        (
            serde_json::json!({"messages": [{"role": "user", "content": "   "}]}),
            "must not be empty",
        ),
        (
            serde_json::json!({"messages": [{"role": "wizard", "content": "hi"}]}),
            "messages[0].role",
        ),
        (
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
            "max_tokens",
        ),
        (
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4097}),
            "max_tokens",
        ),
        (
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 2.5}),
            "temperature",
        ),
        (
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.5}),
            "top_p",
        ),
        (
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "top_k": -1}),
            "top_k",
        ),
    ];

    for (payload, expected) in cases {
        let body = serde_json::to_string(&payload).expect("serialize payload");
        let (status, json) = post_json(app.clone(), "/v1/chat/completions", &body).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "payload {payload} must be rejected"
        );
        assert_eq!(json["error"]["code"], "bad_request");
        assert!(
            json["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains(expected),
            "payload {payload}: expected message to contain '{expected}', got {}",
            json["error"]["message"]
        );
    }
}

/// Rejections must increment the real rejection counter and must not count as
/// inference requests.
#[tokio::test]
async fn test_p3_05_rejections_increment_real_metrics() {
    let state = test_state("test_p305_metrics.json");
    let app = create_router(state.clone());
    for _ in 0..3 {
        let (status, _) = post_json(app.clone(), "/v1/chat/completions", "{bad-json").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    let (status, json) = get_json(app, "/metrics").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["metrics"]["rejected_requests_total"], 3);
    assert_eq!(json["metrics"]["inference_requests_total"], 0);
    assert_eq!(json["metrics"]["cancelled_requests_total"], 0);
}

/// Import and unload error paths must also return JSON errors (or a successful
/// idempotent unload), never an Axum default body.
#[tokio::test]
async fn test_p3_05_import_and_unload_failure_paths() {
    let app = create_router(test_state("test_p305_import.json"));

    let (status, json) = post_json(app.clone(), "/api/models/import", "{bad-json").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");

    let (status, json) = post_json(app.clone(), "/api/models/import", "{}").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");

    let missing = serde_json::json!({
        "path": "<local-path>"
    });
    let (status, json) = post_json(
        app.clone(),
        "/api/models/import",
        &serde_json::to_string(&missing).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");
    assert!(json["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Failed to import"));

    // Unloading when nothing is loaded is idempotent, not an error.
    let (status, json) = post_json(app, "/api/runtime/unload", "{}").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["success"], true);
    if NATIVE_BACKEND_COMPILED {
        assert_eq!(json["backend_status"], "Unloaded");
    } else {
        assert!(json["backend_status"].is_object());
        assert!(!json["backend_status"]["Unavailable"]
            .as_str()
            .unwrap_or("")
            .is_empty());
    }
}

/// The shutdown route must acknowledge first and then deliver the runtime
/// signal used by the soak harness.
#[tokio::test]
async fn test_p3_05_shutdown_endpoint_signals_runtime() {
    let state = test_state("test_p305_shutdown.json");
    let mut shutdown = state.shutdown_receiver();
    let instance_id = state.instance_id.clone();
    let app = create_router(state);

    let (status, json) = post_json(app, "/api/runtime/shutdown", "{}").await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(json["success"], true);
    assert_eq!(json["instance_id"], instance_id);

    tokio::time::timeout(std::time::Duration::from_secs(5), shutdown.changed())
        .await
        .expect("shutdown signal must arrive within 5 s")
        .expect("shutdown channel must stay open");
    assert!(*shutdown.borrow(), "shutdown signal must be true");
}

/// The headless runtime must exit when the API requests shutdown, not only on
/// Ctrl+C. This exercises the exact wait used by `--headless`.
#[tokio::test]
async fn test_p3_07_headless_shutdown_watch_terminates_wait() {
    let state = test_state("test_p307_headless_shutdown.json");
    let shutdown = state.shutdown_receiver();
    state.request_shutdown();
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        zoe::app::RuntimeLifecycle::wait_for_shutdown_or_signal(shutdown),
    )
    .await
    .expect("API shutdown signal must terminate the headless wait");
}

/// The cancellation error mapping is part of the public API contract.
#[test]
fn test_p3_05_cancelled_error_mapping() {
    let (status, axum::Json(response)) =
        zoe::api::OpenAiErrorResponse::cancelled("cancelled by client");
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.error.code.as_deref(), Some("inference_cancelled"));
    assert_eq!(response.error.r#type, "server_error");
}

// ---------------------------------------------------------------------------
// P4: execution mode, settings, static test page, admin protection
// ---------------------------------------------------------------------------

/// Deterministic backend used to exercise settings without touching native
/// libraries. It reports Ready only when constructed as loaded.
struct ApiTestBackend {
    status: BackendStatus,
    config: BackendRuntimeConfig,
}

impl ApiTestBackend {
    fn unloaded() -> Self {
        Self {
            status: BackendStatus::Unloaded,
            config: BackendRuntimeConfig::default(),
        }
    }

    fn ready() -> Self {
        Self {
            status: BackendStatus::Ready,
            config: BackendRuntimeConfig::default(),
        }
    }
}

impl InferenceBackend for ApiTestBackend {
    fn name(&self) -> &str {
        "api_test_backend"
    }

    fn status(&self) -> BackendStatus {
        self.status.clone()
    }

    fn load_model(&mut self, _map: &ModelExecutionMap) -> zoe::core::Result<()> {
        self.status = BackendStatus::Ready;
        Ok(())
    }

    fn forward_step(&mut self, _token: u32) -> zoe::core::Result<Vec<f32>> {
        Err(ZoeError::InferenceUnavailable(
            "api test backend does not implement logits".into(),
        ))
    }

    fn execution_mode(&self) -> Option<ExecutionMode> {
        match self.status {
            BackendStatus::Ready | BackendStatus::Busy => Some(ExecutionMode::NativeMmap),
            _ => None,
        }
    }

    fn execution_note(&self) -> Option<String> {
        self.execution_mode()
            .map(|_| "api test backend owns the GGUF through mmap".to_string())
    }

    fn loaded_model_metrics(&self) -> Option<LoadedModelMetrics> {
        self.execution_mode().map(|_| LoadedModelMetrics {
            parameter_count: 42,
            model_size_bytes: 1024,
            state_size_bytes: 7,
            context_length: 2048,
        })
    }

    fn set_runtime_config(&mut self, config: BackendRuntimeConfig) -> zoe::core::Result<()> {
        if self.execution_mode().is_some() {
            return Err(ZoeError::Validation(
                "unload the model before changing backend settings".into(),
            ));
        }
        config.validate()?;
        self.config = config;
        Ok(())
    }

    fn runtime_config(&self) -> Option<BackendRuntimeConfig> {
        Some(self.config.clone())
    }

    fn unload(&mut self) -> zoe::core::Result<()> {
        self.status = BackendStatus::Unloaded;
        Ok(())
    }
}

fn state_with_backend(name: &str, backend: ApiTestBackend) -> AppState {
    let mut state = test_state(name);
    state.backend = Arc::new(BackendLifecycle::with_backend(Box::new(backend)));
    state
}

fn scratch_settings_path(name: &str) -> PathBuf {
    let dir = PathBuf::from("target").join("p4-api-tests").join(format!(
        "{}-{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir.join("runtime-settings.json")
}

/// Status must expose the real execution path and streaming counters, with
/// explicit nulls when no model is loaded. It must never claim mmap or
/// streaming for an inactive backend.
#[tokio::test]
async fn test_p4_status_reports_execution_mode_and_streaming_fields() {
    let app = create_router(test_state("test_p4_status_fields.json"));
    let (status, json) = get_json(app, "/api/status").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["execution_mode"], serde_json::Value::Null);
    assert_eq!(json["execution_mode_label"], "Unavailable");
    assert_eq!(json["streaming"], serde_json::Value::Null);
    if NATIVE_BACKEND_COMPILED {
        assert!(json["runtime_config"].is_object());
        assert_eq!(json["runtime_config"]["mode"], "auto");
    } else {
        assert!(json["runtime_config"].is_null());
    }
    assert!(json["backend_available"].is_boolean());
}

#[tokio::test]
async fn test_p4_status_reports_active_mode_from_backend() {
    let state = state_with_backend("test_p4_status_loaded.json", ApiTestBackend::ready());
    let app = create_router(state);
    let (status, json) = get_json(app, "/api/status").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["execution_mode"], "native_mmap");
    assert_eq!(json["execution_mode_label"], "Native mmap");
    assert_eq!(json["model_loaded"], true);
    assert_eq!(json["streaming"], serde_json::Value::Null);
}

#[tokio::test]
async fn test_p4_settings_round_trip_through_api_and_disk() {
    let path = scratch_settings_path("settings-round-trip");
    let state = state_with_backend(
        "test_p4_settings_round_trip.json",
        ApiTestBackend::unloaded(),
    )
    .with_settings_path(path.clone());
    let app = create_router(state.clone());

    let (status, json) = get_json(app.clone(), "/api/settings").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["backend"]["mode"], "auto");
    assert_eq!(json["requires_unload"], false);

    let payload = serde_json::json!({
        "mode": "streaming",
        "context_length": 1024,
        "resident_budget_bytes": 201_326_592u64,
        "kv_budget_bytes": 134_217_728u64,
        "pin_output_head": true,
        "allow_fallback": false,
        "threads": 2
    });
    let (status, json) = post_json(
        app.clone(),
        "/api/settings",
        &serde_json::to_string(&payload).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "unexpected response: {json}");
    assert_eq!(json["success"], true);
    assert_eq!(json["backend"]["mode"], "streaming");

    let saved = RuntimeSettings::load(&path).expect("settings file must be readable");
    assert_eq!(saved.backend.mode, zoe::inference::BackendMode::Streaming);
    assert_eq!(saved.backend.context_length, Some(1024));
    assert_eq!(saved.backend.resident_budget_bytes, 201_326_592);
    assert_eq!(saved.backend.threads, Some(2));

    // A fresh state pointed at the same file applies the persisted values.
    let reloaded = state_with_backend("test_p4_settings_reload.json", ApiTestBackend::unloaded())
        .with_settings_path(path.clone());
    let applied = reloaded
        .apply_persisted_settings()
        .expect("persisted settings must apply before load");
    assert_eq!(applied, saved);
    assert_eq!(
        reloaded.backend.runtime_config().expect("config").mode,
        zoe::inference::BackendMode::Streaming
    );

    std::fs::remove_dir_all(path.parent().expect("settings parent")).expect("scratch cleanup");
}

#[tokio::test]
async fn test_p4_settings_reject_invalid_values_and_loaded_changes() {
    let path = scratch_settings_path("settings-reject");
    let state = state_with_backend("test_p4_settings_invalid.json", ApiTestBackend::unloaded())
        .with_settings_path(path.clone());
    let app = create_router(state);

    let (status, json) = post_json(
        app.clone(),
        "/api/settings",
        r#"{"mode":"streaming","resident_budget_bytes":0}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");
    assert!(json["error"]["message"]
        .as_str()
        .unwrap_or("")
        .contains("resident budget"));

    let (status, json) = post_json(app, "/api/settings", r#"{"mode":"turbo"}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "bad_request");

    // While a model is loaded the change is refused with a specific code; the
    // reported mode must continue to describe the running process.
    let loaded = state_with_backend("test_p4_settings_loaded.json", ApiTestBackend::ready())
        .with_settings_path(path.clone());
    let app = create_router(loaded);
    let (status, json) = post_json(
        app,
        "/api/settings",
        r#"{"mode":"streaming","context_length":1024}"#,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(json["error"]["code"], "settings_require_unload");

    let _ = std::fs::remove_dir_all(path.parent().expect("settings parent"));
}

#[tokio::test]
async fn test_p4_admin_routes_reject_non_loopback_peers() {
    let app = create_router(test_state("test_p4_admin_guard.json"));

    let mut remote = Request::builder()
        .method("POST")
        .uri("/api/runtime/unload")
        .body(Body::empty())
        .unwrap();
    remote
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([192, 168, 1, 5], 4444))));
    let response = app.clone().oneshot(remote).await.unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "admin_forbidden");

    let mut loopback = Request::builder()
        .method("POST")
        .uri("/api/runtime/unload")
        .body(Body::empty())
        .unwrap();
    loopback
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 4444))));
    let response = app.oneshot(loopback).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

/// The browser test page is embedded in the binary and served from the same
/// loopback origin, with a restrictive CSP and no external dependencies.
#[tokio::test]
async fn test_p4_static_test_page_is_served_from_loopback_origin() {
    let app = create_router(test_state("test_p4_static_page.json"));

    let response = app
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("text/html; charset=utf-8")
    );
    assert!(response
        .headers()
        .get("content-security-policy")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .contains("default-src 'self'"));
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let html = String::from_utf8(body.to_vec()).expect("HTML must be UTF-8");
    assert!(html.contains("ZOE Local AI Runtime"));
    assert!(html.contains("/ui/app.js"));
    assert!(!html.contains("https://"), "the page must not use CDNs");

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/ui/app.js")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("application/javascript; charset=utf-8")
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let js = String::from_utf8(body.to_vec()).expect("JS must be UTF-8");
    assert!(js.contains("/v1/chat/completions"));
    assert!(js.contains("/api/settings"));

    let response = app
        .oneshot(
            Request::builder()
                .uri("/ui/app.css")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("text/css; charset=utf-8")
    );
}
