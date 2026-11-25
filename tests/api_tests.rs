use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt; // for collect
use std::path::PathBuf;
use tower::ServiceExt; // for oneshot
use zoe::api::create_router;
use zoe::app::AppState;
use zoe::inference::BackendStatus;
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
    assert!(json["backend_status"].is_string());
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
    assert_eq!(json["backend_status"], "Unloaded");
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
