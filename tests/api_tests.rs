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
