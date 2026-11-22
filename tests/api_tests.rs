use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt; // for collect
use std::path::PathBuf;
use tower::ServiceExt; // for oneshot
use zoe::api::create_router;
use zoe::app::AppState;
use zoe::model::ModelRegistry;

#[tokio::test]
async fn test_api_health_endpoint() {
    let registry = ModelRegistry::new(PathBuf::from("data").join("test_models_health.json"));
    let state = AppState::new(registry, "127.0.0.1:8080".into());
    let app = create_router(state);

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
    assert_eq!(json["phase"], 1);
}

#[tokio::test]
async fn test_api_models_endpoint() {
    let registry = ModelRegistry::new(PathBuf::from("data").join("test_models_list.json"));
    let state = AppState::new(registry, "127.0.0.1:8080".into());
    let app = create_router(state);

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
async fn test_api_chat_completions_unavailable() {
    let registry = ModelRegistry::new(PathBuf::from("data").join("test_models_chat.json"));
    let state = AppState::new(registry, "127.0.0.1:8080".into());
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

    // Must be 503 SERVICE_UNAVAILABLE per spec
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    let body = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["code"], "inference_unavailable");
    assert_eq!(json["error"]["type"], "server_error");
    assert!(json["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Phase 1 runtime foundation"));
}
