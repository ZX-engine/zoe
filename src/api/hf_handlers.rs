use crate::app::AppState;
use axum::extract::{Path, Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;

#[derive(Deserialize)]
pub struct HfSearchQuery {
    pub q: String,
}

#[derive(Deserialize)]
pub struct HfModelQuery {
    pub repo: String,
}

#[derive(Deserialize)]
pub struct HfDownloadRequest {
    pub repo: String,
    pub filename: String,
    #[serde(default)]
    pub revision: Option<String>,
    pub dest_dir: String,
    #[serde(default)]
    pub token: Option<String>,
}

pub async fn hf_search_handler(
    State(state): State<AppState>,
    Query(q): Query<HfSearchQuery>,
) -> Json<serde_json::Value> {
    let hf = state.hf.clone();
    let res = tokio::task::spawn_blocking(move || hf.search(&q.q)).await;
    let models = res.unwrap_or_else(|_| Ok(vec![])).unwrap_or_default();
    Json(json!({ "models": models }))
}

pub async fn hf_model_handler(
    State(state): State<AppState>,
    Query(q): Query<HfModelQuery>,
) -> Json<serde_json::Value> {
    let hf = state.hf.clone();
    let repo = q.repo;
    let res = tokio::task::spawn_blocking(move || hf.model_info(&repo)).await;
    match res {
        Ok(Ok(v)) => Json(v),
        _ => Json(json!({ "error": "failed" })),
    }
}

pub async fn hf_download_handler(
    State(state): State<AppState>,
    Json(req): Json<HfDownloadRequest>,
) -> Json<serde_json::Value> {
    let budget = {
        let b = state.memory_budget.read().await;
        b.weight_streaming_budget.as_bytes()
    };
    let registry = state.registry.clone();
    let hf = state.hf.clone();
    let revision = req.revision.unwrap_or_else(|| "main".to_string());
    let res = tokio::task::spawn_blocking(move || {
        hf.start_download(
            req.repo,
            req.filename,
            revision,
            PathBuf::from(req.dest_dir),
            req.token,
            budget,
            registry,
        )
    })
    .await;
    match res {
        Ok(Ok(id)) => Json(json!({ "id": id })),
        Ok(Err(e)) => Json(json!({ "error": e.to_string() })),
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}

pub async fn hf_downloads_handler(State(state): State<AppState>) -> Json<serde_json::Value> {
    let hf = state.hf.clone();
    let list = tokio::task::spawn_blocking(move || hf.list())
        .await
        .unwrap_or_default();
    Json(json!({ "downloads": list }))
}

pub async fn hf_cancel_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    let hf = state.hf.clone();
    let ok = tokio::task::spawn_blocking(move || hf.cancel(&id))
        .await
        .unwrap_or(false);
    Json(json!({ "success": ok }))
}

pub async fn hf_pause_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    let hf = state.hf.clone();
    let ok = tokio::task::spawn_blocking(move || hf.pause(&id))
        .await
        .unwrap_or(false);
    Json(json!({ "success": ok }))
}

pub async fn hf_resume_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Json<serde_json::Value> {
    let hf = state.hf.clone();
    let ok = tokio::task::spawn_blocking(move || hf.resume(&id))
        .await
        .unwrap_or(false);
    Json(json!({ "success": ok }))
}
