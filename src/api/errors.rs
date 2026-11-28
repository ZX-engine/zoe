use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiError {
    pub message: String,
    pub r#type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiErrorResponse {
    pub error: OpenAiError,
}

impl OpenAiErrorResponse {
    pub fn new<M: Into<String>, T: Into<String>, C: Into<String>>(
        message: M,
        error_type: T,
        code: C,
    ) -> Self {
        Self {
            error: OpenAiError {
                message: message.into(),
                r#type: error_type.into(),
                param: None,
                code: Some(code.into()),
            },
        }
    }

    pub fn inference_unavailable<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(Self::new(detail, "server_error", "inference_unavailable")),
        )
    }

    pub fn not_found<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::NOT_FOUND,
            Json(Self::new(
                detail,
                "invalid_request_error",
                "model_not_found",
            )),
        )
    }

    pub fn bad_request<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::BAD_REQUEST,
            Json(Self::new(detail, "invalid_request_error", "bad_request")),
        )
    }

    pub fn model_not_loaded<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(Self::new(detail, "server_error", "model_not_loaded")),
        )
    }

    pub fn unsupported_parameter<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::BAD_REQUEST,
            Json(Self::new(
                detail,
                "invalid_request_error",
                "unsupported_parameter",
            )),
        )
    }

    pub fn cancelled<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(Self::new(detail, "server_error", "inference_cancelled")),
        )
    }

    pub fn forbidden<M: Into<String>>(detail: M) -> (StatusCode, Json<Self>) {
        (
            StatusCode::FORBIDDEN,
            Json(Self::new(
                detail,
                "invalid_request_error",
                "admin_forbidden",
            )),
        )
    }

    pub fn conflict<M: Into<String>, C: Into<String>>(
        detail: M,
        code: C,
    ) -> (StatusCode, Json<Self>) {
        (
            StatusCode::CONFLICT,
            Json(Self::new(detail, "invalid_request_error", code)),
        )
    }
}

impl IntoResponse for OpenAiErrorResponse {
    fn into_response(self) -> Response {
        (StatusCode::INTERNAL_SERVER_ERROR, Json(self)).into_response()
    }
}
