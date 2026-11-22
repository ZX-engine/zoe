use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint8(v) => Some(*v as u64),
            Self::Uint16(v) => Some(*v as u64),
            Self::Uint32(v) => Some(*v as u64),
            Self::Uint64(v) => Some(*v),
            Self::Int8(v) if *v >= 0 => Some(*v as u64),
            Self::Int16(v) if *v >= 0 => Some(*v as u64),
            Self::Int32(v) if *v >= 0 => Some(*v as u64),
            Self::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float32(v) => Some(*v as f64),
            Self::Float64(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelArchitectureMetadata {
    pub architecture: String,
    pub name: Option<String>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub block_count: Option<u64>,
    pub feed_forward_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub rope_freq_base: Option<f64>,
    pub quantization_version: Option<u64>,
}

impl ModelArchitectureMetadata {
    pub fn from_metadata_map(map: &HashMap<String, GgufMetadataValue>) -> Self {
        let arch = map
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        let name = map
            .get("general.name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let prefix = format!("{}.", arch);

        let context_length = map
            .get(&format!("{}context_length", prefix))
            .and_then(|v| v.as_u64());

        let embedding_length = map
            .get(&format!("{}embedding_length", prefix))
            .and_then(|v| v.as_u64());

        let block_count = map
            .get(&format!("{}block_count", prefix))
            .and_then(|v| v.as_u64());

        let feed_forward_length = map
            .get(&format!("{}feed_forward_length", prefix))
            .and_then(|v| v.as_u64());

        let head_count = map
            .get(&format!("{}attention.head_count", prefix))
            .and_then(|v| v.as_u64());

        let head_count_kv = map
            .get(&format!("{}attention.head_count_kv", prefix))
            .and_then(|v| v.as_u64())
            .or(head_count);

        let rope_freq_base = map
            .get(&format!("{}rope.freq_base", prefix))
            .and_then(|v| v.as_f64());

        let quantization_version = map
            .get("general.quantization_version")
            .and_then(|v| v.as_u64());

        Self {
            architecture: arch,
            name,
            context_length,
            embedding_length,
            block_count,
            feed_forward_length,
            head_count,
            head_count_kv,
            rope_freq_base,
            quantization_version,
        }
    }
}
