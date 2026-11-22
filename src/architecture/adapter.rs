use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorRole {
    TokenEmbedding,
    AttentionQ,
    AttentionK,
    AttentionV,
    AttentionQkv,
    AttentionOutput,
    AttentionNorm,
    FfnGate,
    FfnUp,
    FfnDown,
    FfnNorm,
    FinalNorm,
    OutputHead,
    Other,
}

pub trait ArchitectureAdapter: Send + Sync {
    fn architecture_name(&self) -> &str;
    fn identify_tensor_role(&self, tensor_name: &str) -> TensorRole;
    fn extract_layer_index(&self, tensor_name: &str) -> Option<usize>;
}

/// Adapter for Qwen2 architecture
pub struct Qwen2Adapter;

impl ArchitectureAdapter for Qwen2Adapter {
    fn architecture_name(&self) -> &str {
        "qwen2"
    }

    fn identify_tensor_role(&self, tensor_name: &str) -> TensorRole {
        if tensor_name == "token_embd.weight" {
            TensorRole::TokenEmbedding
        } else if tensor_name == "output.weight" {
            TensorRole::OutputHead
        } else if tensor_name == "output_norm.weight" {
            TensorRole::FinalNorm
        } else if tensor_name.contains("attn_q.weight") {
            TensorRole::AttentionQ
        } else if tensor_name.contains("attn_k.weight") {
            TensorRole::AttentionK
        } else if tensor_name.contains("attn_v.weight") {
            TensorRole::AttentionV
        } else if tensor_name.contains("attn_output.weight") {
            TensorRole::AttentionOutput
        } else if tensor_name.contains("attn_norm.weight") {
            TensorRole::AttentionNorm
        } else if tensor_name.contains("ffn_gate.weight") {
            TensorRole::FfnGate
        } else if tensor_name.contains("ffn_up.weight") {
            TensorRole::FfnUp
        } else if tensor_name.contains("ffn_down.weight") {
            TensorRole::FfnDown
        } else if tensor_name.contains("ffn_norm.weight") {
            TensorRole::FfnNorm
        } else {
            TensorRole::Other
        }
    }

    fn extract_layer_index(&self, tensor_name: &str) -> Option<usize> {
        // e.g. "blk.0.attn_q.weight" or "layers.0.attn_q.weight"
        for part in tensor_name.split('.') {
            if let Ok(idx) = part.parse::<usize>() {
                return Some(idx);
            }
        }
        None
    }
}

/// Adapter for LLaMA & Mistral architecture
pub struct LlamaAdapter;

impl ArchitectureAdapter for LlamaAdapter {
    fn architecture_name(&self) -> &str {
        "llama"
    }

    fn identify_tensor_role(&self, tensor_name: &str) -> TensorRole {
        if tensor_name == "tok_embeddings.weight" || tensor_name == "token_embd.weight" {
            TensorRole::TokenEmbedding
        } else if tensor_name == "output.weight" {
            TensorRole::OutputHead
        } else if tensor_name == "norm.weight" || tensor_name == "output_norm.weight" {
            TensorRole::FinalNorm
        } else if tensor_name.contains("attn_q.weight") || tensor_name.contains("wq.weight") {
            TensorRole::AttentionQ
        } else if tensor_name.contains("attn_k.weight") || tensor_name.contains("wk.weight") {
            TensorRole::AttentionK
        } else if tensor_name.contains("attn_v.weight") || tensor_name.contains("wv.weight") {
            TensorRole::AttentionV
        } else if tensor_name.contains("attn_output.weight") || tensor_name.contains("wo.weight") {
            TensorRole::AttentionOutput
        } else if tensor_name.contains("attn_norm.weight")
            || tensor_name.contains("attention_norm.weight")
        {
            TensorRole::AttentionNorm
        } else if tensor_name.contains("ffn_gate.weight") || tensor_name.contains("w1.weight") {
            TensorRole::FfnGate
        } else if tensor_name.contains("ffn_up.weight") || tensor_name.contains("w3.weight") {
            TensorRole::FfnUp
        } else if tensor_name.contains("ffn_down.weight") || tensor_name.contains("w2.weight") {
            TensorRole::FfnDown
        } else if tensor_name.contains("ffn_norm.weight") {
            TensorRole::FfnNorm
        } else {
            TensorRole::Other
        }
    }

    fn extract_layer_index(&self, tensor_name: &str) -> Option<usize> {
        for part in tensor_name.split('.') {
            if let Ok(idx) = part.parse::<usize>() {
                return Some(idx);
            }
        }
        None
    }
}

/// Generic dense transformer fallback adapter
pub struct GenericTransformerAdapter;

impl ArchitectureAdapter for GenericTransformerAdapter {
    fn architecture_name(&self) -> &str {
        "generic_transformer"
    }

    fn identify_tensor_role(&self, tensor_name: &str) -> TensorRole {
        let name_lower = tensor_name.to_lowercase();
        if name_lower.contains("emb") {
            TensorRole::TokenEmbedding
        } else if name_lower.contains("output") || name_lower.contains("head") {
            TensorRole::OutputHead
        } else if name_lower.contains("norm") {
            TensorRole::FinalNorm
        } else {
            TensorRole::Other
        }
    }

    fn extract_layer_index(&self, tensor_name: &str) -> Option<usize> {
        for part in tensor_name.split('.') {
            if let Ok(idx) = part.parse::<usize>() {
                return Some(idx);
            }
        }
        None
    }
}
