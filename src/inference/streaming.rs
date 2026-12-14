//! ZOE-managed streaming execution for Qwen2 GGUF models.
//!
//! Unlike [`super::native`], this backend never lets llama.cpp own or map the
//! transformer weights. It reads them from disk into bounded, ZOE-owned group
//! buffers and executes the layers with the pinned ggml CPU kernels through
//! `native/zoe_stream_shim.c`.
//!
//! The only llama.cpp object used here is a vocabulary-only model handle that
//! provides the exact tokenizer, chat template and end-of-generation tokens of
//! the GGUF file. Weight bytes never enter that handle, so a successful run of
//! this backend is real evidence of ZOE-managed streaming rather than mmap.

use super::backend::{
    BackendStatus, ChatMessage, GenerationParams, GenerationResult, InferenceBackend,
    LoadedModelMetrics,
};
use super::streaming_stats::{StreamingInfo, StreamingTelemetry};
use crate::architecture::TensorRole;
use crate::core::{Result, ZoeError};
use crate::formats::gguf::{GgufFileSummary, GgufReader, GgufTensorInfo};
use crate::mapping::{ExecutionGroup, ModelExecutionMap, TensorRecord};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Once};
use std::time::Instant;

const MIN_CONTEXT: u32 = 128;
const MAX_CONTEXT_CEILING: u32 = 32_768;
const MAX_THREADS: u32 = 32;
const DEFAULT_RESIDENT_BUDGET: u64 = 256 * 1024 * 1024;
const DEFAULT_KV_BUDGET: u64 = 128 * 1024 * 1024;
const ERROR_BUFFER: usize = 512;
/// Upper bound of the shim's per-call token chunk (see
/// `zoe_stream_compute_chunk` in `native/zoe_stream_shim.c`).
const MAX_STEP_TOKENS: usize = 32;

// ---------------------------------------------------------------------------
// C shim ABI
// ---------------------------------------------------------------------------

#[repr(C)]
struct ZoeStream {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZoeStreamTensor {
    role: i32,
    ggml_type: i32,
    n_dims: i32,
    ne: [i64; 4],
    data_offset: u64,
}

extern "C" {
    fn zoe_stream_backend_init() -> i32;
    #[allow(clippy::too_many_arguments)]
    fn zoe_stream_create(
        path: *const c_char,
        n_ctx: c_int,
        n_ctx_train: c_int,
        n_threads: c_int,
        n_embd: c_int,
        n_layer: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        n_ff: c_int,
        n_vocab: c_int,
        head_dim: c_int,
        rope_theta: f32,
        rms_eps: f32,
        out: *mut *mut ZoeStream,
        err: *mut c_char,
        err_len: c_int,
    ) -> i32;
    fn zoe_stream_free(handle: *mut ZoeStream);
    #[allow(clippy::too_many_arguments)]
    fn zoe_stream_info(
        handle: *mut ZoeStream,
        n_vocab: *mut c_int,
        n_ctx_train: *mut c_int,
        max_chunk: *mut c_int,
        kv_bytes: *mut u64,
        arena_bytes: *mut u64,
        rope_type: *mut c_int,
    ) -> i32;
    fn zoe_stream_tokenize(
        handle: *mut ZoeStream,
        text: *const c_char,
        text_len: c_int,
        add_special: c_int,
        parse_special: c_int,
        out: *mut c_int,
        out_cap: c_int,
    ) -> c_int;
    fn zoe_stream_token_piece(
        handle: *mut ZoeStream,
        token: c_int,
        out: *mut c_char,
        out_cap: c_int,
    ) -> c_int;
    fn zoe_stream_is_eog(handle: *mut ZoeStream, token: c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn zoe_stream_format_chat(
        handle: *mut ZoeStream,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n_msg: c_int,
        out: *mut c_char,
        out_len: c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn zoe_stream_embed(
        handle: *mut ZoeStream,
        rows: *const c_void,
        rows_len: u64,
        embd_type: c_int,
        n_tokens: c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn zoe_stream_layer(
        handle: *mut ZoeStream,
        layer_index: c_int,
        tensors: *const ZoeStreamTensor,
        n_tensors: c_int,
        group_data: *const c_void,
        group_len: u64,
        n_tokens: c_int,
        pos0: c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn zoe_stream_head(
        handle: *mut ZoeStream,
        tensors: *const ZoeStreamTensor,
        n_tensors: c_int,
        group_data: *const c_void,
        group_len: u64,
        n_tokens: c_int,
        logits: *mut f32,
        logits_cap: c_int,
        err: *mut c_char,
        err_len: c_int,
    ) -> c_int;
}

static BACKEND_INIT: Once = Once::new();

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Budgets and execution options for the ZOE-managed streaming backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingConfig {
    /// Maximum bytes of weight groups kept resident in ZOE-owned buffers.
    pub resident_budget_bytes: u64,
    /// Maximum bytes reserved for the KV cache.
    pub kv_budget_bytes: u64,
    /// Keep the output head resident for the whole loaded lifetime.
    pub pin_output_head: bool,
    /// Worker threads for ggml graph execution.
    pub threads: Option<u32>,
    /// Requested context window. `None` uses the execution map value.
    pub context_length: Option<u32>,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            resident_budget_bytes: DEFAULT_RESIDENT_BUDGET,
            kv_budget_bytes: DEFAULT_KV_BUDGET,
            pin_output_head: true,
            threads: None,
            context_length: None,
        }
    }
}

impl StreamingConfig {
    pub fn validate(&self) -> Result<()> {
        if self.resident_budget_bytes == 0 {
            return Err(ZoeError::Validation(
                "streaming resident budget must be greater than zero".into(),
            ));
        }
        if self.kv_budget_bytes == 0 {
            return Err(ZoeError::Validation(
                "streaming KV budget must be greater than zero".into(),
            ));
        }
        if let Some(context) = self.context_length {
            if !(MIN_CONTEXT..=MAX_CONTEXT_CEILING).contains(&context) {
                return Err(ZoeError::Validation(format!(
                    "streaming context length {context} is outside the supported range \
                     {MIN_CONTEXT}..={MAX_CONTEXT_CEILING}"
                )));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Execution plans
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    Embedding,
    Layer(usize),
    Head,
}

/// One tensor descriptor exactly as the C shim expects it.
///
/// The shim receives a contiguous array of these values, so the plan keeps
/// them in a dedicated vector of a transparent wrapper: the vector's memory is
/// a valid `ZoeStreamTensor[]` for the FFI call.
#[repr(transparent)]
struct PlanTensor {
    desc: ZoeStreamTensor,
}

struct PlanRun {
    shard_index: usize,
    file_offset: u64,
    len: u64,
    buffer_offset: u64,
}

struct GroupPlan {
    kind: GroupKind,
    tensors: Vec<PlanTensor>,
    runs: Vec<PlanRun>,
    total_bytes: u64,
}

struct EmbeddingPlan {
    shard_index: usize,
    file_offset: u64,
    row_size: u64,
    n_vocab: u64,
    ggml_type: i32,
}

struct StreamingPlan {
    groups: Vec<GroupPlan>,
    layer_groups: Vec<usize>,
    embedding_group: usize,
    head_group: usize,
    max_group_bytes: u64,
    max_layer_bytes: u64,
    head_bytes: u64,
}

// ---------------------------------------------------------------------------
// Loaded model
// ---------------------------------------------------------------------------

struct CachedGroup {
    data: Arc<Vec<u8>>,
    size: u64,
    pinned: bool,
    last_used: u64,
}

pub struct StreamingModel {
    handle: *mut ZoeStream,
    path: String,
    files: Vec<File>,
    info: StreamingInfo,
    plan: StreamingPlan,
    embedding: EmbeddingPlan,
    cache: HashMap<usize, CachedGroup>,
    resident_bytes: u64,
    tick: u64,
    logits: Vec<f32>,
    rows: Vec<u8>,
    piece: Vec<u8>,
    scratch: Vec<(f32, u32)>,
    rng: u32,
    telemetry: Arc<StreamingTelemetry>,
}

// The shim handle is only used through `StreamingInferenceBackend`, which the
// lifecycle serializes behind its backend mutex.
unsafe impl Send for StreamingModel {}
unsafe impl Sync for StreamingModel {}

impl StreamingModel {
    pub fn load(map: &ModelExecutionMap, config: &StreamingConfig) -> Result<Self> {
        config.validate()?;
        if map.storage_shards.is_empty() {
            return Err(ZoeError::Validation(
                "ZOE streaming requires at least one storage shard".into(),
            ));
        }
        let path = map.storage_shards[0].path.clone();

        // Open and verify every shard before any native handle exists. Only
        // the first shard carries architecture metadata in a split GGUF; the
        // remaining shards are checked through their split headers and tensor
        // inventory.
        let mut summaries: Vec<GgufFileSummary> = Vec::with_capacity(map.storage_shards.len());
        let mut shard_data_offsets: Vec<u64> = Vec::with_capacity(map.storage_shards.len());
        let mut files: Vec<File> = Vec::with_capacity(map.storage_shards.len());
        for (index, shard) in map.storage_shards.iter().enumerate() {
            if shard.shard_index != index {
                return Err(ZoeError::Validation(format!(
                    "storage shard index mismatch: expected {index}, found {}",
                    shard.shard_index
                )));
            }
            if !Path::new(&shard.path).is_file() {
                return Err(ZoeError::ModelNotFound(shard.path.clone()));
            }
            let mut reader = GgufReader::open(&shard.path)?;
            let summary = reader.inspect_summary()?;

            // Maps written before split-shard support store only the
            // map-level data offset.
            let shard_offset = if shard.data_offset == 0 {
                map.data_offset
            } else {
                shard.data_offset
            };
            if shard_offset != summary.data_offset {
                return Err(ZoeError::Validation(format!(
                    "execution map data offset {shard_offset} does not match shard {index} \
                     GGUF data offset {}; regenerate the execution map",
                    summary.data_offset
                )));
            }
            if shard.size_bytes != summary.total_tensor_bytes {
                return Err(ZoeError::Validation(format!(
                    "execution map shard {index} declares {} tensor bytes but the GGUF contains {}",
                    shard.size_bytes, summary.total_tensor_bytes
                )));
            }
            if index == 0
                && !summary
                    .architecture
                    .architecture
                    .eq_ignore_ascii_case("qwen2")
            {
                return Err(ZoeError::UnsupportedArchitecture(format!(
                    "ZOE streaming executes Qwen2 only; model reports '{}'",
                    summary.architecture.architecture
                )));
            }
            if index == 0
                && !summary
                    .architecture
                    .architecture
                    .eq_ignore_ascii_case(&map.architecture)
            {
                return Err(ZoeError::Validation(format!(
                    "GGUF architecture '{}' does not match execution map '{}'",
                    summary.architecture.architecture, map.architecture
                )));
            }

            let file_len = std::fs::metadata(&shard.path)?.len();
            let required_len = summary
                .data_offset
                .checked_add(summary.total_tensor_bytes)
                .ok_or_else(|| ZoeError::Validation("GGUF tensor range overflows".into()))?;
            if file_len < required_len {
                return Err(ZoeError::Validation(format!(
                    "GGUF shard {index} is {file_len} bytes but tensor data needs {required_len} bytes"
                )));
            }

            files.push(File::open(&shard.path)?);
            shard_data_offsets.push(shard_offset);
            summaries.push(summary);
        }

        let combined_weight_bytes = summaries
            .iter()
            .try_fold(0u64, |total, summary| {
                total.checked_add(summary.total_tensor_bytes)
            })
            .ok_or_else(|| ZoeError::Validation("total weight bytes overflow".into()))?;
        if map.total_weight_bytes != combined_weight_bytes {
            return Err(ZoeError::Validation(format!(
                "execution map total weight bytes {} does not match GGUF tensor bytes {}",
                map.total_weight_bytes, combined_weight_bytes
            )));
        }
        if map.data_offset != shard_data_offsets[0] {
            return Err(ZoeError::Validation(format!(
                "execution map data offset {} does not match first shard offset {}",
                map.data_offset, shard_data_offsets[0]
            )));
        }

        validate_map_against_summary(map, &summaries)?;
        let plan = build_plan(map, &shard_data_offsets)?;

        let canonical = summaries
            .first()
            .ok_or_else(|| ZoeError::Validation("GGUF shard set is empty".into()))?;
        let architecture = canonical.architecture.clone();
        let train_context = architecture
            .context_length
            .unwrap_or(map.context_length)
            .min(MAX_CONTEXT_CEILING as u64) as u32;
        let n_embd = architecture
            .embedding_length
            .ok_or_else(|| ZoeError::Validation("GGUF is missing qwen2.embedding_length".into()))?;
        let n_head = architecture.head_count.ok_or_else(|| {
            ZoeError::Validation("GGUF is missing qwen2.attention.head_count".into())
        })?;
        let n_head_kv = architecture.head_count_kv.unwrap_or(n_head);
        let n_ff = architecture.feed_forward_length.ok_or_else(|| {
            ZoeError::Validation("GGUF is missing qwen2.feed_forward_length".into())
        })?;
        let n_layer = architecture
            .block_count
            .ok_or_else(|| ZoeError::Validation("GGUF is missing qwen2.block_count".into()))?;
        let rope_theta = architecture
            .rope_freq_base
            .ok_or_else(|| ZoeError::Validation("GGUF is missing qwen2.rope.freq_base".into()))?;

        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(ZoeError::Validation(format!(
                "invalid attention head counts: n_head={n_head}, n_head_kv={n_head_kv}"
            )));
        }
        if n_layer == 0 || n_layer != plan.layer_groups.len() as u64 {
            return Err(ZoeError::Validation(format!(
                "GGUF block_count {n_layer} does not match {} planned layer groups",
                plan.layer_groups.len()
            )));
        }
        if n_embd == 0 || n_embd > i32::MAX as u64 {
            return Err(ZoeError::Validation(format!(
                "unsupported embedding length {n_embd}"
            )));
        }

        let key_length = canonical
            .metadata
            .get(&format!(
                "{}.attention.key_length",
                canonical.architecture.architecture
            ))
            .and_then(|value| value.as_u64())
            .unwrap_or(n_embd / n_head);
        if key_length == 0 || key_length * n_head != n_embd {
            return Err(ZoeError::Validation(format!(
                "head dimension {key_length} x {n_head} heads does not equal embedding length {n_embd}"
            )));
        }
        let rms_eps = canonical
            .metadata
            .get(&format!(
                "{}.attention.layer_norm_rms_epsilon",
                canonical.architecture.architecture
            ))
            .and_then(|value| value.as_f64())
            .ok_or_else(|| {
                ZoeError::Validation("GGUF is missing the attention layer-norm RMS epsilon".into())
            })?;
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(ZoeError::Validation(format!(
                "invalid RMS epsilon {rms_eps}"
            )));
        }

        let n_vocab = plan
            .groups
            .get(plan.embedding_group)
            .and_then(|group| group.tensors.first())
            .and_then(|tensor| usize::try_from(tensor.desc.ne[1]).ok())
            .ok_or_else(|| ZoeError::Validation("embedding vocabulary size is invalid".into()))?;
        if n_vocab == 0 || n_vocab > i32::MAX as usize {
            return Err(ZoeError::Validation(format!(
                "unsupported vocabulary size {n_vocab}"
            )));
        }

        if config.resident_budget_bytes >= map.total_weight_bytes {
            return Err(ZoeError::Validation(format!(
                "resident budget {} bytes is not smaller than the {} bytes of weights; \
                 use Native mmap mode for a fully resident model",
                config.resident_budget_bytes, map.total_weight_bytes
            )));
        }
        if config.resident_budget_bytes < plan.max_group_bytes {
            return Err(ZoeError::Validation(format!(
                "resident budget {} bytes cannot hold the largest group ({} bytes)",
                config.resident_budget_bytes, plan.max_group_bytes
            )));
        }
        if config.pin_output_head {
            let needed = plan.head_bytes.saturating_add(plan.max_layer_bytes);
            if config.resident_budget_bytes < needed {
                return Err(ZoeError::Validation(format!(
                    "pinning the output head needs at least {needed} bytes \
                     (head + largest layer); raise the resident budget or disable pinning"
                )));
            }
        }

        let map_context = u32::try_from(map.context_length)
            .unwrap_or(MAX_CONTEXT_CEILING)
            .min(train_context);
        let requested_context = config
            .context_length
            .unwrap_or(map_context)
            .min(train_context);
        if requested_context < MIN_CONTEXT {
            return Err(ZoeError::Validation(format!(
                "requested context {requested_context} is below the minimum {MIN_CONTEXT}"
            )));
        }
        let kv_per_token = 2u64
            .checked_mul(n_layer)
            .and_then(|v| v.checked_mul(key_length))
            .and_then(|v| v.checked_mul(n_head_kv))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or_else(|| ZoeError::Validation("KV bytes per token overflows".into()))?;
        let kv_tokens = config.kv_budget_bytes / kv_per_token;
        if kv_tokens < MIN_CONTEXT as u64 {
            return Err(ZoeError::Validation(format!(
                "KV budget {} bytes holds only {kv_tokens} tokens; {MIN_CONTEXT} tokens need {} bytes",
                config.kv_budget_bytes,
                kv_per_token.saturating_mul(MIN_CONTEXT as u64)
            )));
        }
        let effective_context = requested_context.min(kv_tokens.min(u32::MAX as u64) as u32);
        if effective_context < MIN_CONTEXT {
            return Err(ZoeError::Validation(format!(
                "effective context {effective_context} is below the minimum {MIN_CONTEXT}"
            )));
        }
        let context_clamped = effective_context < requested_context;

        let threads = config
            .threads
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get() as u32)
                    .unwrap_or(1)
            })
            .clamp(1, MAX_THREADS);

        BACKEND_INIT.call_once(|| {
            // SAFETY: the shim guards backend initialization with its own
            // process-wide flag and only initializes llama/ggml globals.
            unsafe {
                zoe_stream_backend_init();
            }
        });

        // Build every fallible host-side allocation before creating the native
        // handle, so an error path never leaks it. The shard files were opened
        // and verified above.
        let embedding = build_embedding_plan(&plan)?;
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(n_vocab)
            .map_err(|_| ZoeError::MemoryBudgetExceeded {
                required: (n_vocab.saturating_mul(std::mem::size_of::<f32>())) as u64,
                limit: 0,
            })?;
        logits.resize(n_vocab, 0.0f32);

        let mut rows = Vec::new();
        rows.try_reserve_exact((embedding.row_size as usize).saturating_mul(MAX_STEP_TOKENS))
            .map_err(|_| ZoeError::MemoryBudgetExceeded {
                required: embedding.row_size.saturating_mul(MAX_STEP_TOKENS as u64),
                limit: 0,
            })?;
        rows.resize(
            (embedding.row_size as usize).saturating_mul(MAX_STEP_TOKENS),
            0,
        );

        let c_path = CString::new(path.as_str())
            .map_err(|_| ZoeError::Validation("model path contains a NUL byte".into()))?;
        let mut handle: *mut ZoeStream = std::ptr::null_mut();
        let mut err = [0 as c_char; ERROR_BUFFER];
        // SAFETY: every pointer refers to a live local for the duration of the
        // call. The shim writes at most `err.len()` bytes and returns an owned
        // handle through `handle` only on success.
        let rc = unsafe {
            zoe_stream_create(
                c_path.as_ptr(),
                i32::try_from(effective_context).unwrap_or(i32::MAX),
                i32::try_from(train_context).unwrap_or(i32::MAX),
                i32::try_from(threads).unwrap_or(i32::MAX),
                i32::try_from(n_embd).unwrap_or(i32::MAX),
                i32::try_from(n_layer).unwrap_or(i32::MAX),
                i32::try_from(n_head).unwrap_or(i32::MAX),
                i32::try_from(n_head_kv).unwrap_or(i32::MAX),
                i32::try_from(n_ff).unwrap_or(i32::MAX),
                i32::try_from(n_vocab).unwrap_or(i32::MAX),
                i32::try_from(key_length).unwrap_or(i32::MAX),
                rope_theta as f32,
                rms_eps as f32,
                &mut handle,
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if rc != 0 || handle.is_null() {
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }

        let mut shim_vocab = 0i32;
        let mut shim_ctx_train = 0i32;
        let mut shim_chunk = 0i32;
        let mut kv_bytes = 0u64;
        let mut arena_bytes = 0u64;
        let mut rope_type = 0i32;
        // SAFETY: handle is non-null and owned here; every output pointer is a
        // live local.
        let info_rc = unsafe {
            zoe_stream_info(
                handle,
                &mut shim_vocab,
                &mut shim_ctx_train,
                &mut shim_chunk,
                &mut kv_bytes,
                &mut arena_bytes,
                &mut rope_type,
            )
        };
        if info_rc != 0 {
            // SAFETY: handle came from zoe_stream_create and is not used again.
            unsafe { zoe_stream_free(handle) };
            return Err(ZoeError::InferenceUnavailable(
                "streaming metadata query failed".into(),
            ));
        }
        if shim_vocab as usize != n_vocab {
            // SAFETY: handle is owned and freed exactly once here.
            unsafe { zoe_stream_free(handle) };
            return Err(ZoeError::Validation(format!(
                "vocabulary mismatch: plan {n_vocab}, shim {shim_vocab}"
            )));
        }
        if shim_chunk <= 0 {
            // SAFETY: handle is owned and freed exactly once here.
            unsafe { zoe_stream_free(handle) };
            return Err(ZoeError::Validation(
                "streaming shim reported a non-positive step chunk".into(),
            ));
        }
        if kv_bytes > config.kv_budget_bytes {
            // SAFETY: handle is owned and freed exactly once here.
            unsafe { zoe_stream_free(handle) };
            return Err(ZoeError::MemoryBudgetExceeded {
                required: kv_bytes,
                limit: config.kv_budget_bytes,
            });
        }
        if !matches!(rope_type, 0 | 2) {
            // SAFETY: handle is owned and freed exactly once here.
            unsafe { zoe_stream_free(handle) };
            return Err(ZoeError::Validation(format!(
                "unsupported RoPE layout {rope_type} reported by the model"
            )));
        }

        let pinned_head_bytes = if config.pin_output_head {
            plan.head_bytes
        } else {
            0
        };
        let estimated_peak_bytes = config
            .resident_budget_bytes
            .saturating_add(kv_bytes)
            .saturating_add(arena_bytes)
            .saturating_add(embedding.row_size.saturating_mul(MAX_STEP_TOKENS as u64))
            .saturating_add((n_vocab as u64).saturating_mul(4));

        let info = StreamingInfo {
            model_path: path.clone(),
            shard_count: summaries.len() as u32,
            architecture: canonical.architecture.architecture.clone(),
            parameter_count: map.total_parameters,
            requested_context,
            effective_context,
            context_clamped_by_kv_budget: context_clamped,
            n_ctx_train: shim_ctx_train.max(0) as u32,
            n_embd: n_embd as u32,
            n_layer: n_layer as u32,
            n_head: n_head as u32,
            n_head_kv: n_head_kv as u32,
            n_ff: n_ff as u32,
            n_vocab: n_vocab as u32,
            head_dim: key_length as u32,
            max_chunk: shim_chunk as u32,
            rope_type,
            rope_theta: rope_theta as f32,
            rms_eps: rms_eps as f32,
            threads,
            kv_bytes,
            arena_bytes,
            total_weight_bytes: map.total_weight_bytes,
            max_group_bytes: plan.max_group_bytes,
            group_count: plan.groups.len() as u32,
            resident_budget_bytes: config.resident_budget_bytes,
            kv_budget_bytes: config.kv_budget_bytes,
            pin_output_head: config.pin_output_head,
            pinned_head_bytes,
            estimated_peak_bytes,
            read_strategy:
                "positional seek_read of contiguous runs; LRU group cache; row-addressed \
                 token embeddings; no weight mmap"
                    .into(),
        };
        let telemetry = Arc::new(StreamingTelemetry::new(info.clone()));

        Ok(Self {
            handle,
            path,
            files,
            info,
            plan,
            embedding,
            cache: HashMap::new(),
            resident_bytes: 0,
            tick: 0,
            logits,
            rows,
            piece: Vec::new(),
            scratch: Vec::new(),
            rng: 0,
            telemetry,
        })
    }

    pub fn info(&self) -> &StreamingInfo {
        &self.info
    }

    pub fn telemetry(&self) -> Arc<StreamingTelemetry> {
        self.telemetry.clone()
    }

    pub fn model_path(&self) -> &str {
        &self.path
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        if text.len() > i32::MAX as usize {
            return Err(ZoeError::Validation("prompt is too large".into()));
        }
        let len = text.len() as c_int;
        // The shim returns the required capacity as a negative value, matching
        // llama_tokenize itself.
        let needed = unsafe {
            zoe_stream_tokenize(
                self.handle,
                text.as_ptr() as *const c_char,
                len,
                1,
                1,
                std::ptr::null_mut(),
                0,
            )
        };
        if needed == 0 {
            return Err(ZoeError::Validation("prompt produced zero tokens".into()));
        }
        let mut capacity = if needed < 0 { -needed } else { needed };
        if capacity <= 0 || capacity > i32::MAX - 8 {
            return Err(ZoeError::Validation(
                "tokenizer reported an invalid token count".into(),
            ));
        }
        // llama_tokenize may need a slightly larger buffer on a second call.
        capacity = capacity.saturating_add(8);
        let mut tokens: Vec<i32> = Vec::new();
        tokens.try_reserve_exact(capacity as usize).map_err(|_| {
            ZoeError::MemoryBudgetExceeded {
                required: (capacity as u64).saturating_mul(4),
                limit: 0,
            }
        })?;
        tokens.resize(capacity as usize, 0);
        // SAFETY: the token buffer is live and has the declared capacity; the
        // text pointer is valid for `len` bytes.
        let written = unsafe {
            zoe_stream_tokenize(
                self.handle,
                text.as_ptr() as *const c_char,
                len,
                1,
                1,
                tokens.as_mut_ptr(),
                capacity,
            )
        };
        if written < 0 || written > capacity {
            return Err(ZoeError::InferenceUnavailable(
                "tokenization failed in the streaming shim".into(),
            ));
        }
        tokens.truncate(written as usize);
        if tokens.is_empty() {
            return Err(ZoeError::Validation("prompt produced zero tokens".into()));
        }
        Ok(tokens)
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        if messages.is_empty() {
            return Err(ZoeError::Validation(
                "chat request contains no messages".into(),
            ));
        }
        let mut roles = Vec::with_capacity(messages.len());
        let mut contents = Vec::with_capacity(messages.len());
        for message in messages {
            roles.push(
                CString::new(message.role.as_str())
                    .map_err(|_| ZoeError::Validation("chat role contains a NUL byte".into()))?,
            );
            contents
                .push(CString::new(message.content.as_str()).map_err(|_| {
                    ZoeError::Validation("chat content contains a NUL byte".into())
                })?);
        }
        let role_ptrs: Vec<*const c_char> = roles.iter().map(|role| role.as_ptr()).collect();
        let content_ptrs: Vec<*const c_char> =
            contents.iter().map(|content| content.as_ptr()).collect();

        let transcript_bytes: usize = messages
            .iter()
            .map(|message| message.content.len() + message.role.len() + 32)
            .sum();
        let capacity = transcript_bytes
            .saturating_mul(2)
            .saturating_add(4096)
            .clamp(4096, 8 * 1024 * 1024);
        let mut out = vec![0 as c_char; capacity];
        let mut err = [0 as c_char; ERROR_BUFFER];
        // SAFETY: pointer arrays and buffers are live for the call; the shim
        // writes at most `out.len()` bytes and NUL-terminates on success.
        let n = unsafe {
            zoe_stream_format_chat(
                self.handle,
                role_ptrs.as_ptr(),
                content_ptrs.as_ptr(),
                messages.len() as c_int,
                out.as_mut_ptr(),
                out.len() as c_int,
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if n < 0 {
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }
        let n = (n as usize).min(out.len());
        let bytes: Vec<u8> = out[..n].iter().map(|byte| *byte as u8).collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    // -- bounded group cache -------------------------------------------------

    fn acquire_group(&mut self, group_index: usize) -> Result<Arc<Vec<u8>>> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some(entry) = self.cache.get_mut(&group_index) {
            entry.last_used = tick;
            self.telemetry.record_cache_hit();
            return Ok(entry.data.clone());
        }

        let (size, is_head) = {
            let plan = self
                .plan
                .groups
                .get(group_index)
                .ok_or_else(|| ZoeError::Validation("unknown weight group".into()))?;
            (plan.total_bytes, plan.kind == GroupKind::Head)
        };
        self.telemetry.record_cache_miss();
        // Make room before allocating the incoming group. Reading first would
        // briefly hold the resident cache plus a second full group (the output
        // head is 639 MB), which makes the real process peak much larger than
        // the cache budget on a 6 GB host.
        while self.resident_bytes.saturating_add(size) > self.info.resident_budget_bytes {
            self.evict_one()?;
        }
        let started = Instant::now();
        let data = {
            let plan = &self.plan.groups[group_index];
            match self.read_group_bytes(plan) {
                Ok(data) => Arc::new(data),
                Err(error) => {
                    self.telemetry.record_read_error();
                    return Err(error);
                }
            }
        };
        let micros = started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        self.telemetry.record_group_load(size, micros);

        let pinned = is_head && self.info.pin_output_head;
        self.cache.insert(
            group_index,
            CachedGroup {
                data: data.clone(),
                size,
                pinned,
                last_used: tick,
            },
        );
        self.resident_bytes = self.resident_bytes.saturating_add(size);
        self.telemetry.add_resident(size);
        Ok(data)
    }

    fn evict_one(&mut self) -> Result<()> {
        let victim = self
            .cache
            .iter()
            .filter(|(_, entry)| !entry.pinned)
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(index, _)| *index);
        let Some(index) = victim else {
            return Err(ZoeError::MemoryBudgetExceeded {
                required: self.resident_bytes,
                limit: self.info.resident_budget_bytes,
            });
        };
        if let Some(entry) = self.cache.remove(&index) {
            self.resident_bytes = self.resident_bytes.saturating_sub(entry.size);
            self.telemetry.record_eviction(entry.size);
        }
        Ok(())
    }

    fn read_group_bytes(&self, plan: &GroupPlan) -> Result<Vec<u8>> {
        let len = usize::try_from(plan.total_bytes)
            .map_err(|_| ZoeError::Validation("weight group is too large for this host".into()))?;
        let mut buffer: Vec<u8> = Vec::new();
        buffer
            .try_reserve_exact(len)
            .map_err(|_| ZoeError::MemoryBudgetExceeded {
                required: plan.total_bytes,
                limit: self.info.resident_budget_bytes,
            })?;
        buffer.resize(len, 0);
        for run in &plan.runs {
            let file = self.files.get(run.shard_index).ok_or_else(|| {
                ZoeError::Validation(format!(
                    "weight run references missing storage shard {}",
                    run.shard_index
                ))
            })?;
            let start = usize::try_from(run.buffer_offset).map_err(|_| {
                ZoeError::Validation("weight group offset is too large for this host".into())
            })?;
            let end = start
                .checked_add(usize::try_from(run.len).map_err(|_| {
                    ZoeError::Validation("weight run is too large for this host".into())
                })?)
                .ok_or_else(|| ZoeError::Validation("weight run range overflows".into()))?;
            read_exact_at(file, run.file_offset, &mut buffer[start..end]).map_err(|error| {
                ZoeError::InferenceUnavailable(format!(
                    "failed to read shard {} weights at offset {} ({} bytes): {error}",
                    run.shard_index, run.file_offset, run.len
                ))
            })?;
        }
        Ok(buffer)
    }

    fn evict_all(&mut self) {
        let evicted: u64 = self.cache.values().map(|entry| entry.size).sum();
        self.cache.clear();
        self.resident_bytes = 0;
        if evicted > 0 {
            self.telemetry.remove_resident(evicted);
        }
    }

    // -- execution -----------------------------------------------------------

    fn embed_tokens(&mut self, tokens: &[i32]) -> Result<()> {
        let n = tokens.len();
        let max_chunk = self.info.max_chunk as usize;
        if n == 0 || n > max_chunk {
            return Err(ZoeError::Validation(format!(
                "invalid embedding token count {n} (step chunk {max_chunk})"
            )));
        }
        let row_size = usize::try_from(self.embedding.row_size)
            .map_err(|_| ZoeError::Validation("embedding row is too large".into()))?;
        let needed = row_size
            .checked_mul(n)
            .ok_or_else(|| ZoeError::Validation("embedding chunk size overflows".into()))?;
        if self.rows.len() < needed {
            self.rows
                .try_reserve_exact(needed - self.rows.len())
                .map_err(|_| ZoeError::MemoryBudgetExceeded {
                    required: needed as u64,
                    limit: self.info.resident_budget_bytes,
                })?;
            self.rows.resize(needed, 0);
        }

        let mut index = 0usize;
        while index < n {
            let token = tokens[index];
            if token < 0 || token as u64 >= self.embedding.n_vocab {
                return Err(ZoeError::Validation(format!(
                    "token id {token} is outside the vocabulary"
                )));
            }
            let mut end = index + 1;
            while end < n && tokens[end] == tokens[end - 1] + 1 {
                end += 1;
            }
            let rows = end - index;
            let file_offset = self
                .embedding
                .file_offset
                .checked_add((token as u64).saturating_mul(self.embedding.row_size))
                .ok_or_else(|| ZoeError::Validation("embedding row offset overflows".into()))?;
            let start = index
                .checked_mul(row_size)
                .ok_or_else(|| ZoeError::Validation("embedding buffer offset overflows".into()))?;
            let stop = end
                .checked_mul(row_size)
                .ok_or_else(|| ZoeError::Validation("embedding buffer offset overflows".into()))?;
            let file = self.files.get(self.embedding.shard_index).ok_or_else(|| {
                ZoeError::Validation(format!(
                    "embedding references missing storage shard {}",
                    self.embedding.shard_index
                ))
            })?;
            read_exact_at(file, file_offset, &mut self.rows[start..stop]).map_err(|error| {
                ZoeError::InferenceUnavailable(format!(
                    "failed to read token embedding rows: {error}"
                ))
            })?;
            self.telemetry
                .add_bytes_read((rows as u64).saturating_mul(self.embedding.row_size));
            index = end;
        }

        let mut err = [0 as c_char; ERROR_BUFFER];
        // SAFETY: the rows buffer is live for `needed` bytes and `tokens.len()`
        // does not exceed the shim step chunk.
        let rc = unsafe {
            zoe_stream_embed(
                self.handle,
                self.rows.as_ptr() as *const c_void,
                needed as u64,
                self.embedding.ggml_type,
                i32::try_from(n).unwrap_or(i32::MAX),
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if rc != 0 {
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }
        Ok(())
    }

    fn run_layer(
        &mut self,
        layer: usize,
        n_tokens: usize,
        pos0: usize,
        cancel: &AtomicI32,
    ) -> Result<()> {
        if cancel.load(Ordering::SeqCst) != 0 {
            self.telemetry.record_cancellation();
            return Err(ZoeError::Cancelled("generation cancelled".into()));
        }
        let group_index =
            *self.plan.layer_groups.get(layer).ok_or_else(|| {
                ZoeError::Validation(format!("layer {layer} has no streaming group"))
            })?;
        let group = self.acquire_group(group_index)?;
        let plan = &self.plan.groups[group_index];
        let mut err = [0 as c_char; ERROR_BUFFER];
        // SAFETY: descriptors belong to the plan, the group buffer is held by
        // `group` for the whole call, and every count fits in c_int.
        let rc = unsafe {
            zoe_stream_layer(
                self.handle,
                i32::try_from(layer).unwrap_or(i32::MAX),
                plan.tensors.as_ptr() as *const ZoeStreamTensor,
                i32::try_from(plan.tensors.len()).unwrap_or(i32::MAX),
                group.as_ptr() as *const c_void,
                group.len() as u64,
                i32::try_from(n_tokens).unwrap_or(i32::MAX),
                i32::try_from(pos0).unwrap_or(i32::MAX),
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if rc != 0 {
            self.telemetry.record_execution_error();
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }
        self.telemetry.record_layer();
        Ok(())
    }

    fn run_head(&mut self, n_tokens: usize) -> Result<()> {
        let group_index = self.plan.head_group;
        let group = self.acquire_group(group_index)?;
        let plan = &self.plan.groups[group_index];
        let mut err = [0 as c_char; ERROR_BUFFER];
        // SAFETY: descriptors belong to the plan, the group buffer is held for
        // the call, and the logits buffer has `n_vocab` writable slots.
        let rc = unsafe {
            zoe_stream_head(
                self.handle,
                plan.tensors.as_ptr() as *const ZoeStreamTensor,
                i32::try_from(plan.tensors.len()).unwrap_or(i32::MAX),
                group.as_ptr() as *const c_void,
                group.len() as u64,
                i32::try_from(n_tokens).unwrap_or(i32::MAX),
                self.logits.as_mut_ptr(),
                i32::try_from(self.logits.len()).unwrap_or(i32::MAX),
                err.as_mut_ptr(),
                err.len() as c_int,
            )
        };
        if rc != 0 {
            self.telemetry.record_execution_error();
            return Err(ZoeError::InferenceUnavailable(c_error(&err)));
        }
        Ok(())
    }

    fn run_chunk(&mut self, tokens: &[i32], pos0: usize, cancel: &AtomicI32) -> Result<()> {
        if cancel.load(Ordering::SeqCst) != 0 {
            self.telemetry.record_cancellation();
            return Err(ZoeError::Cancelled("generation cancelled".into()));
        }
        self.embed_tokens(tokens)?;
        for layer in 0..self.info.n_layer as usize {
            self.run_layer(layer, tokens.len(), pos0, cancel)?;
        }
        Ok(())
    }

    fn append_piece(&mut self, token: i32, out: &mut Vec<u8>) -> Result<()> {
        let mut capacity = 256usize;
        loop {
            if self.piece.len() < capacity {
                self.piece
                    .try_reserve_exact(capacity - self.piece.len())
                    .map_err(|_| ZoeError::MemoryBudgetExceeded {
                        required: capacity as u64,
                        limit: 0,
                    })?;
                self.piece.resize(capacity, 0);
            }
            // SAFETY: the piece buffer is live and writable for `capacity`
            // bytes; the shim returns a negative required size when it does
            // not fit.
            let written = unsafe {
                zoe_stream_token_piece(
                    self.handle,
                    token,
                    self.piece.as_mut_ptr() as *mut c_char,
                    i32::try_from(capacity).unwrap_or(i32::MAX),
                )
            };
            if written >= 0 {
                let written = written as usize;
                if written > capacity {
                    return Err(ZoeError::InferenceUnavailable(
                        "token piece exceeded its reported size".into(),
                    ));
                }
                out.try_reserve(written)
                    .map_err(|_| ZoeError::MemoryBudgetExceeded {
                        required: written as u64,
                        limit: 0,
                    })?;
                out.extend_from_slice(&self.piece[..written]);
                return Ok(());
            }
            let required = (-written) as usize;
            if required <= capacity || required > 1024 * 1024 {
                return Err(ZoeError::InferenceUnavailable(
                    "failed to decode a token piece".into(),
                ));
            }
            capacity = required;
        }
    }

    fn is_eog(&self, token: i32) -> bool {
        // SAFETY: the handle is valid for the lifetime of `self` and `token`
        // came from the sampler over this model's vocabulary.
        unsafe { zoe_stream_is_eog(self.handle, token) != 0 }
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        cancel: &AtomicI32,
    ) -> Result<GenerationResult> {
        let generation_started = Instant::now();
        let tokens = self.tokenize(prompt)?;
        let prompt_tokens = tokens.len();
        let context = self.info.effective_context as usize;
        if prompt_tokens >= context {
            return Err(ZoeError::InferenceUnavailable(format!(
                "prompt uses {prompt_tokens} tokens but the streaming context is {context}"
            )));
        }
        let max_tokens = params
            .max_tokens
            .max(1)
            .min(context.saturating_sub(prompt_tokens));
        self.rng = if params.seed == 0 {
            0x9E37_79B9
        } else {
            params.seed
        };

        // Prefill in chunks that fit the shim's bounded step arena.
        let chunk = self.info.max_chunk as usize;
        let mut pos = 0usize;
        let mut last_chunk = 0usize;
        while pos < prompt_tokens {
            if cancel.load(Ordering::SeqCst) != 0 {
                self.telemetry.record_cancellation();
                return Err(ZoeError::Cancelled("generation cancelled".into()));
            }
            let end = (pos + chunk).min(prompt_tokens);
            self.run_chunk(&tokens[pos..end], pos, cancel)?;
            last_chunk = end - pos;
            pos = end;
        }
        if last_chunk == 0 {
            return Err(ZoeError::Validation("prompt produced zero tokens".into()));
        }
        self.run_head(last_chunk)?;
        let prefill_micros = micros_since(generation_started);

        let mut out: Vec<u8> = Vec::new();
        let mut generated = 0usize;
        let mut first_token_micros: Option<u64> = None;
        let finish_reason: &str;

        loop {
            if cancel.load(Ordering::SeqCst) != 0 {
                self.telemetry.record_cancellation();
                return Err(ZoeError::Cancelled("generation cancelled".into()));
            }
            let token = sample_token(&mut self.rng, &self.logits, &mut self.scratch, params)?;
            if first_token_micros.is_none() {
                first_token_micros = Some(micros_since(generation_started));
            }
            if self.is_eog(token) {
                finish_reason = "stop";
                break;
            }
            self.append_piece(token, &mut out)?;
            generated += 1;
            self.telemetry.record_token();
            if generated >= max_tokens {
                finish_reason = "length";
                break;
            }

            // Decode the token just produced, then compute the next logits.
            self.run_chunk(&[token], pos, cancel)?;
            pos += 1;
            self.run_head(1)?;
        }

        let total_micros = micros_since(generation_started);
        let ttft_micros = first_token_micros.unwrap_or(total_micros);
        let decode_micros = total_micros.saturating_sub(ttft_micros);
        self.telemetry.record_generation(
            prefill_micros,
            ttft_micros,
            decode_micros,
            total_micros,
            prompt_tokens as u64,
            generated as u64,
        );

        Ok(GenerationResult {
            text: String::from_utf8_lossy(&out).into_owned(),
            prompt_tokens,
            generated_tokens: generated,
            finish_reason: finish_reason.to_string(),
        })
    }
}

fn micros_since(started: Instant) -> u64 {
    started.elapsed().as_micros().min(u64::MAX as u128) as u64
}

impl Drop for StreamingModel {
    fn drop(&mut self) {
        self.evict_all();
        if !self.handle.is_null() {
            // SAFETY: handle is owned by this model and freed exactly once.
            unsafe { zoe_stream_free(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

fn next_u32(state: &mut u32) -> u32 {
    let mut value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    value
}

fn sample_token(
    rng: &mut u32,
    logits: &[f32],
    scratch: &mut Vec<(f32, u32)>,
    params: &GenerationParams,
) -> Result<i32> {
    if logits.is_empty() {
        return Err(ZoeError::InferenceUnavailable(
            "model produced no logits".into(),
        ));
    }

    if params.temperature <= 0.0 {
        let mut best_index = None;
        let mut best_value = f32::NEG_INFINITY;
        for (index, value) in logits.iter().enumerate() {
            if value.is_finite() && *value > best_value {
                best_value = *value;
                best_index = Some(index);
            }
        }
        return match best_index {
            Some(index) => Ok(index as i32),
            None => Err(ZoeError::InferenceUnavailable(
                "model logits contained no finite value".into(),
            )),
        };
    }

    scratch.clear();
    scratch
        .try_reserve(logits.len())
        .map_err(|_| ZoeError::MemoryBudgetExceeded {
            required: (logits.len() as u64).saturating_mul(8),
            limit: 0,
        })?;
    for (index, value) in logits.iter().enumerate() {
        scratch.push((
            if value.is_finite() {
                *value
            } else {
                f32::NEG_INFINITY
            },
            index as u32,
        ));
    }
    scratch.sort_unstable_by(|left, right| {
        right
            .0
            .partial_cmp(&left.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if !scratch
        .first()
        .map(|entry| entry.0.is_finite())
        .unwrap_or(false)
    {
        return Err(ZoeError::InferenceUnavailable(
            "model logits contained no finite value".into(),
        ));
    }

    if params.top_k > 0 {
        let keep = (params.top_k as usize).min(scratch.len());
        scratch.truncate(keep);
    }
    let first = scratch
        .first()
        .ok_or_else(|| ZoeError::InferenceUnavailable("sampling scratch buffer is empty".into()))?;
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let max = first.0 as f64;
        let mut total = 0.0f64;
        for (value, _) in scratch.iter() {
            total += ((*value as f64) - max).exp();
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(ZoeError::InferenceUnavailable(
                "top-p softmax is degenerate".into(),
            ));
        }
        let mut cumulative = 0.0f64;
        let mut keep = 1usize;
        for (index, (value, _)) in scratch.iter().enumerate() {
            cumulative += ((*value as f64) - max).exp();
            if cumulative / total >= params.top_p as f64 {
                keep = index + 1;
                break;
            }
        }
        scratch.truncate(keep);
    }

    let temperature = (params.temperature as f64).max(1e-4);
    let first = scratch
        .first()
        .ok_or_else(|| ZoeError::InferenceUnavailable("sampling scratch buffer is empty".into()))?;
    let max = first.0 as f64;
    let mut total = 0.0f64;
    for (value, _) in scratch.iter() {
        total += ((*value as f64 - max) / temperature).exp();
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(ZoeError::InferenceUnavailable(
            "sampling distribution is degenerate".into(),
        ));
    }
    let mut target = (next_u32(rng) as f64 / (u32::MAX as f64 + 1.0)) * total;
    let mut last = first.1;
    for (value, index) in scratch.iter() {
        let weight = ((*value as f64 - max) / temperature).exp();
        last = *index;
        if target < weight {
            return Ok(*index as i32);
        }
        target -= weight;
    }
    Ok(last as i32)
}

// ---------------------------------------------------------------------------
// Planning helpers
// ---------------------------------------------------------------------------

fn validate_map_against_summary(
    map: &ModelExecutionMap,
    summaries: &[GgufFileSummary],
) -> Result<()> {
    let total_tensors = summaries.iter().try_fold(0usize, |total, summary| {
        total.checked_add(summary.tensors.len())
    });
    let total_tensors = total_tensors
        .ok_or_else(|| ZoeError::Validation("GGUF tensor count overflows usize".into()))?;
    if map.tensors.len() != total_tensors {
        return Err(ZoeError::Validation(format!(
            "execution map lists {} tensors but the GGUF shard set contains {}; regenerate the map",
            map.tensors.len(),
            total_tensors
        )));
    }
    let mut by_name: HashMap<&str, (usize, &GgufTensorInfo)> = HashMap::new();
    for (shard_index, summary) in summaries.iter().enumerate() {
        for tensor in &summary.tensors {
            if by_name
                .insert(tensor.name.as_str(), (shard_index, tensor))
                .is_some()
            {
                return Err(ZoeError::Validation(format!(
                    "tensor '{}' appears in more than one GGUF shard",
                    tensor.name
                )));
            }
        }
    }
    for tensor in &map.tensors {
        let Some((shard_index, source)) = by_name.get(tensor.name.as_str()) else {
            return Err(ZoeError::Validation(format!(
                "execution map tensor '{}' is missing from the GGUF shard set",
                tensor.name
            )));
        };
        if tensor.storage_shard_index != *shard_index {
            return Err(ZoeError::Validation(format!(
                "execution map tensor '{}' claims shard {} but the GGUF stores it in shard {}",
                tensor.name, tensor.storage_shard_index, shard_index
            )));
        }
        if tensor.offset != source.offset
            || tensor.size_bytes != source.size_bytes
            || tensor.dtype != source.dtype
            || tensor.dimensions != source.dimensions
        {
            return Err(ZoeError::Validation(format!(
                "execution map tensor '{}' does not match the GGUF tensor header",
                tensor.name
            )));
        }
    }
    Ok(())
}

fn shim_role(tensor: &TensorRecord, kind: GroupKind) -> Result<i32> {
    let role = match tensor.role {
        TensorRole::TokenEmbedding => 16,
        TensorRole::AttentionNorm => 1,
        TensorRole::AttentionQ => 2,
        TensorRole::AttentionK => 4,
        TensorRole::AttentionV => 6,
        TensorRole::AttentionOutput => 8,
        TensorRole::FfnNorm => 9,
        TensorRole::FfnGate => 10,
        TensorRole::FfnUp => 11,
        TensorRole::FfnDown => 12,
        TensorRole::FinalNorm => 13,
        TensorRole::OutputHead => 14,
        TensorRole::AttentionQkv => {
            return Err(ZoeError::UnsupportedArchitecture(format!(
                "fused QKV tensor '{}' is not supported by the streaming executor",
                tensor.name
            )))
        }
        TensorRole::Other => match kind {
            GroupKind::Layer(layer) => {
                if tensor.name == format!("blk.{layer}.attn_q.bias") {
                    3
                } else if tensor.name == format!("blk.{layer}.attn_k.bias") {
                    5
                } else if tensor.name == format!("blk.{layer}.attn_v.bias") {
                    7
                } else if tensor.name == "output.bias" {
                    15
                } else {
                    return Err(ZoeError::Validation(format!(
                        "unsupported tensor '{}' in layer group {layer}",
                        tensor.name
                    )));
                }
            }
            GroupKind::Head => {
                if tensor.name == "output.bias" {
                    15
                } else {
                    return Err(ZoeError::Validation(format!(
                        "unsupported tensor '{}' in output-head group",
                        tensor.name
                    )));
                }
            }
            GroupKind::Embedding => {
                return Err(ZoeError::Validation(format!(
                    "unsupported tensor '{}' in embedding group",
                    tensor.name
                )))
            }
        },
    };
    Ok(role)
}

fn build_plan(map: &ModelExecutionMap, shard_data_offsets: &[u64]) -> Result<StreamingPlan> {
    let records: HashMap<&str, &TensorRecord> = map
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();

    let mut groups = Vec::with_capacity(map.execution_groups.len());
    let mut embedding_group = None;
    let mut head_group = None;
    // Grown on demand: the number of execution groups is not the number of
    // transformer layers (the map also carries embedding and output groups).
    let mut layer_groups: Vec<Option<usize>> = Vec::new();

    for group in &map.execution_groups {
        // The executor indexes plans by execution-group order and validates
        // that the compiler emitted indices 0..N in that order. A sparse or
        // reordered table is rejected instead of silently reading the wrong
        // weights.
        if group.group_index != groups.len() {
            return Err(ZoeError::Validation(format!(
                "execution group indices are not sequential: expected {}, found {}",
                groups.len(),
                group.group_index
            )));
        }
        let members = collect_group_tensors(group, &records)?;
        let kind = classify_group(&members)?;
        let plan = build_group_plan(group, &members, map, shard_data_offsets, kind)?;
        match kind {
            GroupKind::Embedding => {
                if embedding_group.replace(group.group_index).is_some() {
                    return Err(ZoeError::Validation(
                        "execution map contains multiple embedding groups".into(),
                    ));
                }
            }
            GroupKind::Head => {
                if head_group.replace(group.group_index).is_some() {
                    return Err(ZoeError::Validation(
                        "execution map contains multiple output-head groups".into(),
                    ));
                }
            }
            GroupKind::Layer(layer) => {
                if layer_groups.len() <= layer {
                    layer_groups.resize(layer + 1, None);
                }
                let slot = &mut layer_groups[layer];
                if slot.replace(group.group_index).is_some() {
                    return Err(ZoeError::Validation(format!(
                        "layer {layer} appears in more than one execution group"
                    )));
                }
            }
        }
        groups.push(plan);
    }

    let embedding_group = embedding_group
        .ok_or_else(|| ZoeError::Validation("execution map has no embedding group".into()))?;
    let head_group = head_group
        .ok_or_else(|| ZoeError::Validation("execution map has no output-head group".into()))?;
    let mut ordered_layers = Vec::with_capacity(layer_groups.len());
    for (layer, slot) in layer_groups.iter().enumerate() {
        match slot {
            Some(index) => ordered_layers.push(*index),
            None => {
                return Err(ZoeError::Validation(format!(
                    "execution map is missing layer group {layer}"
                )))
            }
        }
    }

    let max_group_bytes = groups
        .iter()
        .map(|group| group.total_bytes)
        .max()
        .unwrap_or(0);
    let max_layer_bytes = ordered_layers
        .iter()
        .filter_map(|index| groups.get(*index))
        .map(|group| group.total_bytes)
        .max()
        .unwrap_or(0);
    let head_bytes = groups
        .get(head_group)
        .map(|group| group.total_bytes)
        .unwrap_or(0);

    Ok(StreamingPlan {
        groups,
        layer_groups: ordered_layers,
        embedding_group,
        head_group,
        max_group_bytes,
        max_layer_bytes,
        head_bytes,
    })
}

fn collect_group_tensors<'a>(
    group: &ExecutionGroup,
    records: &HashMap<&str, &'a TensorRecord>,
) -> Result<Vec<&'a TensorRecord>> {
    let mut members = Vec::with_capacity(group.tensor_names.len());
    for name in &group.tensor_names {
        let tensor = records.get(name.as_str()).ok_or_else(|| {
            ZoeError::Validation(format!(
                "execution group {} references unknown tensor '{}'",
                group.group_index, name
            ))
        })?;
        members.push(*tensor);
    }
    if members.is_empty() {
        return Err(ZoeError::Validation(format!(
            "execution group {} contains no tensors",
            group.group_index
        )));
    }
    Ok(members)
}

fn classify_group(members: &[&TensorRecord]) -> Result<GroupKind> {
    let has_embedding = members
        .iter()
        .any(|tensor| tensor.role == TensorRole::TokenEmbedding);
    let has_head = members
        .iter()
        .any(|tensor| matches!(tensor.role, TensorRole::OutputHead | TensorRole::FinalNorm));
    let mut layer: Option<usize> = None;
    for tensor in members {
        if let Some(index) = tensor.layer_index {
            match layer {
                Some(existing) if existing != index => {
                    return Err(ZoeError::Validation(
                        "execution group mixes multiple transformer layers".into(),
                    ))
                }
                Some(_) => {}
                None => layer = Some(index),
            }
        }
    }

    match (has_embedding, has_head, layer) {
        (true, false, None) => Ok(GroupKind::Embedding),
        (false, false, Some(index)) => Ok(GroupKind::Layer(index)),
        (false, true, None) => Ok(GroupKind::Head),
        (false, false, None) => Err(ZoeError::Validation(
            "execution group cannot be classified for streamed execution".into(),
        )),
        _ => Err(ZoeError::Validation(
            "execution group mixes incompatible tensor roles".into(),
        )),
    }
}

/// Resolve a map tensor to an absolute byte offset in its physical shard.
///
/// The tensor offset stored in the map is relative to the tensor-data section
/// of the shard that owns it, so a split model has one data offset per shard.
fn tensor_file_offset(
    map: &ModelExecutionMap,
    tensor: &TensorRecord,
    shard_data_offsets: &[u64],
) -> Result<u64> {
    let shard = map
        .storage_shards
        .get(tensor.storage_shard_index)
        .ok_or_else(|| {
            ZoeError::Validation(format!(
                "tensor '{}' references missing storage shard {}",
                tensor.name, tensor.storage_shard_index
            ))
        })?;
    let data_offset = *shard_data_offsets
        .get(tensor.storage_shard_index)
        .ok_or_else(|| {
            ZoeError::Validation(format!(
                "storage shard {} has no resolved data offset",
                tensor.storage_shard_index
            ))
        })?;
    let tensor_end = tensor
        .offset
        .checked_add(tensor.size_bytes)
        .ok_or_else(|| ZoeError::Validation("tensor byte range overflows".into()))?;
    if tensor_end > shard.size_bytes {
        return Err(ZoeError::Validation(format!(
            "tensor '{}' range {}..{} exceeds storage shard {} tensor bytes {}",
            tensor.name, tensor.offset, tensor_end, tensor.storage_shard_index, shard.size_bytes
        )));
    }
    data_offset
        .checked_add(tensor.offset)
        .ok_or_else(|| ZoeError::Validation("tensor file offset overflows".into()))
}

fn build_group_plan(
    group: &ExecutionGroup,
    members: &[&TensorRecord],
    map: &ModelExecutionMap,
    shard_data_offsets: &[u64],
    kind: GroupKind,
) -> Result<GroupPlan> {
    let mut ordered: Vec<&TensorRecord> = members.to_vec();
    // Packing order is (shard, shard-relative offset) so no run spans two
    // files. A transformer layer may legitimately straddle a split boundary
    // (the 14B test model splits layer 45 across shards 2 and 3).
    ordered.sort_by_key(|tensor| (tensor.storage_shard_index, tensor.offset));

    let mut runs: Vec<PlanRun> = Vec::new();
    for tensor in &ordered {
        let absolute = tensor_file_offset(map, tensor, shard_data_offsets)?;
        match runs.last_mut() {
            Some(run) if run.shard_index == tensor.storage_shard_index => {
                let run_end = run
                    .file_offset
                    .checked_add(run.len)
                    .ok_or_else(|| ZoeError::Validation("weight run overflows".into()))?;
                if absolute < run_end {
                    return Err(ZoeError::Validation(format!(
                        "tensor '{}' overlaps another tensor in group {}",
                        tensor.name, group.group_index
                    )));
                }
                if absolute == run_end {
                    run.len = run
                        .len
                        .checked_add(tensor.size_bytes)
                        .ok_or_else(|| ZoeError::Validation("weight run overflows".into()))?;
                } else {
                    runs.push(PlanRun {
                        shard_index: tensor.storage_shard_index,
                        file_offset: absolute,
                        len: tensor.size_bytes,
                        buffer_offset: 0,
                    });
                }
            }
            _ => runs.push(PlanRun {
                shard_index: tensor.storage_shard_index,
                file_offset: absolute,
                len: tensor.size_bytes,
                buffer_offset: 0,
            }),
        }
    }

    let mut total_bytes = 0u64;
    for run in &mut runs {
        run.buffer_offset = total_bytes;
        total_bytes = total_bytes
            .checked_add(run.len)
            .ok_or_else(|| ZoeError::Validation("weight group size overflows".into()))?;
    }

    let mut tensors = Vec::with_capacity(ordered.len());
    for tensor in ordered {
        let absolute = tensor_file_offset(map, tensor, shard_data_offsets)?;
        let run = runs
            .iter()
            .find(|run| {
                run.shard_index == tensor.storage_shard_index
                    && absolute >= run.file_offset
                    && absolute
                        .checked_add(tensor.size_bytes)
                        .map(|end| end <= run.file_offset.saturating_add(run.len))
                        .unwrap_or(false)
            })
            .ok_or_else(|| {
                ZoeError::Validation(format!(
                    "tensor '{}' does not fit inside a weight run",
                    tensor.name
                ))
            })?;
        let data_offset_in_group = run
            .buffer_offset
            .checked_add(absolute - run.file_offset)
            .ok_or_else(|| ZoeError::Validation("tensor buffer offset overflows".into()))?;
        let role = shim_role(tensor, kind)?;
        let ggml_type = tensor.dtype.ggml_type_id().ok_or_else(|| {
            ZoeError::Validation(format!(
                "tensor '{}' uses a dtype the streaming backend cannot execute",
                tensor.name
            ))
        })?;
        let mut ne = [1i64; 4];
        if tensor.dimensions.is_empty() || tensor.dimensions.len() > 4 {
            return Err(ZoeError::Validation(format!(
                "tensor '{}' has an unsupported rank",
                tensor.name
            )));
        }
        for (index, dimension) in tensor.dimensions.iter().enumerate() {
            ne[index] = i64::try_from(*dimension).map_err(|_| {
                ZoeError::Validation(format!("tensor '{}' dimension is too large", tensor.name))
            })?;
        }
        tensors.push(PlanTensor {
            desc: ZoeStreamTensor {
                role,
                ggml_type,
                n_dims: tensor.dimensions.len() as i32,
                ne,
                data_offset: data_offset_in_group,
            },
        });
    }

    validate_group_roles(group, kind, &tensors)?;
    Ok(GroupPlan {
        kind,
        tensors,
        runs,
        total_bytes,
    })
}

fn validate_group_roles(
    group: &ExecutionGroup,
    kind: GroupKind,
    tensors: &[PlanTensor],
) -> Result<()> {
    let mut seen = [false; 20];
    for tensor in tensors {
        let index = tensor.desc.role as usize;
        if index >= seen.len() {
            return Err(ZoeError::Validation(format!(
                "group {} contains a tensor with an invalid role {}",
                group.group_index, tensor.desc.role
            )));
        }
        if seen[index] {
            return Err(ZoeError::Validation(format!(
                "group {} contains duplicate role {}",
                group.group_index, tensor.desc.role
            )));
        }
        seen[index] = true;
    }
    let required: &[i32] = match kind {
        GroupKind::Embedding => &[16],
        GroupKind::Head => &[13, 14],
        GroupKind::Layer(_) => &[1, 2, 4, 6, 8, 9, 10, 11, 12],
    };
    for role in required {
        if !seen[*role as usize] {
            return Err(ZoeError::Validation(format!(
                "group {} is missing required tensor role {}",
                group.group_index, role
            )));
        }
    }
    if kind == GroupKind::Embedding && tensors.len() != 1 {
        return Err(ZoeError::Validation(
            "embedding group must contain exactly one tensor".into(),
        ));
    }
    Ok(())
}

fn build_embedding_plan(plan: &StreamingPlan) -> Result<EmbeddingPlan> {
    let group = plan
        .groups
        .get(plan.embedding_group)
        .ok_or_else(|| ZoeError::Validation("embedding group is missing".into()))?;
    if group.kind != GroupKind::Embedding || group.tensors.len() != 1 {
        return Err(ZoeError::Validation("embedding group is malformed".into()));
    }
    let tensor = &group.tensors[0];
    if tensor.desc.ne[1] <= 0 || tensor.desc.ne[0] <= 0 {
        return Err(ZoeError::Validation(
            "embedding tensor has invalid dimensions".into(),
        ));
    }
    let run = group
        .runs
        .first()
        .ok_or_else(|| ZoeError::Validation("embedding group has no byte range".into()))?;
    let file_offset = run
        .file_offset
        .checked_add(tensor.desc.data_offset.saturating_sub(run.buffer_offset))
        .ok_or_else(|| ZoeError::Validation("embedding file offset overflows".into()))?;
    let n_vocab = tensor.desc.ne[1] as u64;
    // The row size comes from the packed tensor size, not from a float
    // assumption: quantized rows are block-aligned.
    if group.total_bytes == 0 || group.total_bytes % n_vocab != 0 {
        return Err(ZoeError::Validation(
            "embedding tensor size is not a whole number of vocabulary rows".into(),
        ));
    }
    let row_bytes = group.total_bytes / n_vocab;
    if row_bytes == 0 {
        return Err(ZoeError::Validation(
            "embedding tensor has zero-size rows".into(),
        ));
    }
    Ok(EmbeddingPlan {
        shard_index: run.shard_index,
        file_offset,
        row_size: row_bytes,
        n_vocab,
        ggml_type: tensor.desc.ggml_type,
    })
}

// ---------------------------------------------------------------------------
// Backend wrapper
// ---------------------------------------------------------------------------

pub struct StreamingInferenceBackend {
    model: Option<StreamingModel>,
    config: StreamingConfig,
    status: BackendStatus,
}

impl StreamingInferenceBackend {
    pub fn new(config: StreamingConfig) -> Self {
        Self {
            model: None,
            config,
            status: BackendStatus::Unloaded,
        }
    }

    fn unload_inner(&mut self) {
        self.model = None;
        self.status = BackendStatus::Unloaded;
    }
}

impl InferenceBackend for StreamingInferenceBackend {
    fn name(&self) -> &str {
        "zoe_managed_streaming"
    }

    fn status(&self) -> BackendStatus {
        self.status.clone()
    }

    fn load_model(&mut self, map: &ModelExecutionMap) -> Result<()> {
        self.unload_inner();
        match StreamingModel::load(map, &self.config) {
            Ok(model) => {
                self.status = BackendStatus::Ready;
                self.model = Some(model);
                Ok(())
            }
            Err(error) => {
                self.status = BackendStatus::Error(error.to_string());
                Err(error)
            }
        }
    }

    fn forward_step(&mut self, _token: u32) -> Result<Vec<f32>> {
        Err(ZoeError::InferenceUnavailable(
            "the streaming backend exposes generation, not single-token logits".into(),
        ))
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| ZoeError::InferenceUnavailable("no streaming model is loaded".into()))?;
        model.format_chat(messages)
    }

    fn generate(&mut self, prompt: &str, params: &GenerationParams) -> Result<GenerationResult> {
        self.generate_with_cancel(prompt, params, &AtomicI32::new(0))
    }

    fn generate_with_cancel(
        &mut self,
        prompt: &str,
        params: &GenerationParams,
        cancel: &AtomicI32,
    ) -> Result<GenerationResult> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| ZoeError::InferenceUnavailable("no streaming model is loaded".into()))?;
        match model.generate(prompt, params, cancel) {
            Ok(result) => Ok(result),
            Err(error) => {
                if !matches!(error, ZoeError::Cancelled(_)) {
                    self.status = BackendStatus::Error(error.to_string());
                }
                Err(error)
            }
        }
    }

    fn loaded_model_metrics(&self) -> Option<LoadedModelMetrics> {
        let model = self.model.as_ref()?;
        let info = model.info();
        Some(LoadedModelMetrics {
            parameter_count: info.parameter_count,
            model_size_bytes: info.total_weight_bytes,
            state_size_bytes: info.kv_bytes,
            context_length: info.effective_context,
        })
    }

    fn unload(&mut self) -> Result<()> {
        self.unload_inner();
        Ok(())
    }

    fn execution_mode(&self) -> Option<super::backend::ExecutionMode> {
        self.model
            .as_ref()
            .map(|_| super::backend::ExecutionMode::ZoeManagedStreaming)
    }

    fn execution_note(&self) -> Option<String> {
        let model = self.model.as_ref()?;
        let info = model.info();
        Some(format!(
            "ZOE-owned buffers; requested context {}, effective {}; KV {} bytes; {}",
            info.requested_context, info.effective_context, info.kv_bytes, info.read_strategy
        ))
    }

    fn streaming_telemetry(&self) -> Option<Arc<StreamingTelemetry>> {
        self.model.as_ref().map(StreamingModel::telemetry)
    }

    fn set_runtime_config(&mut self, config: super::backend::BackendRuntimeConfig) -> Result<()> {
        if self.model.is_some() {
            return Err(ZoeError::Validation(
                "unload the streaming model before changing its configuration".into(),
            ));
        }
        self.config = StreamingConfig {
            resident_budget_bytes: config.resident_budget_bytes,
            kv_budget_bytes: config.kv_budget_bytes,
            pin_output_head: config.pin_output_head,
            threads: config.threads,
            context_length: config.context_length,
        };
        Ok(())
    }
}

impl Drop for StreamingInferenceBackend {
    fn drop(&mut self) {
        self.unload_inner();
    }
}

// ---------------------------------------------------------------------------
// OS helpers
// ---------------------------------------------------------------------------

fn c_error(buffer: &[c_char]) -> String {
    // SAFETY: the shim NUL-terminates every error buffer it writes.
    let message = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if message.is_empty() {
        "native streaming operation failed".into()
    } else {
        message
    }
}

#[cfg(windows)]
fn read_exact_at(file: &File, offset: u64, destination: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut position = offset;
    let mut remaining = destination;
    while !remaining.is_empty() {
        let read = file.seek_read(remaining, position)?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected end of model file",
            ));
        }
        position = position
            .checked_add(read as u64)
            .ok_or_else(|| std::io::Error::other("file offset overflow"))?;
        let (_, rest) = remaining.split_at_mut(read);
        remaining = rest;
    }
    Ok(())
}

#[cfg(not(windows))]
fn read_exact_at(file: &File, offset: u64, destination: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut position = offset;
    let mut remaining = destination;
    while !remaining.is_empty() {
        let read = file.read_at(remaining, position)?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected end of model file",
            ));
        }
        position = position
            .checked_add(read as u64)
            .ok_or_else(|| std::io::Error::other("file offset overflow"))?;
        let (_, rest) = remaining.split_at_mut(read);
        remaining = rest;
    }
    Ok(())
}

#[cfg(test)]
mod multi_shard_plan_tests {
    use super::*;
    use crate::architecture::TensorRole;
    use crate::core::types::{DeviceTarget, LogicalStage};
    use crate::formats::gguf::GgufDType;
    use crate::mapping::StorageShardInfo;

    fn tensor(
        name: &str,
        role: TensorRole,
        shard: usize,
        offset: u64,
        size_bytes: u64,
    ) -> TensorRecord {
        TensorRecord {
            name: name.into(),
            role,
            layer_index: Some(0),
            dimensions: vec![4, 4],
            dtype: GgufDType::F32,
            offset,
            size_bytes,
            storage_shard_index: shard,
            is_tied_weight: false,
            tied_to_tensor: None,
        }
    }

    #[test]
    fn group_plan_packs_one_run_per_physical_shard() {
        let records = vec![
            tensor(
                "blk.0.attn_norm.weight",
                TensorRole::AttentionNorm,
                0,
                0,
                16,
            ),
            tensor("blk.0.attn_q.weight", TensorRole::AttentionQ, 0, 16, 64),
            tensor("blk.0.attn_k.weight", TensorRole::AttentionK, 0, 80, 64),
            tensor("blk.0.attn_v.weight", TensorRole::AttentionV, 0, 144, 64),
            tensor(
                "blk.0.attn_output.weight",
                TensorRole::AttentionOutput,
                1,
                0,
                64,
            ),
            tensor("blk.0.ffn_norm.weight", TensorRole::FfnNorm, 1, 64, 16),
            tensor("blk.0.ffn_gate.weight", TensorRole::FfnGate, 1, 80, 64),
            tensor("blk.0.ffn_up.weight", TensorRole::FfnUp, 1, 144, 64),
            tensor("blk.0.ffn_down.weight", TensorRole::FfnDown, 1, 208, 64),
        ];
        let group = ExecutionGroup {
            group_index: 0,
            name: "layer.0".into(),
            stage: LogicalStage::Layer(0),
            tensor_names: records.iter().map(|record| record.name.clone()).collect(),
            total_weight_bytes: records.iter().map(|record| record.size_bytes).sum(),
            dependencies: vec![],
            tiles: vec![],
            can_tile: false,
            target_device: DeviceTarget::Cpu,
        };
        let map = ModelExecutionMap {
            model_id: crate::core::types::ModelId::from("split-plan-test"),
            architecture: "qwen2".into(),
            context_length: 128,
            total_parameters: 0,
            total_weight_bytes: 480,
            data_offset: 1000,
            storage_shards: vec![
                StorageShardInfo {
                    shard_index: 0,
                    path: "shard-1.gguf".into(),
                    size_bytes: 208,
                    data_offset: 1000,
                },
                StorageShardInfo {
                    shard_index: 1,
                    path: "shard-2.gguf".into(),
                    size_bytes: 272,
                    data_offset: 2000,
                },
            ],
            tensors: records.clone(),
            execution_groups: vec![group.clone()],
            residency_groups: vec![],
            max_group_weight_bytes: 480,
            working_set_limit_bytes: 1 << 20,
            created_at_epoch_ms: 0,
        };

        let members: Vec<&TensorRecord> = records.iter().collect();
        let plan = build_group_plan(&group, &members, &map, &[1000, 2000], GroupKind::Layer(0))
            .expect("split layer plan builds");

        assert_eq!(plan.total_bytes, 480);
        assert_eq!(plan.runs.len(), 2);
        assert_eq!(plan.runs[0].shard_index, 0);
        assert_eq!(plan.runs[0].file_offset, 1000);
        assert_eq!(plan.runs[0].len, 208);
        assert_eq!(plan.runs[0].buffer_offset, 0);
        assert_eq!(plan.runs[1].shard_index, 1);
        assert_eq!(plan.runs[1].file_offset, 2000);
        assert_eq!(plan.runs[1].len, 272);
        assert_eq!(plan.runs[1].buffer_offset, 208);

        // Every packed tensor must point inside the packed buffer, and the
        // five tensors from shard 1 must sit after the four from shard 0.
        for tensor in &plan.tensors {
            assert!(tensor.desc.data_offset < plan.total_bytes);
        }
        assert_eq!(plan.tensors.len(), 9);
        let shard_one_tensors = plan
            .tensors
            .iter()
            .filter(|tensor| tensor.desc.data_offset >= plan.runs[1].buffer_offset)
            .count();
        assert_eq!(shard_one_tensors, 5);
    }
}
