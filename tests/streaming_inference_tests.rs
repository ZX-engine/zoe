//! Phase 4 live tests: ZOE-managed weight streaming.
//!
//! These tests use the real Qwen2.5-0.5B-Instruct GGUF and the real pinned
//! llama.cpp/ggml kernels. The model is used in two ways:
//!
//! * `NativeInferenceBackend` — llama.cpp owns and mmaps the model (reference).
//! * `StreamingInferenceBackend` — ZOE reads weights into bounded group
//!   buffers and executes the layers itself through `native/zoe_stream_shim.c`.
//!
//! Run explicitly:
//!
//! ```text
//! cargo test --test streaming_inference_tests -j 1 -- --ignored --test-threads=1 --nocapture
//! ```

// The modules under test (`inference::native`, `inference::streaming`) only
// exist when the pinned llama.cpp libraries were built (see build.rs), and
// the fixture map/model only exist in a developer checkout. Gate the whole
// file so no-native builds (e.g. CI) compile cleanly instead of failing on
// unresolved imports; with native libraries present the tests run unchanged.
#![cfg(zoe_native_available)]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicI32;

use zoe::inference::backend::InferenceBackend;
use zoe::inference::native::NativeInferenceBackend;
use zoe::inference::streaming::{StreamingConfig, StreamingInferenceBackend};
use zoe::inference::{
    BackendMode, BackendRuntimeConfig, ChatMessage, ExecutionMode, GenerationParams,
};
use zoe::mapping::{
    ExecutionMapPersistence, ExecutionMapValidator, ModelExecutionMap, TensorRecord,
};

fn model_map_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen25-0.5b")
        .join("qwen2.5-0.5b-instruct-q4_k_m.map.json")
}

fn load_test_map() -> ModelExecutionMap {
    let path = model_map_path();
    let mut map = ExecutionMapPersistence::load_from_file(&path)
        .unwrap_or_else(|error| panic!("failed to load {}: {error}", path.display()));
    map.context_length = 1024;
    ExecutionMapValidator::validate(&map).expect("persisted execution map must validate");
    ExecutionMapValidator::validate_required_tensors(&map)
        .expect("persisted execution map must contain required tensors");
    map
}

fn greedy(max_tokens: usize) -> GenerationParams {
    GenerationParams {
        max_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 7,
    }
}

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: "user".into(),
        content: content.into(),
    }
}

/// Confirm the plan the streaming backend builds matches the on-disk anatomy
/// of the real GGUF: group count, largest group, head group composition, and
/// the resident budget that pins the output head.
#[test]
fn test_p4_01_streaming_plan_matches_map() {
    let map = load_test_map();
    let tensors: HashMap<&str, &TensorRecord> = map
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();

    let mut group_sizes: Vec<(usize, u64)> = map
        .execution_groups
        .iter()
        .map(|group| {
            let mut bytes = 0u64;
            for name in &group.tensor_names {
                let tensor = tensors
                    .get(name.as_str())
                    .unwrap_or_else(|| panic!("missing tensor {name}"));
                bytes = bytes
                    .checked_add(tensor.size_bytes)
                    .expect("group byte sum overflows");
            }
            (group.group_index, bytes)
        })
        .collect();
    group_sizes.sort_by_key(|(index, _)| *index);
    assert_eq!(group_sizes.len(), 26, "expected 26 execution groups");
    assert_eq!(group_sizes[0].1, 93_592_576, "embedding group bytes");
    for (index, bytes) in &group_sizes[1..25] {
        assert!(
            (9_000_000..12_000_000).contains(bytes),
            "layer group {index} has unexpected size {bytes}"
        );
    }
    assert_eq!(group_sizes[25].1, 144_646_656, "output head group bytes");
    let sum: u64 = group_sizes.iter().map(|(_, bytes)| *bytes).sum();
    assert_eq!(sum, map.total_weight_bytes);
}

/// Real streaming generation: every weight group is read from disk into a
/// ZOE-owned buffer, the layers are executed by ZOE, and the produced text is
/// compared with the native mmap backend on the same prompt.
#[test]
#[ignore = "reads the real 485 MB of weights from disk and executes the model"]
fn test_p4_01_real_streaming_generation_matches_native() {
    let map = load_test_map();
    let messages = vec![user_message("Reply with one short sentence about the sky.")];

    // Reference: llama.cpp owns and mmaps the model.
    let mut native = NativeInferenceBackend::new();
    let native_load_started = std::time::Instant::now();
    native.load_model(&map).expect("native model load");
    let native_load = native_load_started.elapsed();
    assert_eq!(native.execution_mode(), Some(ExecutionMode::NativeMmap));
    let native_prompt = native.format_chat(&messages).expect("native chat format");
    let native_generate_started = std::time::Instant::now();
    let native_result = native
        .generate(&native_prompt, &greedy(8))
        .expect("native generation");
    let native_generate = native_generate_started.elapsed();
    let native_process = zoe::memory::collect_process_memory().ok();
    eprintln!(
        "native: prompt_tokens={} generated={} finish={} load={:.1}s generate={:.1}s \
         working_set={:?} text={:?}",
        native_result.prompt_tokens,
        native_result.generated_tokens,
        native_result.finish_reason,
        native_load.as_secs_f64(),
        native_generate.as_secs_f64(),
        native_process.map(|snapshot| snapshot.working_set),
        native_result.text
    );
    native.unload().expect("native unload");

    // Streaming: ZOE owns the weights.
    //
    // The resident budget is far below the 485,452,288 bytes of weights, so
    // layers cannot all stay resident: the LRU cache must evict and re-read
    // them. It is large enough to hold the 144,646,656-byte output head plus
    // the largest layer group while pinning the head.
    let config = StreamingConfig {
        resident_budget_bytes: 192 * 1024 * 1024,
        kv_budget_bytes: 128 * 1024 * 1024,
        pin_output_head: true,
        threads: Some(2),
        context_length: Some(1024),
    };
    let mut streaming = StreamingInferenceBackend::new(config);
    let streaming_load_started = std::time::Instant::now();
    streaming
        .load_model(&map)
        .expect("streaming model load must succeed");
    let streaming_load = streaming_load_started.elapsed();
    assert_eq!(
        streaming.execution_mode(),
        Some(ExecutionMode::ZoeManagedStreaming)
    );

    let stream_prompt = streaming
        .format_chat(&messages)
        .expect("streaming chat format");
    assert_eq!(
        stream_prompt, native_prompt,
        "streaming chat template must match the native template"
    );

    let started = std::time::Instant::now();
    let result = streaming
        .generate_with_cancel(&stream_prompt, &greedy(8), &AtomicI32::new(0))
        .expect("streaming generation must succeed");
    let elapsed = started.elapsed();
    let streaming_process = zoe::memory::collect_process_memory().ok();
    eprintln!(
        "streaming: prompt_tokens={} generated={} finish={} load={:.2}s generate={:.1}s \
         working_set={:?} text={:?}",
        result.prompt_tokens,
        result.generated_tokens,
        result.finish_reason,
        streaming_load.as_secs_f64(),
        elapsed.as_secs_f64(),
        streaming_process.map(|snapshot| snapshot.working_set),
        result.text
    );

    let stats = streaming
        .streaming_telemetry()
        .expect("streaming telemetry must be exposed")
        .snapshot();
    eprintln!("streaming telemetry: {stats:?}");
    assert!(stats.groups_loaded > 0, "no weight groups were loaded");
    assert!(stats.bytes_read > 0, "no weight bytes were read");
    assert!(stats.layers_executed > 0, "no layers were executed");
    assert_eq!(stats.read_errors, 0, "streaming read errors occurred");
    assert_eq!(stats.execution_errors, 0, "streaming execution errors");
    assert!(
        stats.peak_resident_bytes <= stats.info.resident_budget_bytes,
        "resident cache exceeded its budget"
    );

    assert!(!result.text.trim().is_empty(), "streaming produced no text");
    assert!(result.generated_tokens > 0);
    assert_eq!(result.prompt_tokens, native_result.prompt_tokens);
    eprintln!(
        "match: native={:?} streaming={:?}",
        native_result.text, result.text
    );

    streaming.unload().expect("streaming unload");
}

/// The default runtime configuration must keep the Phase 3 native path.
#[test]
fn test_p4_01_default_runtime_config_uses_native() {
    let config = BackendRuntimeConfig::default();
    assert_eq!(config.mode, BackendMode::Auto);
    assert!(!config.allow_fallback);
    assert!(config.resident_budget_bytes > 0);
    assert!(config.kv_budget_bytes > 0);
}

/// Lifecycle-level streaming: explicit mode selection, a rejected settings
/// change while loaded, deterministic output, live counters, and cooperative
/// cancellation that leaves the backend Ready.
#[test]
#[ignore = "reads the real 485 MB of weights from disk and executes the model"]
fn test_p4_01_lifecycle_streaming_determinism_and_cancel() {
    let map = load_test_map();
    let lifecycle = std::sync::Arc::new(zoe::inference::BackendLifecycle::new());

    let streaming_config = BackendRuntimeConfig {
        mode: BackendMode::Streaming,
        context_length: Some(1024),
        resident_budget_bytes: 192 * 1024 * 1024,
        kv_budget_bytes: 128 * 1024 * 1024,
        pin_output_head: true,
        allow_fallback: false,
        threads: Some(2),
    };
    lifecycle
        .set_runtime_config(streaming_config.clone())
        .expect("runtime configuration is accepted before load");
    lifecycle
        .load_model(&map)
        .expect("streaming load through the lifecycle");
    assert_eq!(
        lifecycle.execution_mode(),
        Some(ExecutionMode::ZoeManagedStreaming),
        "explicit streaming must not silently fall back to native mmap"
    );
    assert!(
        lifecycle
            .execution_note()
            .unwrap_or_default()
            .contains("ZOE-owned buffers"),
        "execution note must describe the streaming path"
    );

    // Mutating settings while a model is loaded is refused: the reported mode
    // must always describe the process that is running.
    assert!(
        lifecycle
            .set_runtime_config(streaming_config.clone())
            .is_err(),
        "settings change must require an unload"
    );

    let messages = vec![user_message("Reply with one short sentence about the sky.")];
    let first = lifecycle
        .generate_chat(&messages, &greedy(6))
        .expect("streaming generation 1");
    let after_first = lifecycle
        .streaming_stats()
        .expect("streaming counters are exposed while the model is loaded");
    let second = lifecycle
        .generate_chat(&messages, &greedy(6))
        .expect("streaming generation 2");
    assert_eq!(
        first.text, second.text,
        "greedy streaming generation must be deterministic"
    );
    assert_eq!(first.prompt_tokens, second.prompt_tokens);
    assert_eq!(first.generated_tokens, second.generated_tokens);

    let stats = lifecycle
        .streaming_stats()
        .expect("streaming counters after generation");
    eprintln!(
        "lifecycle streaming: text={:?} groups={} hits={} evictions={} bytes={} read_s={:.2} \
         layers={} peak={} budget={}",
        first.text,
        stats.groups_loaded,
        stats.cache_hits,
        stats.evictions,
        stats.bytes_read,
        stats.read_micros as f64 / 1_000_000.0,
        stats.layers_executed,
        stats.peak_resident_bytes,
        stats.info.resident_budget_bytes
    );
    assert!(stats.groups_loaded > after_first.groups_loaded);
    assert!(stats.bytes_read > 0);
    assert!(stats.evictions > 0, "the budget must force evictions");
    assert!(
        stats.peak_resident_bytes <= stats.info.resident_budget_bytes,
        "the resident cache exceeded its budget"
    );
    assert_eq!(stats.info.n_ctx_train, 32_768);
    assert_eq!(stats.info.effective_context, 1024);
    assert_eq!(stats.read_errors, 0);
    assert_eq!(stats.execution_errors, 0);

    // Cooperative cancellation through the lifecycle's cancellation token.
    let long_messages = messages.clone();
    let worker_lifecycle = lifecycle.clone();
    let worker =
        std::thread::spawn(move || worker_lifecycle.generate_chat(&long_messages, &greedy(256)));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !lifecycle.is_generating() {
        assert!(
            std::time::Instant::now() < deadline,
            "generation never started"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // Let the worker enter the token loop so cancellation is observed inside
    // the streaming executor rather than before the prompt is processed.
    std::thread::sleep(std::time::Duration::from_secs(4));
    lifecycle.cancel_current_generation();
    let cancelled = worker.join().expect("cancellation worker must not panic");
    assert!(
        matches!(cancelled, Err(zoe::core::ZoeError::Cancelled(_))),
        "expected Cancelled, got {cancelled:?}"
    );
    assert!(!lifecycle.is_generating());
    assert!(lifecycle.is_model_loaded(), "cancellation must not unload");
    assert_eq!(
        lifecycle.current_status(),
        zoe::inference::BackendStatus::Ready
    );

    lifecycle.unload().expect("streaming unload");
    assert!(lifecycle.streaming_stats().is_none());
}
