//! Live inference tests against the real Qwen2.5-0.5B-Instruct GGUF.
//!
//! These tests are `#[ignore]`d because they map the real 491 MB model and
//! need roughly 600 MB of free RAM. Run them explicitly on the validation
//! machine:
//!
//! ```text
//! cargo test --test live_inference_tests -j 1 -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! The tests assert only what the native backend actually reports: token
//! counts from llama.cpp tokenization/sampling, finish reasons derived from
//! the native return code, and text produced by the native sampler. No output
//! is fabricated.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::AtomicI32;
use std::sync::Arc;
use std::time::{Duration, Instant};

use zoe::core::ZoeError;
use zoe::inference::{BackendLifecycle, BackendStatus, ChatMessage, GenerationParams};
use zoe::mapping::{
    ExecutionMapPersistence, ExecutionMapValidator, ModelExecutionMap, TensorRecord,
};
use zoe::memory::WeightResidencyCache;
use zoe::model::{ModelImportPolicy, ModelImporter};
use zoe::streaming::{
    BoundedBufferPool, CancellationToken, ModelSource, MultiShardModelSource, ReadOptions,
    SourceFileId, TensorStorageLocation,
};

fn model_map_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen25-0.5b")
        .join("qwen2.5-0.5b-instruct-q4_k_m.map.json")
}

/// Load the persisted execution map and shrink the context for the test host.
///
/// The production map uses the model's full 32768-token context, whose KV
/// cache is ~384 MB. This machine has ~1 GB free physical memory, so the live
/// tests use 1024 tokens: enough for a short prompt plus the 256-token
/// generation limit exercised below, while leaving headroom for the mapped
/// model and compute buffers.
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

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: "user".into(),
        content: content.into(),
    }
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

#[test]
#[ignore = "maps the real 491 MB GGUF and needs ~600 MB free RAM"]
fn test_p3_01_live_generation_limits_multiturn_determinism() {
    let map = load_test_map();
    let backend = BackendLifecycle::new();
    assert_eq!(
        backend.backend_name(),
        "native_llama_cpp",
        "live tests require the native llama.cpp backend; build the pinned libraries first"
    );

    backend.load_model(&map).expect("native model load");
    let metrics = backend
        .loaded_model_metrics()
        .expect("native backend must report loaded model metrics");
    assert!(metrics.parameter_count > 0, "parameter count must be real");
    assert!(
        metrics.model_size_bytes > 0,
        "llama_model_size must report mapped bytes"
    );
    assert!(
        metrics.state_size_bytes > 0,
        "llama_state_get_size must report context state bytes"
    );
    assert_eq!(metrics.context_length, 1024);
    eprintln!(
        "native metrics: params={} model_bytes={} state_bytes={} ctx={}",
        metrics.parameter_count,
        metrics.model_size_bytes,
        metrics.state_size_bytes,
        metrics.context_length
    );

    let messages = vec![user_message("Reply with one short sentence about the sky.")];

    // 1. Token limits: 32, 128, and 256 must all produce real tokens and a
    //    finish reason consistent with the native return code.
    for max_tokens in [32usize, 128, 256] {
        let result = backend
            .generate_chat(&messages, &greedy(max_tokens))
            .unwrap_or_else(|error| panic!("generation with max_tokens={max_tokens}: {error}"));
        assert!(
            !result.text.trim().is_empty(),
            "max_tokens={max_tokens} produced empty text"
        );
        assert!(
            result.generated_tokens > 0,
            "max_tokens={max_tokens} produced zero tokens"
        );
        assert!(
            result.generated_tokens <= max_tokens,
            "max_tokens={max_tokens} produced {} tokens",
            result.generated_tokens
        );
        assert!(result.prompt_tokens > 0, "prompt must tokenize");
        assert!(
            result.finish_reason == "stop" || result.finish_reason == "length",
            "unexpected finish reason '{}'",
            result.finish_reason
        );
        eprintln!(
            "max_tokens={max_tokens} prompt_tokens={} generated_tokens={} finish={} text={:?}",
            result.prompt_tokens, result.generated_tokens, result.finish_reason, result.text
        );
    }

    // 2. Determinism: greedy sampling with the same prompt must return the
    //    same text and the same token counts across repeated requests.
    let first = backend
        .generate_chat(&messages, &greedy(24))
        .expect("determinism run 1");
    let second = backend
        .generate_chat(&messages, &greedy(24))
        .expect("determinism run 2");
    let third = backend
        .generate_chat(&messages, &greedy(24))
        .expect("determinism run 3");
    assert_eq!(first.text, second.text, "run 1 and 2 differ");
    assert_eq!(second.text, third.text, "run 2 and 3 differ");
    assert_eq!(first.prompt_tokens, second.prompt_tokens);
    assert_eq!(second.prompt_tokens, third.prompt_tokens);
    assert_eq!(first.generated_tokens, second.generated_tokens);
    assert_eq!(second.generated_tokens, third.generated_tokens);
    eprintln!(
        "determinism: prompt_tokens={} generated_tokens={} text={:?}",
        first.prompt_tokens, first.generated_tokens, first.text
    );

    // 3. Multi-turn formatting: a system + user + assistant + user transcript
    //    must tokenize to a longer prompt than a single user turn.
    let multi_turn = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are a concise assistant.".into(),
        },
        user_message("What color is the daytime sky?"),
        ChatMessage {
            role: "assistant".into(),
            content: "The daytime sky is blue.".into(),
        },
        user_message("And at night?"),
    ];
    let multi = backend
        .generate_chat(&multi_turn, &greedy(24))
        .expect("multi-turn generation");
    assert!(
        multi.prompt_tokens > first.prompt_tokens,
        "multi-turn prompt ({} tokens) must exceed single-turn prompt ({} tokens)",
        multi.prompt_tokens,
        first.prompt_tokens
    );
    assert!(!multi.text.trim().is_empty());
    eprintln!(
        "multi-turn: prompt_tokens={} generated_tokens={} text={:?}",
        multi.prompt_tokens, multi.generated_tokens, multi.text
    );

    // 4. Cross-request isolation: after the multi-turn request, the original
    //    single-turn request must produce the exact same output again. If the
    //    KV cache were not reset, the new request would attend to the previous
    //    conversation and change the result.
    let repeat = backend
        .generate_chat(&messages, &greedy(24))
        .expect("post-multi-turn repeat");
    assert_eq!(
        repeat.text, first.text,
        "output changed after another request; KV cache was not reset"
    );
    assert_eq!(repeat.prompt_tokens, first.prompt_tokens);

    backend.unload().expect("native unload");
    assert!(!backend.is_model_loaded());
    assert_eq!(backend.current_status(), BackendStatus::Unloaded);
}

#[test]
#[ignore = "maps the real 491 MB GGUF and needs ~600 MB free RAM"]
fn test_p3_02_lifecycle_concurrency_and_cancellation() {
    let map = load_test_map();
    let backend = Arc::new(BackendLifecycle::new());
    assert_eq!(
        backend.backend_name(),
        "native_llama_cpp",
        "live tests require the native llama.cpp backend; build the pinned libraries first"
    );

    // Loading twice must replace the existing model without a transient
    // double-residency failure or a stale Ready/Error state.
    backend.load_model(&map).expect("first load");
    backend
        .load_model(&map)
        .expect("reload replaces the loaded model");
    assert!(backend.is_model_loaded());
    assert_eq!(backend.current_status(), BackendStatus::Ready);

    let messages = vec![user_message("Count from one to five.")];
    let short = greedy(16);

    // 1. Concurrent callers are serialized by the lifecycle mutex. Both must
    //    succeed and the process must remain healthy.
    let mut handles = Vec::new();
    for _ in 0..2 {
        let backend = backend.clone();
        let messages = messages.clone();
        let params = short.clone();
        handles.push(std::thread::spawn(move || {
            backend.generate_chat(&messages, &params)
        }));
    }
    for handle in handles {
        let result = handle
            .join()
            .expect("concurrent worker must not panic")
            .expect("concurrent generation must succeed");
        assert!(!result.text.trim().is_empty());
        assert!(result.generated_tokens > 0);
    }

    // 2. A running generation can be cancelled cooperatively. The model must
    //    stay loaded and Ready afterwards.
    let long = greedy(512);
    let worker_backend = backend.clone();
    let worker_messages = messages.clone();
    let worker_params = long.clone();
    let worker =
        std::thread::spawn(move || worker_backend.generate_chat(&worker_messages, &worker_params));

    wait_until_generating(&backend);
    backend.cancel_current_generation();
    let cancelled = worker.join().expect("cancellation worker must not panic");
    assert!(
        matches!(cancelled, Err(ZoeError::Cancelled(_))),
        "expected ZoeError::Cancelled, got {cancelled:?}"
    );
    assert!(!backend.is_generating());
    assert!(
        backend.is_model_loaded(),
        "cancellation must not unload the model"
    );
    assert_eq!(backend.current_status(), BackendStatus::Ready);

    // 3. The backend still serves requests after a cancellation.
    let after = backend
        .generate_chat(&messages, &short)
        .expect("generation after cancellation");
    assert!(!after.text.trim().is_empty());

    // 4. Unload cancels an in-flight generation instead of waiting for the
    //    full completion, then releases the model.
    let worker_backend = backend.clone();
    let worker_messages = messages.clone();
    let worker_params = long.clone();
    let worker =
        std::thread::spawn(move || worker_backend.generate_chat(&worker_messages, &worker_params));
    wait_until_generating(&backend);
    backend.unload().expect("unload during generation");
    let cancelled = worker.join().expect("unload worker must not panic");
    assert!(
        matches!(cancelled, Err(ZoeError::Cancelled(_))),
        "expected cancellation from unload, got {cancelled:?}"
    );
    assert_eq!(backend.current_status(), BackendStatus::Unloaded);
    assert!(!backend.is_model_loaded());
    assert!(backend.loaded_model_metrics().is_none());
}

fn wait_until_generating(backend: &BackendLifecycle) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while !backend.is_generating() {
        assert!(
            Instant::now() < deadline,
            "generation did not publish its cancellation token within 15 s"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Fast, model-free check that a request cancelled before it reaches the
/// backend is rejected as `Cancelled` rather than being executed.
#[test]
fn test_p3_02_pre_cancelled_request_is_rejected() {
    let backend = BackendLifecycle::unavailable("test backend");
    let cancel = Arc::new(AtomicI32::new(1));
    let result = backend.generate_chat_cancelable(&[], &greedy(8), cancel);
    assert!(
        matches!(result, Err(ZoeError::Cancelled(_))),
        "pre-cancelled request must return Cancelled, got {result:?}"
    );
    assert!(!backend.is_generating());
}

/// Regenerate the real model's execution map with the corrected GGUF dtype
/// sizes, then validate it end to end.
///
/// The previously persisted map was compiled with K-quant block sizes that
/// were 2-48 bytes too small. Native inference was unaffected because
/// llama.cpp uses the GGUF's own offsets, but the map's shard bound and
/// residency accounting were wrong. This test proves the corrected compiler
/// produces a map whose final tensor ends exactly at the GGUF data boundary.
#[test]
#[ignore = "re-imports the real 491 MB GGUF and rewrites its execution map"]
fn test_p3_04_reimport_real_model_regenerates_correct_map() {
    let gguf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen25-0.5b")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    assert!(gguf.is_file(), "missing model file {}", gguf.display());

    let descriptor = ModelImporter::import_file_with_policy(
        &gguf,
        266_460_979,
        &ModelImportPolicy::test_stage_1b(),
    )
    .expect("re-import of the real model must succeed");
    assert_eq!(descriptor.parameter_count, 630_167_424);

    let map_path = descriptor
        .execution_map_path
        .clone()
        .expect("import must persist an execution map");
    let map = ExecutionMapPersistence::load_from_file(&map_path).expect("load regenerated map");
    ExecutionMapValidator::validate(&map).expect("regenerated map must validate");
    ExecutionMapValidator::validate_required_tensors(&map)
        .expect("regenerated map must contain required tensors");

    // 491,400,032 file bytes = 5,947,744 data offset + 485,452,288 tensor bytes.
    assert_eq!(map.data_offset, 5_947_744);
    assert_eq!(map.storage_shards[0].size_bytes, 485_452_288);
    assert_eq!(map.total_weight_bytes, 485_452_288);
    let max_end = map
        .tensors
        .iter()
        .map(|tensor| tensor.offset.saturating_add(tensor.size_bytes))
        .max()
        .unwrap_or(0);
    assert_eq!(max_end, 485_452_288);
    assert_eq!(
        map.data_offset + map.storage_shards[0].size_bytes,
        std::fs::metadata(&gguf).expect("stat model").len(),
        "data offset + tensor bytes must equal the GGUF file size"
    );
    eprintln!(
        "regenerated map: tensors={} weight_bytes={} data_offset={} max_end={} path={}",
        map.tensors.len(),
        map.total_weight_bytes,
        map.data_offset,
        max_end,
        map_path
    );
}

/// P3-03: stream every weight byte of the real GGUF through ZOE's own
/// residency cache and buffer pool, then prove the bytes are identical to a
/// direct file read.
///
/// This validates ZOE's residency/streaming components against real data:
/// group coverage, LRU eviction, budget enforcement, chunked reads, and byte
/// integrity. It does **not** claim that the native llama.cpp backend uses
/// this path; that backend maps the complete GGUF with `use_mmap=true` and
/// lets the OS page it. The two paths are documented separately on the Phase 3
/// board.
#[test]
#[ignore = "streams the real 485 MB GGUF twice through ZOE's residency cache"]
fn test_p3_03_real_gguf_streaming_residency_and_integrity() {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
        for &byte in bytes {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    let map = load_test_map();
    let gguf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("qwen25-0.5b")
        .join("qwen2.5-0.5b-instruct-q4_k_m.gguf");
    let file_size = std::fs::metadata(&gguf).expect("stat real model").len();
    assert_eq!(file_size, 491_400_032);
    assert_eq!(map.data_offset, 5_947_744);
    assert_eq!(
        map.data_offset
            .checked_add(map.storage_shards[0].size_bytes)
            .expect("data offset + shard size"),
        file_size,
        "the map must describe the whole GGUF file"
    );

    let source = MultiShardModelSource::open(&[&gguf]).expect("open real GGUF shard");
    assert_eq!(source.shard_count(), 1);
    let source_info = source.source_info(SourceFileId(0)).expect("shard 0 info");
    assert_eq!(source_info.total_len, file_size);

    // 1. Structural coverage: every execution group appears in exactly one
    //    residency group, and each residency group's byte count is the sum of
    //    its execution groups.
    let mut covered = HashSet::new();
    let mut total_group_bytes = 0u64;
    for residency in &map.residency_groups {
        let mut declared = 0u64;
        for &index in &residency.execution_group_indices {
            assert!(
                covered.insert(index),
                "execution group {index} appears in more than one residency group"
            );
            let group = map
                .execution_groups
                .get(index)
                .unwrap_or_else(|| panic!("missing execution group {index}"));
            declared = declared
                .checked_add(group.total_weight_bytes)
                .expect("residency group byte sum");
        }
        assert_eq!(
            declared, residency.peak_memory_bytes,
            "residency group {} byte accounting",
            residency.residency_index
        );
        total_group_bytes = total_group_bytes
            .checked_add(declared)
            .expect("total group bytes");
    }
    assert_eq!(covered.len(), map.execution_groups.len());
    assert_eq!(total_group_bytes, map.total_weight_bytes);

    let tensors_by_name: HashMap<&str, &TensorRecord> = map
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let max_residency_bytes = map
        .residency_groups
        .iter()
        .map(|group| group.peak_memory_bytes)
        .max()
        .expect("map must have residency groups");
    let mut pool = BoundedBufferPool::new(max_residency_bytes as usize);
    let mut cache = WeightResidencyCache::new(map.working_set_limit_bytes);
    let read_options = ReadOptions {
        chunk_bytes: 1024 * 1024,
        ..ReadOptions::default()
    };
    let cancellation = CancellationToken::new();
    let mut first_pass: Vec<(usize, u64, u64)> = Vec::new();
    let mut total_streamed = 0u64;

    // 2. First pass: read each residency group through the model source into
    //    a pooled buffer, admit it to the cache, and record its checksum.
    for residency in &map.residency_groups {
        let group_bytes = residency.peak_memory_bytes;
        for (evicted_index, buffer) in cache
            .make_room(residency.residency_index, group_bytes)
            .expect("make room for residency group")
        {
            assert!(
                !cache.is_resident(evicted_index),
                "evicted group {evicted_index} is still resident"
            );
            pool.release_buffer(buffer.len());
        }

        let mut buffer = pool
            .allocate_buffer(group_bytes as usize)
            .expect("allocate residency buffer");
        let mut offset = 0u64;
        let mut hash = FNV_OFFSET_BASIS;
        for &group_index in &residency.execution_group_indices {
            let group = &map.execution_groups[group_index];
            for name in &group.tensor_names {
                let tensor = tensors_by_name
                    .get(name.as_str())
                    .unwrap_or_else(|| panic!("missing tensor record {name}"));
                let end = offset
                    .checked_add(tensor.size_bytes)
                    .expect("tensor offset within residency buffer");
                let slice = buffer
                    .get_mut(offset as usize..end as usize)
                    .unwrap_or_else(|| panic!("tensor {name} exceeds residency buffer"));
                let location = TensorStorageLocation {
                    source_id: SourceFileId(tensor.storage_shard_index as u64),
                    file_offset: map
                        .data_offset
                        .checked_add(tensor.offset)
                        .expect("absolute tensor file offset"),
                    byte_len: tensor.size_bytes,
                };
                source
                    .read_tensor_range_with_options(
                        &location,
                        0,
                        slice,
                        &read_options,
                        &cancellation,
                    )
                    .unwrap_or_else(|error| panic!("read tensor {name}: {error}"));
                hash = fnv1a(hash, slice);
                offset = end;
            }
        }
        assert_eq!(offset, group_bytes, "residency group byte coverage");
        total_streamed = total_streamed
            .checked_add(group_bytes)
            .expect("total streamed bytes");
        first_pass.push((residency.residency_index, group_bytes, hash));
        cache
            .insert(residency.residency_index, group_bytes, buffer)
            .expect("admit residency group");
        assert!(
            cache.allocated_bytes().as_bytes() <= cache.budget_bytes(),
            "cache exceeded its budget"
        );
    }

    assert_eq!(total_streamed, map.total_weight_bytes);
    assert_eq!(total_streamed, 485_452_288);
    assert_eq!(cache.admissions_total(), first_pass.len() as u64);
    assert!(
        cache.evictions_total() >= 1,
        "the budget must force at least one eviction for this model"
    );
    assert!(cache.peak_bytes().as_bytes() <= cache.budget_bytes());
    eprintln!(
        "streamed {} bytes through {} residency groups; peak={} budget={} evictions={}",
        total_streamed,
        first_pass.len(),
        cache.peak_bytes().as_bytes(),
        cache.budget_bytes(),
        cache.evictions_total()
    );

    // 3. Second pass: read the same ranges directly from the file with a
    //    different chunk size. Matching checksums prove the chunked model
    //    source returned the exact GGUF bytes.
    let mut file = File::open(&gguf).expect("open GGUF for direct verification");
    let mut chunk = vec![0u8; 128 * 1024];
    for (residency_index, group_bytes, expected_hash) in &first_pass {
        let residency = map
            .residency_groups
            .iter()
            .find(|group| group.residency_index == *residency_index)
            .expect("residency group lookup");
        let mut hash = FNV_OFFSET_BASIS;
        let mut read_bytes = 0u64;
        for &group_index in &residency.execution_group_indices {
            for name in &map.execution_groups[group_index].tensor_names {
                let tensor = tensors_by_name
                    .get(name.as_str())
                    .unwrap_or_else(|| panic!("missing tensor record {name}"));
                file.seek(SeekFrom::Start(map.data_offset + tensor.offset))
                    .unwrap_or_else(|error| panic!("seek tensor {name}: {error}"));
                let mut remaining = tensor.size_bytes as usize;
                while remaining > 0 {
                    let take = remaining.min(chunk.len());
                    file.read_exact(&mut chunk[..take])
                        .unwrap_or_else(|error| panic!("direct read tensor {name}: {error}"));
                    hash = fnv1a(hash, &chunk[..take]);
                    remaining -= take;
                }
                read_bytes = read_bytes
                    .checked_add(tensor.size_bytes)
                    .expect("direct read byte count");
            }
        }
        assert_eq!(read_bytes, *group_bytes);
        assert_eq!(
            hash, *expected_hash,
            "residency group {residency_index} bytes differ from a direct file read"
        );
    }

    // 4. Draining returns every buffer and resets the accounting.
    for (_, buffer) in cache.drain() {
        pool.release_buffer(buffer.len());
    }
    assert_eq!(cache.allocated_bytes().as_bytes(), 0);
    assert_eq!(cache.resident_count(), 0);
    assert_eq!(pool.allocated_bytes().as_bytes(), 0);
}
