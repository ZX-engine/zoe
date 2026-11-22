mod common;

use common::build_synthetic_gguf_bytes;
use std::io::Cursor;
use zoe::architecture::{ArchitectureAdapter, Qwen2Adapter, TensorRole};
use zoe::core::types::ModelId;
use zoe::core::ZoeError;
use zoe::formats::gguf::GgufReader;
use zoe::hardware::HardwareSnapshot;
use zoe::inference::{BackendStatus, InferenceBackend, UnavailableBackend};
use zoe::kv_cache::{KvCacheBudgetCalculator, KvCacheConfig};
use zoe::mapping::{ExecutionMapCompiler, ExecutionMapValidator};
use zoe::memory::{MemoryPressureLevel, MemoryPressureMonitor};
use zoe::streaming::{BoundedBufferPool, StreamStep, StreamingPlanner};

#[test]
fn test_gguf_synthetic_reader() {
    let bytes = build_synthetic_gguf_bytes();
    let cursor = Cursor::new(bytes);
    let mut reader = GgufReader::new(cursor);

    let summary = reader
        .inspect_summary()
        .expect("Failed to read GGUF summary");

    assert_eq!(summary.header.version, 3);
    assert_eq!(summary.header.tensor_count, 2);
    assert_eq!(summary.architecture.architecture, "qwen2");
    assert_eq!(summary.architecture.block_count, Some(2));
    assert_eq!(summary.architecture.context_length, Some(4096));

    assert_eq!(summary.tensors.len(), 2);
    assert_eq!(summary.tensors[0].name, "token_embd.weight");
    assert_eq!(summary.tensors[0].num_elements, 1024 * 512);
    assert_eq!(summary.tensors[0].size_bytes, 1024 * 512 * 2);

    assert_eq!(summary.tensors[1].name, "blk.0.attn_q.weight");
    assert_eq!(summary.tensors[1].num_elements, 512 * 512);
}

#[test]
fn test_qwen2_architecture_adapter() {
    let adapter = Qwen2Adapter;
    assert_eq!(adapter.architecture_name(), "qwen2");

    assert_eq!(
        adapter.identify_tensor_role("token_embd.weight"),
        TensorRole::TokenEmbedding
    );
    assert_eq!(
        adapter.identify_tensor_role("output.weight"),
        TensorRole::OutputHead
    );
    assert_eq!(
        adapter.identify_tensor_role("blk.0.attn_q.weight"),
        TensorRole::AttentionQ
    );
    assert_eq!(
        adapter.identify_tensor_role("blk.0.ffn_down.weight"),
        TensorRole::FfnDown
    );

    assert_eq!(adapter.extract_layer_index("blk.7.attn_q.weight"), Some(7));
    assert_eq!(adapter.extract_layer_index("token_embd.weight"), None);
}

#[test]
fn test_execution_map_compiler_and_validation() {
    let bytes = build_synthetic_gguf_bytes();
    let cursor = Cursor::new(bytes);
    let mut reader = GgufReader::new(cursor);
    let summary = reader.inspect_summary().unwrap();

    let adapter = Qwen2Adapter;
    let working_set_limit = 10 * 1024 * 1024; // 10 MB limit (plenty for test model)

    let map = ExecutionMapCompiler::compile(
        ModelId::from("qwen2-test"),
        "fake_path.gguf",
        &summary,
        &adapter,
        working_set_limit,
    )
    .expect("Failed to compile execution map");

    // Validate map
    ExecutionMapValidator::validate(&map).expect("Map validation failed");

    assert_eq!(map.architecture, "qwen2");
    assert!(!map.execution_groups.is_empty());

    // Verify dependencies: group 1 must depend on group 0
    if map.execution_groups.len() > 1 {
        assert_eq!(map.execution_groups[1].dependencies, vec![0]);
    }
}

#[test]
fn test_execution_map_budget_exceeded() {
    let bytes = build_synthetic_gguf_bytes();
    let cursor = Cursor::new(bytes);
    let mut reader = GgufReader::new(cursor);
    let summary = reader.inspect_summary().unwrap();

    let adapter = Qwen2Adapter;
    // Set artificially tiny working set limit: 100 bytes (lower than group size)
    let tiny_limit = 100;

    let result = ExecutionMapCompiler::compile(
        ModelId::from("qwen2-test"),
        "fake_path.gguf",
        &summary,
        &adapter,
        tiny_limit,
    );

    match result {
        Err(ZoeError::MemoryBudgetExceeded { required, limit }) => {
            assert_eq!(limit, tiny_limit);
            assert!(required > tiny_limit);
        }
        other => panic!("Expected MemoryBudgetExceeded, got {:?}", other),
    }
}

#[test]
fn test_kv_cache_budget_calculator() {
    let config = KvCacheConfig {
        max_context_length: 2048,
        n_layers: 28,
        n_heads_kv: 4,
        head_dimension: 128,
        element_size_bytes: 2, // F16
    };

    // 2 * 28 * 4 * 128 * 2 = 57,344 bytes per token
    let bpt = KvCacheBudgetCalculator::bytes_per_token(&config);
    assert_eq!(bpt, 57_344);

    let total = KvCacheBudgetCalculator::total_bytes_for_context(&config, 2048);
    assert_eq!(total, 57_344 * 2048); // ~117.4 MB

    let analysis = KvCacheBudgetCalculator::analyze(&config, 128 * 1024 * 1024);
    assert!(analysis.fits_within_budget);
    assert!(analysis.max_supportable_context_tokens >= 2048);
}

#[test]
fn test_memory_pressure_monitor() {
    let monitor = MemoryPressureMonitor::new(80, 90);

    assert_eq!(monitor.evaluate(Some(50)), MemoryPressureLevel::Normal);
    assert_eq!(monitor.evaluate(Some(85)), MemoryPressureLevel::Moderate);
    assert_eq!(monitor.evaluate(Some(95)), MemoryPressureLevel::Critical);
    assert_eq!(monitor.evaluate(None), MemoryPressureLevel::Unknown);
}

#[test]
fn test_bounded_buffer_pool() {
    let mut pool = BoundedBufferPool::new(1024);

    let buf1 = pool
        .allocate_buffer(512)
        .expect("Should allocate 512 bytes");
    assert_eq!(buf1.len(), 512);
    assert_eq!(pool.allocated_bytes().as_bytes(), 512);

    // Attempting to allocate 600 bytes should fail (512 + 600 > 1024)
    assert!(pool.allocate_buffer(600).is_err());

    // Release 512 bytes
    pool.release_buffer(512);
    assert_eq!(pool.allocated_bytes().as_bytes(), 0);

    // Now 600 bytes should succeed
    let buf2 = pool
        .allocate_buffer(600)
        .expect("Should allocate 600 bytes");
    assert_eq!(buf2.len(), 600);
}

#[test]
fn test_streaming_planner_steps() {
    let bytes = build_synthetic_gguf_bytes();
    let cursor = Cursor::new(bytes);
    let mut reader = GgufReader::new(cursor);
    let summary = reader.inspect_summary().unwrap();

    let adapter = Qwen2Adapter;
    let map = ExecutionMapCompiler::compile(
        ModelId::from("qwen2-test"),
        "fake_path.gguf",
        &summary,
        &adapter,
        10 * 1024 * 1024,
    )
    .unwrap();

    let steps = StreamingPlanner::plan_forward_pass(&map);
    assert!(!steps.is_empty());

    // Must start with prefetching next or loading group 0
    let has_load_0 = steps.iter().any(|s| matches!(s, StreamStep::LoadGroup(0)));
    let has_exec_0 = steps
        .iter()
        .any(|s| matches!(s, StreamStep::ExecuteGroup(0)));
    assert!(has_load_0);
    assert!(has_exec_0);
}

#[test]
fn test_unavailable_inference_backend() {
    let mut backend = UnavailableBackend::default();
    assert_eq!(backend.name(), "unavailable_backend");

    match backend.status() {
        BackendStatus::Unavailable(reason) => {
            assert!(reason.contains("Phase 1"));
        }
        other => panic!("Expected BackendStatus::Unavailable, got {:?}", other),
    }

    // Forward step must return error, never dummy tokens
    let step_res = backend.forward_step(123);
    assert!(step_res.is_err());
    match step_res.unwrap_err() {
        ZoeError::InferenceUnavailable(msg) => {
            assert!(msg.contains("Cannot execute forward step"));
        }
        other => panic!("Expected ZoeError::InferenceUnavailable, got {:?}", other),
    }
}

#[test]
fn test_hardware_snapshot() {
    let snap = HardwareSnapshot::capture_live();

    // Verify CPU detection
    assert!(snap.cpu.logical_cores >= 1);
    // Instruction flag detection runs without crashing
    let _ = snap.cpu.has_avx;

    // Verify Memory detection - either valid bytes or None, never negative or fabricated
    if let Some(total) = snap.memory.total_physical_bytes {
        assert!(total > 0);
    }

    // Displays without crashing
    let _ = snap.memory.display_total();
    let _ = snap.memory.display_available();
    let _ = snap.storage.display_total();
}
