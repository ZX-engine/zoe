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

#[test]
fn test_t03_collect_system_memory() {
    let s = zoe::memory::collect_system_memory().expect("collect system");
    assert!(s.total_physical > 0);
    assert!(s.available_physical <= s.total_physical);
    // commit telemetry should be valid on this machine
    assert!(s.commit_telemetry_valid);
    assert!(s.system_commit_limit_bytes > 0);
    assert!(s.system_commit_available_bytes <= s.system_commit_limit_bytes);
}

#[test]
fn test_t03_collect_process_memory() {
    let p = zoe::memory::collect_process_memory().expect("collect process");
    // private usage > 0
    assert!(p.private_usage > 0);
}

#[test]
fn test_t03_runtime_budget_formula() {
    use zoe::memory::{
        calculate_runtime_budget, MemoryPolicy, ProcessMemorySnapshot, SystemMemorySnapshot,
    };
    let sys = SystemMemorySnapshot {
        total_physical: 6 * 1024 * 1024 * 1024,
        available_physical: 2 * 1024 * 1024 * 1024,
        system_commit_limit_bytes: 8 * 1024 * 1024 * 1024,
        system_commit_total_bytes: 5 * 1024 * 1024 * 1024,
        system_commit_available_bytes: 3 * 1024 * 1024 * 1024,
        page_size_bytes: 4096,
        commit_telemetry_valid: true,
        memory_load_percent: 50,
    };
    let proc = ProcessMemorySnapshot {
        working_set: 100 * 1024 * 1024,
        private_usage: 200 * 1024 * 1024,
        page_fault_count: 0,
        read_bytes: 0,
        write_bytes: 0,
    };
    let policy = MemoryPolicy::from_total_physical(sys.total_physical);
    let b = calculate_runtime_budget(&sys, &proc, &policy).expect("budget");
    assert!(b.total_growth_budget_bytes > 0);
    assert!(b.commit_protection_available);
    // sum of shares <= total (approx, due to truncation)
    let sum = b.weight_budget_bytes
        + b.prefetch_budget_bytes
        + b.kv_budget_bytes
        + b.scratch_budget_bytes;
    assert!(sum <= b.total_growth_budget_bytes + 4);
}

#[test]
fn test_t03_pressure_hysteresis() {
    use zoe::memory::{
        MemoryPolicy, MemoryPressure, MemoryPressureTracker, ProcessMemorySnapshot,
        SystemMemorySnapshot,
    };
    let policy = MemoryPolicy::from_total_physical(6 * 1024 * 1024 * 1024);
    let mut tracker = MemoryPressureTracker::new(policy.clone());
    // high pressure sample
    let sys_low = SystemMemorySnapshot {
        total_physical: 6 * 1024 * 1024 * 1024,
        available_physical: (6 * 1024 * 1024 * 1024) / 100, // ~1%
        system_commit_limit_bytes: 8 * 1024 * 1024 * 1024,
        system_commit_total_bytes: 7 * 1024 * 1024 * 1024,
        system_commit_available_bytes: (8 * 1024 * 1024 * 1024) / 100,
        page_size_bytes: 4096,
        commit_telemetry_valid: true,
        memory_load_percent: 99,
    };
    let proc = ProcessMemorySnapshot {
        working_set: 0,
        private_usage: 0,
        page_fault_count: 0,
        read_bytes: 0,
        write_bytes: 0,
    };
    let p = tracker.update(&sys_low, &proc, &policy);
    assert_eq!(p, MemoryPressure::Critical);
}

#[test]
fn test_t04_weight_source_read_and_bounds() {
    use std::io::Write;
    let dir = std::env::temp_dir();
    let path = dir.join("zoe_t04_test.bin");
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(&[1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    drop(f);
    use zoe::streaming::{
        CancellationToken, FileWeightSource, ReadOptions, SourceFileId, WeightSource,
    };
    let src = FileWeightSource::open(SourceFileId(1), &path).unwrap();
    assert_eq!(src.total_len(), 8);
    let mut buf = [0u8; 4];
    src.read_exact_at(2, &mut buf).unwrap();
    assert_eq!(buf, [3, 4, 5, 6]);
    // bounds
    let mut buf2 = [0u8; 4];
    assert!(src.read_exact_at(6, &mut buf2).is_err());
    // cancellation
    let ct = CancellationToken::new();
    ct.cancel();
    let mut buf3 = [0u8; 2];
    assert!(src
        .read_exact_at_with_options(0, &mut buf3, &ReadOptions::default(), &ct)
        .is_err());
    let _ = std::fs::remove_file(&path);
}
