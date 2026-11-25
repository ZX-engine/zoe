mod common;

use common::build_synthetic_gguf_bytes;
use std::io::Cursor;
use zoe::architecture::{ArchitectureAdapter, Qwen2Adapter, TensorRole};
use zoe::core::types::ModelId;
use zoe::core::ZoeError;
use zoe::formats::gguf::{GgufDType, GgufReader};
use zoe::hardware::HardwareSnapshot;
use zoe::inference::{BackendStatus, InferenceBackend, UnavailableBackend};
use zoe::kv_cache::{KvCacheBudgetCalculator, KvCacheConfig};
use zoe::mapping::{ExecutionMapCompiler, ExecutionMapValidator, ModelExecutionMap, TensorRecord};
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

fn synthetic_tensor(name: &str, role: TensorRole, layer: Option<usize>) -> TensorRecord {
    TensorRecord {
        name: name.into(),
        role,
        layer_index: layer,
        dimensions: vec![8, 8],
        dtype: GgufDType::F16,
        offset: 0,
        size_bytes: 128,
        storage_shard_index: 0,
        is_tied_weight: false,
        tied_to_tensor: None,
    }
}

fn minimal_complete_map(base: &ModelExecutionMap) -> ModelExecutionMap {
    let mut map = base.clone();
    map.tensors = vec![
        synthetic_tensor("token_embd.weight", TensorRole::TokenEmbedding, None),
        synthetic_tensor("output_norm.weight", TensorRole::FinalNorm, None),
        synthetic_tensor("blk.0.attn_q.weight", TensorRole::AttentionQ, Some(0)),
        synthetic_tensor(
            "blk.0.attn_output.weight",
            TensorRole::AttentionOutput,
            Some(0),
        ),
        synthetic_tensor("blk.0.ffn_down.weight", TensorRole::FfnDown, Some(0)),
    ];
    map
}

#[test]
fn test_t05_multi_shard_model_source() {
    use std::io::Write;
    use zoe::streaming::{
        CancellationToken, ModelSource, MultiShardModelSource, ReadOptions, SourceFileId,
        TensorStorageLocation,
    };

    let dir = std::env::temp_dir();
    let shard_a = dir.join("zoe_t05_shard_a.bin");
    let shard_b = dir.join("zoe_t05_shard_b.bin");
    let mut file_a = std::fs::File::create(&shard_a).unwrap();
    file_a.write_all(&[1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    drop(file_a);
    let mut file_b = std::fs::File::create(&shard_b).unwrap();
    file_b
        .write_all(&[11u8, 12, 13, 14, 15, 16, 17, 18])
        .unwrap();
    drop(file_b);

    let source = MultiShardModelSource::open(&[&shard_a, &shard_b]).unwrap();
    assert_eq!(source.shard_count(), 2);
    assert_eq!(source.source_info(SourceFileId(1)).unwrap().total_len, 8);

    let location = TensorStorageLocation {
        source_id: SourceFileId(1),
        file_offset: 2,
        byte_len: 4,
    };
    let mut buffer = [0u8; 3];
    source.read_tensor_range(&location, 1, &mut buffer).unwrap();
    assert_eq!(buffer, [14, 15, 16]);

    // Reading past the declared tensor length must fail even though the shard
    // file itself has bytes there.
    let mut too_far = [0u8; 2];
    assert!(source
        .read_tensor_range(&location, 3, &mut too_far)
        .is_err());

    // Unknown shard id is rejected.
    assert!(source.source_info(SourceFileId(9)).is_err());

    // Cancellation is honored by the underlying shard read.
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let mut cancelled = [0u8; 2];
    assert!(source
        .read_tensor_range_with_options(
            &location,
            0,
            &mut cancelled,
            &ReadOptions::default(),
            &cancellation
        )
        .is_err());

    let _ = std::fs::remove_file(&shard_a);
    let _ = std::fs::remove_file(&shard_b);
}

#[test]
fn test_t06_required_tensor_validation() {
    let bytes = build_synthetic_gguf_bytes();
    let cursor = Cursor::new(bytes);
    let mut reader = GgufReader::new(cursor);
    let summary = reader.inspect_summary().unwrap();
    let map = ExecutionMapCompiler::compile(
        ModelId::from("qwen2-test"),
        "fake_path.gguf",
        &summary,
        &Qwen2Adapter,
        10 * 1024 * 1024,
    )
    .unwrap();

    // The fixture has an embedding and one attention projection only; it is
    // not a runnable transformer.
    let error = ExecutionMapValidator::validate_required_tensors(&map)
        .expect_err("incomplete fixture must be rejected");
    assert!(error.to_string().contains("final normalization"));

    let complete = minimal_complete_map(&map);
    ExecutionMapValidator::validate_required_tensors(&complete)
        .expect("complete inventory must validate");

    let mut missing_ffn = complete.clone();
    missing_ffn
        .tensors
        .retain(|tensor| tensor.role != TensorRole::FfnDown);
    let error = ExecutionMapValidator::validate_required_tensors(&missing_ffn)
        .expect_err("missing feed-forward tensor must be rejected");
    assert!(error.to_string().contains("feed-forward"));

    let mut gap = complete;
    gap.tensors.push(synthetic_tensor(
        "blk.2.attn_q.weight",
        TensorRole::AttentionQ,
        Some(2),
    ));
    let error = ExecutionMapValidator::validate_required_tensors(&gap)
        .expect_err("non-contiguous layers must be rejected");
    assert!(error.to_string().contains("not contiguous"));
}

/// P3-04: duplicate tensor names must be rejected before the native backend
/// sees the map. Two records with the same name would make tensor lookup
/// ambiguous and could silently shadow a real weight.
#[test]
fn test_p3_04_duplicate_tensor_names_rejected() {
    let map = compiled_test_map();
    let complete = minimal_complete_map(&map);
    ExecutionMapValidator::validate(&complete).expect("baseline complete map must validate");

    let mut duplicate = complete;
    let mut copy = duplicate.tensors[0].clone();
    copy.offset = duplicate.storage_shards[0].size_bytes / 2;
    copy.size_bytes = 1;
    duplicate.tensors.push(copy);

    let error = ExecutionMapValidator::validate(&duplicate)
        .expect_err("duplicate tensor names must be rejected");
    assert!(
        error.to_string().contains("duplicate tensor name"),
        "unexpected error: {error}"
    );
}

/// P3-04: a tensor whose byte range runs past its declared shard must be
/// rejected. This is the check that prevents a corrupt map from causing an
/// out-of-bounds read in the weight source.
#[test]
fn test_p3_04_tensor_shard_bounds_rejected() {
    let map = compiled_test_map();
    let complete = minimal_complete_map(&map);
    let shard_size = complete.storage_shards[0].size_bytes;

    let mut out_of_bounds = complete.clone();
    out_of_bounds.tensors[0].offset = shard_size;
    out_of_bounds.tensors[0].size_bytes = 1;
    let error = ExecutionMapValidator::validate(&out_of_bounds)
        .expect_err("tensor past shard end must be rejected");
    assert!(
        error.to_string().contains("exceeds storage shard"),
        "unexpected error: {error}"
    );

    let mut missing_shard = complete;
    missing_shard.tensors[0].storage_shard_index = 7;
    let error = ExecutionMapValidator::validate(&missing_shard)
        .expect_err("missing shard reference must be rejected");
    assert!(
        error.to_string().contains("missing storage shard"),
        "unexpected error: {error}"
    );
}

/// P3-04: an execution map with no storage shards or no tensors is not a
/// runnable model and must fail closed.
#[test]
fn test_p3_04_empty_inventory_rejected() {
    let map = compiled_test_map();
    let complete = minimal_complete_map(&map);

    let mut no_shards = complete.clone();
    no_shards.storage_shards.clear();
    let error = ExecutionMapValidator::validate(&no_shards)
        .expect_err("map without storage shards must be rejected");
    assert!(error.to_string().contains("no storage shards"));

    let mut no_tensors = complete;
    no_tensors.tensors.clear();
    let error = ExecutionMapValidator::validate(&no_tensors)
        .expect_err("map without tensors must be rejected");
    assert!(error.to_string().contains("no tensors"));
}

/// P3-04: the K-quant block sizes must match llama.cpp's C structs exactly.
///
/// An undercount here makes the execution map claim fewer bytes than the GGUF
/// actually stores. Native inference still works because llama.cpp uses its own
/// offsets, but ZOE's budget, shard bounds, and residency accounting become
/// wrong. The real Qwen2.5-0.5B map exposed this: every Q6_K tensor was 2 bytes
/// per 256-element block short.
#[test]
fn test_p3_04_k_quant_block_sizes() {
    use zoe::formats::gguf::GgufDType;

    let expected = [
        (GgufDType::Q2_K, 84u64),
        (GgufDType::Q3_K, 110),
        (GgufDType::Q4_K, 144),
        (GgufDType::Q5_K, 176),
        (GgufDType::Q6_K, 210),
        (GgufDType::Q8_K, 292),
    ];
    for (dtype, block_bytes) in expected {
        assert_eq!(
            dtype.block_traits(),
            (256, block_bytes as usize),
            "{dtype} block traits"
        );
        assert_eq!(
            dtype.calculate_size_bytes(256),
            block_bytes,
            "{dtype} single block"
        );
        assert_eq!(
            dtype.calculate_size_bytes(512),
            block_bytes * 2,
            "{dtype} two blocks"
        );
    }

    // Real Qwen2.5-0.5B FFN down projection: 4864 * 896 = 4,358,144 elements.
    assert_eq!(4_358_144 / 256, 17_024);
    assert_eq!(GgufDType::Q6_K.calculate_size_bytes(4_358_144), 3_575_040);
}

fn compiled_test_map() -> ModelExecutionMap {
    let bytes = build_synthetic_gguf_bytes();
    let cursor = Cursor::new(bytes);
    let mut reader = GgufReader::new(cursor);
    let summary = reader.inspect_summary().unwrap();
    ExecutionMapCompiler::compile(
        ModelId::from("qwen2-test"),
        "fake_path.gguf",
        &summary,
        &Qwen2Adapter,
        10 * 1024 * 1024,
    )
    .expect("synthetic map must compile")
}

#[test]
fn test_t07_residency_eviction_respects_budget() {
    use std::collections::HashMap;
    use zoe::memory::ResidencyTracker;

    let mut tracker = ResidencyTracker::new();
    tracker.mark_resident(0, 100);
    tracker.mark_resident(1, 200);
    tracker.mark_resident(2, 300);
    assert_eq!(tracker.allocated_bytes().as_bytes(), 600);
    assert_eq!(tracker.peak_bytes().as_bytes(), 600);
    assert_eq!(tracker.resident_count(), 3);

    let sizes: HashMap<usize, u64> = [(0, 100), (1, 200), (2, 300)].into_iter().collect();
    let evicted = tracker.evict_until_within_budget(350, &sizes);
    assert_eq!(evicted, vec![0, 1]);
    assert_eq!(tracker.allocated_bytes().as_bytes(), 300);
    assert_eq!(tracker.peak_bytes().as_bytes(), 600);
    assert_eq!(tracker.resident_order(), &[2]);

    // Re-admitting an evicted group appends it to the back of the order.
    tracker.mark_resident(0, 100);
    assert_eq!(tracker.resident_order(), &[2, 0]);

    tracker.clear();
    assert_eq!(tracker.allocated_bytes().as_bytes(), 0);
    assert_eq!(tracker.resident_count(), 0);
}

#[test]
fn test_p3_03_weight_residency_cache_evicts_lru_and_accounts_bytes() {
    use zoe::memory::{ResidencyError, WeightResidencyCache};

    let mut cache = WeightResidencyCache::new(1_000);
    assert_eq!(cache.budget_bytes(), 1_000);

    // Two groups fit: no eviction.
    assert!(cache.make_room(0, 400).unwrap().is_empty());
    cache.insert(0, 400, vec![0xA0; 400]).unwrap();
    assert!(cache.make_room(1, 400).unwrap().is_empty());
    cache.insert(1, 400, vec![0xB0; 400]).unwrap();
    assert_eq!(cache.allocated_bytes().as_bytes(), 800);
    assert_eq!(cache.resident_order(), vec![0, 1]);

    // A third group forces the oldest (0) out, and its buffer is returned.
    let evicted = cache.make_room(2, 400).unwrap();
    assert_eq!(evicted.len(), 1);
    assert_eq!(evicted[0].0, 0);
    assert_eq!(evicted[0].1, vec![0xA0; 400]);
    assert!(!cache.is_resident(0));
    cache.insert(2, 400, vec![0xC0; 400]).unwrap();
    assert_eq!(cache.allocated_bytes().as_bytes(), 800);
    assert_eq!(cache.peak_bytes().as_bytes(), 800);
    assert_eq!(cache.resident_order(), vec![1, 2]);
    assert_eq!(cache.get(2).unwrap(), &[0xC0; 400]);
    assert_eq!(cache.evictions_total(), 1);
    assert_eq!(cache.admissions_total(), 3);

    // A declared size that differs from the supplied buffer is rejected
    // without corrupting the accounting.
    let mismatch = cache.insert(3, 10, vec![0u8; 9]).unwrap_err();
    assert!(matches!(
        mismatch,
        ResidencyError::SizeMismatch {
            group_index: 3,
            declared_bytes: 10,
            actual_bytes: 9
        }
    ));
    assert_eq!(cache.allocated_bytes().as_bytes(), 800);
    assert_eq!(cache.rejected_total(), 1);

    // A group larger than the whole budget is rejected before anything is
    // evicted.
    let too_large = cache.make_room(4, 1_001).unwrap_err();
    assert!(matches!(
        too_large,
        ResidencyError::GroupExceedsBudget {
            group_index: 4,
            group_bytes: 1_001,
            budget_bytes: 1_000
        }
    ));
    assert_eq!(cache.resident_count(), 2);
    assert_eq!(cache.rejected_total(), 2);

    // Re-inserting a resident group is rejected, not silently duplicated.
    let duplicate = cache.insert(2, 400, vec![0u8; 400]).unwrap_err();
    assert!(matches!(
        duplicate,
        ResidencyError::AlreadyResident { group_index: 2 }
    ));

    // Draining returns every buffer and zeroes the accounting.
    let mut drained = cache.drain();
    drained.sort_by_key(|(index, _)| *index);
    assert_eq!(drained.len(), 2);
    assert_eq!(drained[0].1, vec![0xB0; 400]);
    assert_eq!(drained[1].1, vec![0xC0; 400]);
    assert_eq!(cache.allocated_bytes().as_bytes(), 0);
    assert_eq!(cache.resident_count(), 0);
}

/// P3-04: the pre-import inventory validator must fail closed on every
/// corruption class that would otherwise produce garbage reads or a bad map.
#[test]
fn test_p3_04_corrupt_gguf_inventory_rejected() {
    use zoe::model::import::validate_inventory;

    let bytes = build_synthetic_gguf_bytes();
    let file_size = bytes.len() as u64;
    let summary = GgufReader::new(Cursor::new(bytes))
        .inspect_summary()
        .expect("synthetic summary");
    validate_inventory(&summary, file_size).expect("synthetic inventory must be valid");

    // 1. Unknown GGML dtype must never reach the map compiler.
    let mut unknown_dtype = summary.clone();
    unknown_dtype.tensors[0].dtype = GgufDType::Unknown(99);
    let error = validate_inventory(&unknown_dtype, file_size).unwrap_err();
    assert!(
        error.to_string().contains("unsupported GGML type"),
        "unexpected error: {error}"
    );

    // 2. Duplicate tensor names make lookup ambiguous.
    let mut duplicate = summary.clone();
    let mut copy = duplicate.tensors[0].clone();
    copy.offset = duplicate.tensors[1].offset + duplicate.tensors[1].size_bytes;
    duplicate.tensors.push(copy);
    let error = validate_inventory(&duplicate, file_size).unwrap_err();
    assert!(
        error.to_string().contains("duplicate tensor name"),
        "unexpected error: {error}"
    );

    // 3. A tensor with no dimensions has no element count.
    let mut no_dimensions = summary.clone();
    no_dimensions.tensors[0].dimensions.clear();
    let error = validate_inventory(&no_dimensions, file_size).unwrap_err();
    assert!(
        error.to_string().contains("no dimensions"),
        "unexpected error: {error}"
    );

    // 4. Overlapping non-tied storage would make two tensors alias.
    let mut overlapping = summary.clone();
    overlapping.tensors[1].offset = overlapping.tensors[0].offset;
    let error = validate_inventory(&overlapping, file_size).unwrap_err();
    assert!(
        error.to_string().contains("overlaps"),
        "unexpected error: {error}"
    );

    // 5. A file truncated inside the last tensor must be rejected.
    let truncated_size = summary.data_offset + summary.total_tensor_bytes - 1;
    let error = validate_inventory(&summary, truncated_size).unwrap_err();
    assert!(
        error.to_string().contains("truncated model"),
        "unexpected error: {error}"
    );

    // 6. A data offset beyond the file is not a model.
    let error = validate_inventory(&summary, summary.data_offset - 1).unwrap_err();
    assert!(
        error.to_string().contains("beyond file size"),
        "unexpected error: {error}"
    );

    // 7. Zero unique parameters must fail the test-stage policy input.
    let mut zero_parameters = summary;
    zero_parameters.unique_parameters = 0;
    let error = validate_inventory(&zero_parameters, file_size).unwrap_err();
    assert!(
        error.to_string().contains("parameter count"),
        "unexpected error: {error}"
    );
}

struct BlockingTestBackend {
    status: BackendStatus,
    metrics: Option<zoe::inference::LoadedModelMetrics>,
    started: std::sync::Arc<std::sync::Mutex<bool>>,
    release: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
}

impl InferenceBackend for BlockingTestBackend {
    fn name(&self) -> &str {
        "blocking_test_backend"
    }

    fn status(&self) -> BackendStatus {
        self.status.clone()
    }

    fn load_model(&mut self, _map: &ModelExecutionMap) -> zoe::core::Result<()> {
        self.status = BackendStatus::Ready;
        self.metrics = Some(zoe::inference::LoadedModelMetrics {
            parameter_count: 42,
            model_size_bytes: 1024,
            state_size_bytes: 7,
            context_length: 2048,
        });
        Ok(())
    }

    fn forward_step(&mut self, _token: u32) -> zoe::core::Result<Vec<f32>> {
        Err(ZoeError::InferenceUnavailable("not implemented".into()))
    }

    fn generate_with_cancel(
        &mut self,
        _prompt: &str,
        _params: &zoe::inference::GenerationParams,
        cancel: &std::sync::atomic::AtomicI32,
    ) -> zoe::core::Result<zoe::inference::GenerationResult> {
        *self
            .started
            .lock()
            .expect("started lock must not be poisoned") = true;
        let (lock, condvar) = &*self.release;
        let mut released = lock.lock().expect("release lock must not be poisoned");
        while !*released {
            let (next, _) = condvar
                .wait_timeout(released, std::time::Duration::from_millis(50))
                .expect("release wait must not be poisoned");
            released = next;
            if cancel.load(std::sync::atomic::Ordering::SeqCst) != 0 {
                return Err(ZoeError::Cancelled("test generation cancelled".into()));
            }
        }
        Ok(zoe::inference::GenerationResult {
            text: "ok".into(),
            prompt_tokens: 1,
            generated_tokens: 1,
            finish_reason: "stop".into(),
        })
    }

    fn loaded_model_metrics(&self) -> Option<zoe::inference::LoadedModelMetrics> {
        self.metrics.clone()
    }

    fn unload(&mut self) -> zoe::core::Result<()> {
        self.status = BackendStatus::Unloaded;
        self.metrics = None;
        Ok(())
    }
}

/// P3-07: the soak harness polls `/api/status` while a request is in flight.
/// Status and loaded-model metrics must never block on the generation mutex.
#[test]
fn test_p3_07_status_stays_responsive_during_generation() {
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};
    use zoe::inference::{BackendLifecycle, ChatMessage, GenerationParams, LoadedModelMetrics};

    let started = Arc::new(Mutex::new(false));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let backend = BlockingTestBackend {
        status: BackendStatus::Unloaded,
        metrics: None,
        started: started.clone(),
        release: release.clone(),
    };
    let lifecycle = Arc::new(BackendLifecycle::with_backend(Box::new(backend)));

    lifecycle
        .load_model(&compiled_test_map())
        .expect("test model must load");
    let metrics: LoadedModelMetrics = lifecycle
        .loaded_model_metrics()
        .expect("metrics must be cached after load");
    assert_eq!(metrics.context_length, 2048);

    let worker = {
        let lifecycle = lifecycle.clone();
        std::thread::spawn(move || {
            lifecycle.generate_chat(
                &[ChatMessage {
                    role: "user".into(),
                    content: "hello".into(),
                }],
                &GenerationParams {
                    max_tokens: 1,
                    ..GenerationParams::default()
                },
            )
        })
    };

    let wait_deadline = Instant::now() + Duration::from_secs(5);
    while !*started.lock().expect("started lock must not be poisoned") {
        assert!(
            Instant::now() < wait_deadline,
            "generation did not start within 5 s"
        );
        std::thread::sleep(Duration::from_millis(10));
    }

    let poll_started = Instant::now();
    let status = lifecycle.current_status();
    let metrics = lifecycle
        .loaded_model_metrics()
        .expect("metrics must stay available during generation");
    let poll_elapsed = poll_started.elapsed();

    assert!(
        poll_elapsed < Duration::from_secs(1),
        "status polling blocked for {poll_elapsed:?} while generating"
    );
    assert_eq!(status, BackendStatus::Busy);
    assert_eq!(metrics.context_length, 2048);

    {
        let (lock, condvar) = &*release;
        *lock.lock().expect("release lock must not be poisoned") = true;
        condvar.notify_all();
    }
    let result = worker.join().expect("generation worker must not panic");
    assert!(result.is_ok(), "generation failed: {result:?}");
    assert_eq!(lifecycle.current_status(), BackendStatus::Ready);

    lifecycle.unload().expect("unload must succeed");
    assert_eq!(lifecycle.current_status(), BackendStatus::Unloaded);
    assert!(lifecycle.loaded_model_metrics().is_none());
    assert!(!lifecycle.is_generating());
}

#[test]
fn test_p3_07_context_override_parsing_and_application() {
    use zoe::app::AppState;
    use zoe::model::ModelRegistry;

    // Unset/blank means "use the model's trained context".
    assert_eq!(AppState::parse_context_override(None).unwrap(), None);
    assert_eq!(AppState::parse_context_override(Some("   ")).unwrap(), None);
    assert_eq!(
        AppState::parse_context_override(Some(" 2048 ")).unwrap(),
        Some(2048)
    );
    assert_eq!(
        AppState::parse_context_override(Some("128")).unwrap(),
        Some(128)
    );
    assert_eq!(
        AppState::parse_context_override(Some("32768")).unwrap(),
        Some(32768)
    );

    // Invalid or out-of-range values must fail closed, never be clamped.
    for bad in ["abc", "0", "127", "32769", "-1", "2048.5"] {
        let error = AppState::parse_context_override(Some(bad))
            .expect_err(&format!("'{bad}' must be rejected"));
        assert!(
            error.to_string().contains("ZOE_CONTEXT_LENGTH"),
            "unexpected error for '{bad}': {error}"
        );
    }

    let state = AppState::new_with_context_override(
        ModelRegistry::new(std::path::PathBuf::from("data").join("test_p307_context.json")),
        "127.0.0.1:0".into(),
        Some(2048),
    );
    let mut map = compiled_test_map();
    state
        .apply_context_override(&mut map)
        .expect("valid override must apply");
    assert_eq!(map.context_length, 2048);

    // Requesting more than the model was trained for is rejected and leaves
    // the map untouched.
    let too_large = AppState::new_with_context_override(
        ModelRegistry::new(std::path::PathBuf::from("data").join("test_p307_context2.json")),
        "127.0.0.1:0".into(),
        Some(32768),
    );
    let mut small_map = compiled_test_map();
    small_map.context_length = 1024;
    let error = too_large
        .apply_context_override(&mut small_map)
        .expect_err("override above the trained context must fail");
    assert!(
        error.to_string().contains("trained context length"),
        "unexpected error: {error}"
    );
    assert_eq!(small_map.context_length, 1024);

    // No override leaves the map unchanged.
    let plain = AppState::new_with_context_override(
        ModelRegistry::new(std::path::PathBuf::from("data").join("test_p307_context3.json")),
        "127.0.0.1:0".into(),
        None,
    );
    let mut unchanged = compiled_test_map();
    unchanged.context_length = 4096;
    plain
        .apply_context_override(&mut unchanged)
        .expect("no override is a no-op");
    assert_eq!(unchanged.context_length, 4096);
}

#[test]
fn test_t03_memory_telemetry_service_publishes_and_notifies() {
    use std::sync::{Arc, Mutex};
    use zoe::memory::{
        MemoryPolicy, MemoryPressure, MemoryTelemetryService, ProcessMemorySnapshot,
        SyntheticMemorySource, SystemMemorySnapshot,
    };

    let critical_system = SystemMemorySnapshot {
        total_physical: 6 * 1024 * 1024 * 1024,
        available_physical: 64 * 1024 * 1024,
        system_commit_limit_bytes: 8 * 1024 * 1024 * 1024,
        system_commit_total_bytes: 7_900 * 1024 * 1024,
        system_commit_available_bytes: 100 * 1024 * 1024,
        page_size_bytes: 4096,
        commit_telemetry_valid: true,
        memory_load_percent: 99,
    };
    let process = ProcessMemorySnapshot {
        working_set: 100 * 1024 * 1024,
        private_usage: 120 * 1024 * 1024,
        page_fault_count: 0,
        read_bytes: 0,
        write_bytes: 0,
    };

    let source = Arc::new(SyntheticMemorySource {
        system: critical_system,
        process,
    });
    let policy = MemoryPolicy::from_total_physical(6 * 1024 * 1024 * 1024);
    let service = MemoryTelemetryService::new(source, policy);

    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    service.subscribe_pressure(Arc::new(move |pressure| {
        sink.lock().unwrap().push(pressure);
    }));

    let snapshot = service.sample().expect("sample");
    assert_eq!(snapshot.pressure, MemoryPressure::Critical);
    assert_eq!(
        service.latest().expect("latest snapshot").pressure,
        MemoryPressure::Critical
    );
    assert_eq!(
        events.lock().unwrap().as_slice(),
        &[MemoryPressure::Critical]
    );

    // A second sample at the same level must not emit a duplicate edge.
    service.sample().expect("second sample");
    assert_eq!(events.lock().unwrap().len(), 1);

    // The published budget is the same one consumers would schedule against.
    let latest = service.latest().unwrap();
    assert_eq!(
        latest.budget.weight_budget_bytes,
        snapshot.budget.weight_budget_bytes
    );
    assert!(latest.sampled_at_epoch_ms >= snapshot.sampled_at_epoch_ms);
}
