use super::descriptor::ModelDescriptor;
use super::fingerprint::ModelFingerprint;
use super::policy::ModelImportPolicy;
use crate::architecture::ArchitectureRegistry;
use crate::core::types::ModelId;
use crate::core::{ByteSize, Result, ZoeError};
use crate::formats::gguf::{GgufDType, GgufFileSummary, GgufReader};
use crate::mapping::{ExecutionMapCompiler, ExecutionMapPersistence, ExecutionMapValidator};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Largest split count accepted by the importer.
///
/// llama.cpp stores the split index and count as 16-bit values. The cap keeps
/// a corrupt header from producing an unbounded list of path probes.
const MAX_SPLIT_SHARDS: u64 = 1024;

pub struct ModelImporter;

struct ShardSet {
    paths: Vec<PathBuf>,
    summaries: Vec<GgufFileSummary>,
    file_sizes: Vec<u64>,
}

impl ModelImporter {
    /// Import with the current test-stage 1B policy applied.
    pub fn import_file<P: AsRef<Path>>(
        path: P,
        working_set_limit_bytes: u64,
    ) -> Result<ModelDescriptor> {
        Self::import_file_with_policy(
            path,
            working_set_limit_bytes,
            &ModelImportPolicy::test_stage_1b(),
        )
    }

    pub fn import_file_with_policy<P: AsRef<Path>>(
        path: P,
        working_set_limit_bytes: u64,
        policy: &ModelImportPolicy,
    ) -> Result<ModelDescriptor> {
        let shard_set = resolve_shard_set(path.as_ref())?;
        validate_shard_set_inventory(&shard_set)?;

        let canonical = shard_set
            .summaries
            .first()
            .ok_or_else(|| ZoeError::Gguf("model contains no shards".into()))?;

        if !matches!(
            canonical.architecture.architecture.as_str(),
            "qwen2" | "llama"
        ) {
            return Err(ZoeError::UnsupportedArchitecture(format!(
                "architecture '{}' has no verified execution adapter",
                canonical.architecture.architecture
            )));
        }

        let total_parameters = shard_set
            .summaries
            .iter()
            .try_fold(0u64, |total, summary| {
                total.checked_add(summary.unique_parameters)
            })
            .ok_or_else(|| ZoeError::Gguf("total parameter count overflows u64".into()))?;

        let fingerprint = ModelFingerprint::compute_for_files(&shard_set.paths)?;
        policy.enforce_identity(total_parameters, &fingerprint)?;

        let model_name = canonical
            .architecture
            .name
            .clone()
            .unwrap_or_else(|| display_model_name(&shard_set.paths[0]));

        let model_id = ModelId::from(model_name.clone());

        // Resolve architecture adapter.
        let arch_registry = ArchitectureRegistry::new();
        let adapter = arch_registry.find_adapter(&canonical.architecture.architecture);

        let shard_paths: Vec<String> = shard_set
            .paths
            .iter()
            .map(|path| path.to_string_lossy().to_string())
            .collect();

        // Compile execution map with a per-shard data boundary and shard tag.
        let execution_map = ExecutionMapCompiler::compile_shards(
            model_id.clone(),
            &shard_paths,
            &shard_set.summaries,
            adapter.as_ref(),
            working_set_limit_bytes,
        )?;

        // Validate execution map.
        ExecutionMapValidator::validate(&execution_map)?;
        ExecutionMapValidator::validate_required_tensors(&execution_map)?;

        // Persist execution map next to the first shard. Keep model files
        // untouched.
        let map_path = shard_set.paths[0].with_extension("map.json");
        ExecutionMapPersistence::save_to_file(&execution_map, &map_path)?;

        let quant_type = canonical
            .tensors
            .first()
            .map(|t| t.dtype.to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        let context_length = canonical.architecture.context_length.unwrap_or(2048);

        let created_at_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let total_file_size = shard_set
            .file_sizes
            .iter()
            .try_fold(0u64, |total, size| total.checked_add(*size))
            .ok_or_else(|| ZoeError::Gguf("model file sizes overflow u64".into()))?;

        Ok(ModelDescriptor {
            id: model_id,
            name: model_name,
            file_path: shard_paths[0].clone(),
            file_size: ByteSize::from_bytes(total_file_size),
            architecture: canonical.architecture.architecture.clone(),
            parameter_count: total_parameters,
            context_length,
            quant_type,
            fingerprint,
            execution_map_path: Some(map_path.to_string_lossy().to_string()),
            created_at_epoch_ms,
        })
    }
}

/// Resolve a GGUF path to the complete, ordered shard set.
///
/// A single-file model is returned as a one-element set. A split model is
/// accepted through any of its shards; the conventional
/// `-00001-of-000NN` siblings are then resolved and every shard's
/// `split.no`/`split.count`/`split.tensors.count` metadata is verified.
fn resolve_shard_set(path: &Path) -> Result<ShardSet> {
    let file_meta = std::fs::metadata(path)?;
    if !file_meta.is_file() {
        return Err(ZoeError::Validation(format!(
            "model path is not a regular file: {}",
            path.display()
        )));
    }

    let first = inspect_file(path)?;
    let declared_split_count = split_count(&first)?;
    let split_no = split_index(&first)?.unwrap_or(0);

    if declared_split_count <= 1 {
        if split_no != 0 {
            return Err(ZoeError::Gguf(format!(
                "GGUF reports split index {split_no} without a split count"
            )));
        }
        return Ok(ShardSet {
            paths: vec![path.to_path_buf()],
            summaries: vec![first],
            file_sizes: vec![file_meta.len()],
        });
    }

    if declared_split_count > MAX_SPLIT_SHARDS {
        return Err(ZoeError::Gguf(format!(
            "split count {declared_split_count} exceeds the supported maximum {MAX_SPLIT_SHARDS}"
        )));
    }
    if split_no >= declared_split_count {
        return Err(ZoeError::Gguf(format!(
            "split index {split_no} is outside the declared count {declared_split_count}"
        )));
    }

    let paths = split_shard_paths(path, declared_split_count)?;
    let mut summaries = Vec::with_capacity(paths.len());
    let mut file_sizes = Vec::with_capacity(paths.len());
    for (index, shard_path) in paths.iter().enumerate() {
        let meta = std::fs::metadata(shard_path).map_err(|error| {
            ZoeError::Gguf(format!(
                "split shard {} ({}) is missing or unreadable: {error}",
                index + 1,
                shard_path.display()
            ))
        })?;
        if !meta.is_file() {
            return Err(ZoeError::Gguf(format!(
                "split shard {} is not a regular file: {}",
                index + 1,
                shard_path.display()
            )));
        }
        let summary = inspect_file(shard_path)?;
        let declared_index = split_index(&summary)?.ok_or_else(|| {
            ZoeError::Gguf(format!(
                "split shard {} has no split.no metadata",
                shard_path.display()
            ))
        })?;
        if declared_index != index as u64 {
            return Err(ZoeError::Gguf(format!(
                "split shard {} declares split.no {declared_index}",
                shard_path.display()
            )));
        }
        let declared_count = split_count(&summary)?;
        if declared_count != declared_split_count {
            return Err(ZoeError::Gguf(format!(
                "split shard {} declares split.count {declared_count}, expected {declared_split_count}",
                shard_path.display()
            )));
        }
        file_sizes.push(meta.len());
        summaries.push(summary);
    }

    validate_split_tensor_count(&summaries)?;

    Ok(ShardSet {
        paths,
        summaries,
        file_sizes,
    })
}

fn inspect_file(path: &Path) -> Result<GgufFileSummary> {
    let mut reader = GgufReader::open(path)?;
    reader.inspect_summary()
}

fn split_count(summary: &GgufFileSummary) -> Result<u64> {
    let count = summary
        .metadata
        .get("split.count")
        .and_then(|value| value.as_u64())
        .unwrap_or(1);
    if count == 0 {
        return Err(ZoeError::Gguf("GGUF declares a zero split count".into()));
    }
    Ok(count)
}

fn split_index(summary: &GgufFileSummary) -> Result<Option<u64>> {
    Ok(summary
        .metadata
        .get("split.no")
        .and_then(|value| value.as_u64()))
}

/// Derive every shard path from the conventional `-00001-of-000NN` name.
fn split_shard_paths(path: &Path, count: u64) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .ok_or_else(|| {
            ZoeError::Validation(format!("model path has no file name: {}", path.display()))
        })?
        .to_string_lossy()
        .to_string();
    let of_pos = name.rfind("-of-").ok_or_else(|| {
        ZoeError::Gguf(format!(
            "split GGUF '{}' does not follow the -00001-of-000NN naming convention",
            path.display()
        ))
    })?;
    let prefix = &name[..of_pos];
    let suffix = &name[of_pos + 4..];
    let dash = prefix.rfind('-').ok_or_else(|| {
        ZoeError::Gguf(format!(
            "split GGUF '{}' does not follow the -00001-of-000NN naming convention",
            path.display()
        ))
    })?;
    let index_part = &prefix[dash + 1..];
    if index_part.is_empty() || !index_part.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(ZoeError::Gguf(format!(
            "split GGUF '{}' has no numeric shard index",
            path.display()
        )));
    }
    if suffix.is_empty() {
        return Err(ZoeError::Gguf(format!(
            "split GGUF '{}' has no split-count suffix",
            path.display()
        )));
    }
    let width = index_part.len();
    let base = &prefix[..dash];

    let mut paths = Vec::new();
    paths
        .try_reserve_exact(count as usize)
        .map_err(|_| ZoeError::MemoryBudgetExceeded {
            required: count.saturating_mul(std::mem::size_of::<PathBuf>() as u64),
            limit: 0,
        })?;
    for index in 0..count {
        let number = format!("{:0width$}", index + 1, width = width);
        paths.push(path.with_file_name(format!("{base}-{number}-of-{suffix}")));
    }
    Ok(paths)
}

fn validate_split_tensor_count(summaries: &[GgufFileSummary]) -> Result<()> {
    let mut declared_total: Option<u64> = None;
    let mut actual_total = 0u64;
    for summary in summaries {
        let declared = summary
            .metadata
            .get("split.tensors.count")
            .and_then(|value| value.as_u64())
            .ok_or_else(|| {
                ZoeError::Gguf("split GGUF shard is missing split.tensors.count".into())
            })?;
        match declared_total {
            Some(existing) if existing != declared => {
                return Err(ZoeError::Gguf(format!(
                    "split shards disagree on split.tensors.count: {existing} vs {declared}"
                )))
            }
            None => declared_total = Some(declared),
            _ => {}
        }
        actual_total = actual_total
            .checked_add(summary.tensors.len() as u64)
            .ok_or_else(|| ZoeError::Gguf("split tensor count overflows u64".into()))?;
    }
    let declared_total = declared_total
        .ok_or_else(|| ZoeError::Gguf("split GGUF declares no tensor count".into()))?;
    if actual_total != declared_total {
        return Err(ZoeError::Gguf(format!(
            "split GGUF contains {actual_total} tensors but declares {declared_total}"
        )));
    }
    Ok(())
}

fn validate_shard_set_inventory(shard_set: &ShardSet) -> Result<()> {
    let mut names = HashSet::new();
    for (summary, file_size) in shard_set.summaries.iter().zip(&shard_set.file_sizes) {
        validate_inventory(summary, *file_size)?;
        for tensor in &summary.tensors {
            if !names.insert(tensor.name.clone()) {
                return Err(ZoeError::Gguf(format!(
                    "duplicate tensor name '{}' across GGUF shards",
                    tensor.name
                )));
            }
        }
    }
    if names.is_empty() {
        return Err(ZoeError::Gguf("model contains no tensors".into()));
    }
    Ok(())
}

/// Name used when the GGUF has no `general.name`.
fn display_model_name(path: &Path) -> String {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default();
    if let Some(of_pos) = name.rfind("-of-") {
        let prefix = &name[..of_pos];
        if let Some(dash) = prefix.rfind('-') {
            let stem = &prefix[..dash];
            if !stem.is_empty() {
                return stem.to_string();
            }
        }
    }
    path.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

/// Validate the physical tensor inventory before any map is persisted.
///
/// This catches the failure modes that would otherwise surface as garbage
/// numerics or silent partial reads: unknown dtypes, duplicate names, missing
/// or truncated byte ranges, and overlapping non-tied storage.
pub fn validate_inventory(summary: &GgufFileSummary, file_size: u64) -> Result<()> {
    if summary.tensors.is_empty() {
        return Err(ZoeError::Gguf("model contains no tensors".into()));
    }
    if summary.data_offset > file_size {
        return Err(ZoeError::Gguf(format!(
            "tensor data offset {} is beyond file size {}",
            summary.data_offset, file_size
        )));
    }

    let mut names = HashSet::new();
    let mut ranges: Vec<(u64, u64, String)> = Vec::with_capacity(summary.tensors.len());

    for tensor in &summary.tensors {
        if !names.insert(tensor.name.clone()) {
            return Err(ZoeError::Gguf(format!(
                "duplicate tensor name '{}'",
                tensor.name
            )));
        }
        if matches!(tensor.dtype, GgufDType::Unknown(_)) {
            return Err(ZoeError::Gguf(format!(
                "tensor '{}' uses unsupported GGML type {}",
                tensor.name, tensor.dtype
            )));
        }
        if tensor.dimensions.is_empty() {
            return Err(ZoeError::Gguf(format!(
                "tensor '{}' has no dimensions",
                tensor.name
            )));
        }
        let end = summary
            .data_offset
            .checked_add(tensor.offset)
            .and_then(|v| v.checked_add(tensor.size_bytes))
            .ok_or_else(|| {
                ZoeError::Gguf(format!("tensor '{}' byte range overflows u64", tensor.name))
            })?;
        if end > file_size {
            return Err(ZoeError::Gguf(format!(
                "tensor '{}' ends at byte {} but file is only {} bytes (truncated model)",
                tensor.name, end, file_size
            )));
        }
        ranges.push((tensor.offset, tensor.size_bytes, tensor.name.clone()));
    }

    ranges.sort_by_key(|(offset, _, _)| *offset);
    for pair in ranges.windows(2) {
        let (offset_a, size_a, name_a) = &pair[0];
        let (offset_b, size_b, name_b) = &pair[1];
        let end_a = offset_a.saturating_add(*size_a);
        let end_b = offset_b.saturating_add(*size_b);
        let identical = offset_a == offset_b && size_a == size_b;
        if !identical && *offset_b < end_a && *offset_a < end_b {
            return Err(ZoeError::Gguf(format!(
                "tensor storage overlaps: '{}' [{}, {}) and '{}' [{}, {})",
                name_a, offset_a, end_a, name_b, offset_b, end_b
            )));
        }
    }

    if summary.unique_parameters == 0 {
        return Err(ZoeError::Gguf(
            "model parameter count could not be established from tensor metadata".into(),
        ));
    }

    Ok(())
}
