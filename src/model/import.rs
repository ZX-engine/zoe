use super::descriptor::ModelDescriptor;
use super::fingerprint::ModelFingerprint;
use super::policy::ModelImportPolicy;
use crate::architecture::ArchitectureRegistry;
use crate::core::types::ModelId;
use crate::core::{ByteSize, Result, ZoeError};
use crate::formats::gguf::{GgufDType, GgufFileSummary, GgufReader};
use crate::mapping::{ExecutionMapCompiler, ExecutionMapPersistence, ExecutionMapValidator};
use std::collections::HashSet;
use std::path::Path;

pub struct ModelImporter;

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
        let p = path.as_ref();
        let path_str = p.to_string_lossy().to_string();
        let file_meta = std::fs::metadata(p)?;
        if !file_meta.is_file() {
            return Err(ZoeError::Validation(format!(
                "model path is not a regular file: {path_str}"
            )));
        }
        let file_size = file_meta.len();

        let mut reader = GgufReader::open(p)?;
        let summary = reader.inspect_summary()?;

        validate_inventory(&summary, file_size)?;
        policy.enforce(summary.unique_parameters)?;

        if !matches!(
            summary.architecture.architecture.as_str(),
            "qwen2" | "llama"
        ) {
            return Err(ZoeError::UnsupportedArchitecture(format!(
                "architecture '{}' has no verified execution adapter",
                summary.architecture.architecture
            )));
        }

        let fingerprint = ModelFingerprint::compute_for_file(p)?;

        let model_name = summary.architecture.name.clone().unwrap_or_else(|| {
            p.file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        });

        let model_id = ModelId::from(model_name.clone());

        // Resolve architecture adapter.
        let arch_registry = ArchitectureRegistry::new();
        let adapter = arch_registry.find_adapter(&summary.architecture.architecture);

        // Compile execution map.
        let execution_map = ExecutionMapCompiler::compile(
            model_id.clone(),
            &path_str,
            &summary,
            adapter.as_ref(),
            working_set_limit_bytes,
        )?;

        // Validate execution map.
        ExecutionMapValidator::validate(&execution_map)?;
        ExecutionMapValidator::validate_required_tensors(&execution_map)?;

        // Persist execution map. Keep the model file untouched.
        let map_path = p.with_extension("map.json");
        ExecutionMapPersistence::save_to_file(&execution_map, &map_path)?;

        let quant_type = summary
            .tensors
            .first()
            .map(|t| t.dtype.to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        let context_length = summary.architecture.context_length.unwrap_or(2048);

        let created_at_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Ok(ModelDescriptor {
            id: model_id,
            name: model_name,
            file_path: path_str,
            file_size: ByteSize::from_bytes(file_size),
            architecture: summary.architecture.architecture,
            parameter_count: summary.unique_parameters,
            context_length,
            quant_type,
            fingerprint,
            execution_map_path: Some(map_path.to_string_lossy().to_string()),
            created_at_epoch_ms,
        })
    }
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
