use super::descriptor::ModelDescriptor;
use super::fingerprint::ModelFingerprint;
use crate::architecture::ArchitectureRegistry;
use crate::core::types::ModelId;
use crate::core::{ByteSize, Result};
use crate::formats::gguf::GgufReader;
use crate::mapping::{ExecutionMapCompiler, ExecutionMapPersistence, ExecutionMapValidator};
use std::path::Path;

pub struct ModelImporter;

impl ModelImporter {
    pub fn import_file<P: AsRef<Path>>(
        path: P,
        working_set_limit_bytes: u64,
    ) -> Result<ModelDescriptor> {
        let p = path.as_ref();
        let path_str = p.to_string_lossy().to_string();

        let mut reader = GgufReader::open(p)?;
        let summary = reader.inspect_summary()?;

        let fingerprint = ModelFingerprint::compute_for_file(p)?;

        let model_name = summary.architecture.name.clone().unwrap_or_else(|| {
            p.file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string()
        });

        let model_id = ModelId::from(model_name.clone());

        // Resolve architecture adapter
        let arch_registry = ArchitectureRegistry::new();
        let adapter = arch_registry.find_adapter(&summary.architecture.architecture);

        // Compile execution map
        let execution_map = ExecutionMapCompiler::compile(
            model_id.clone(),
            &path_str,
            &summary,
            adapter.as_ref(),
            working_set_limit_bytes,
        )?;

        // Validate execution map
        ExecutionMapValidator::validate(&execution_map)?;

        // Persist execution map
        let map_path = p.with_extension("map.json");
        ExecutionMapPersistence::save_to_file(&execution_map, &map_path)?;

        let file_meta = std::fs::metadata(p)?;
        let file_size = ByteSize::from_bytes(file_meta.len());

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
            file_size,
            architecture: summary.architecture.architecture,
            parameter_count: summary.total_parameters,
            context_length,
            quant_type,
            fingerprint,
            execution_map_path: Some(map_path.to_string_lossy().to_string()),
            created_at_epoch_ms,
        })
    }
}
