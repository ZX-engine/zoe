use super::descriptor::ModelDescriptor;
use crate::core::types::ModelId;
use crate::core::{Result, ZoeError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct RegistryData {
    active_model_id: Option<ModelId>,
    models: HashMap<String, ModelDescriptor>,
}

pub struct ModelRegistry {
    storage_path: PathBuf,
    data: RegistryData,
}

impl ModelRegistry {
    pub fn new<P: AsRef<Path>>(storage_path: P) -> Self {
        let p = storage_path.as_ref().to_path_buf();
        let data = if p.exists() {
            Self::load_from_path(&p).unwrap_or_default()
        } else {
            RegistryData::default()
        };

        Self {
            storage_path: p,
            data,
        }
    }

    fn load_from_path(p: &Path) -> Result<RegistryData> {
        let file = File::open(p)?;
        let reader = BufReader::new(file);
        let data = serde_json::from_reader(reader)?;
        Ok(data)
    }

    pub fn save(&self) -> Result<()> {
        if let Some(parent) = self.storage_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = self.storage_path.with_extension("tmp");
        {
            let file = File::create(&tmp)?;
            let writer = BufWriter::new(file);
            serde_json::to_writer_pretty(writer, &self.data)?;
        }
        std::fs::rename(tmp, &self.storage_path)?;
        Ok(())
    }

    pub fn register(&mut self, descriptor: ModelDescriptor) -> Result<()> {
        self.data.models.insert(descriptor.id.0.clone(), descriptor);
        self.save()?;
        Ok(())
    }

    pub fn list(&self) -> Vec<ModelDescriptor> {
        self.data.models.values().cloned().collect()
    }

    pub fn get(&self, id: &ModelId) -> Option<&ModelDescriptor> {
        self.data.models.get(&id.0)
    }

    pub fn set_active(&mut self, id: ModelId) -> Result<()> {
        if !self.data.models.contains_key(&id.0) {
            return Err(ZoeError::ModelNotFound(id.0));
        }
        self.data.active_model_id = Some(id);
        self.save()?;
        Ok(())
    }

    pub fn active_model(&self) -> Option<&ModelDescriptor> {
        self.data
            .active_model_id
            .as_ref()
            .and_then(|id| self.data.models.get(&id.0))
    }

    pub fn count(&self) -> usize {
        self.data.models.len()
    }
}
