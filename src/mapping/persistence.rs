use super::schema::ModelExecutionMap;
use crate::core::Result;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

pub struct ExecutionMapPersistence;

impl ExecutionMapPersistence {
    pub fn save_to_file<P: AsRef<Path>>(map: &ModelExecutionMap, path: P) -> Result<()> {
        let p = path.as_ref();
        let tmp_path = p.with_extension("tmp");
        {
            let file = File::create(&tmp_path)?;
            let writer = BufWriter::new(file);
            serde_json::to_writer_pretty(writer, map)?;
        }
        std::fs::rename(tmp_path, p)?;
        Ok(())
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<ModelExecutionMap> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let map = serde_json::from_reader(reader)?;
        Ok(map)
    }
}
