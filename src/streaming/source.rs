use crate::core::Result;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub trait WeightSource: Send + Sync {
    fn read_weight_bytes(&self, offset: u64, size: usize, buffer: &mut [u8]) -> Result<()>;
}

pub struct FileWeightSource {
    path: PathBuf,
}

impl FileWeightSource {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        // Check if file exists and can be opened
        let _ = File::open(&path_buf)?;
        Ok(Self { path: path_buf })
    }
}

impl WeightSource for FileWeightSource {
    fn read_weight_bytes(&self, offset: u64, size: usize, buffer: &mut [u8]) -> Result<()> {
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buffer[..size])?;
        Ok(())
    }
}
