use crate::core::Result;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub struct ModelFingerprint;

impl ModelFingerprint {
    pub fn compute_for_file<P: AsRef<Path>>(path: P) -> Result<String> {
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();

        // Hash initial 64 KB of header metadata
        let mut buffer = [0u8; 64 * 1024];
        let bytes_read = file.read(&mut buffer)?;
        hasher.update(&buffer[..bytes_read]);

        // Hash file length
        let len = file.seek(SeekFrom::End(0))?;
        hasher.update(len.to_le_bytes());

        let result = hasher.finalize();
        Ok(hex::encode(result))
    }
}
