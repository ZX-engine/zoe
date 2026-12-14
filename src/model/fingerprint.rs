use crate::core::Result;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub struct ModelFingerprint;

impl ModelFingerprint {
    pub fn compute_for_file<P: AsRef<Path>>(path: P) -> Result<String> {
        Self::compute_for_files(&[path])
    }

    /// Fingerprint one or more GGUF shards in shard order.
    ///
    /// Each shard contributes its first 64 KB (header metadata and tensor
    /// inventory) followed by its length. The sequence is stable and cheap for
    /// multi-gigabyte split models, and distinguishes shard order and sizes
    /// without hashing every weight byte.
    pub fn compute_for_files<P: AsRef<Path>>(paths: &[P]) -> Result<String> {
        if paths.is_empty() {
            return Err(crate::core::ZoeError::Validation(
                "cannot fingerprint an empty model shard set".into(),
            ));
        }
        let mut hasher = Sha256::new();
        for path in paths {
            let mut file = File::open(path)?;
            let mut buffer = [0u8; 64 * 1024];
            let bytes_read = file.read(&mut buffer)?;
            hasher.update(&buffer[..bytes_read]);

            let len = file.seek(SeekFrom::End(0))?;
            hasher.update(len.to_le_bytes());
        }

        let result = hasher.finalize();
        Ok(hex::encode(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "zoe-fingerprint-{label}-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    #[test]
    fn multi_file_fingerprint_is_order_sensitive_and_stable() {
        let first = temp_path("first");
        let second = temp_path("second");
        std::fs::write(&first, vec![0x11u8; 70 * 1024]).expect("write first");
        std::fs::write(&second, vec![0x22u8; 5]).expect("write second");

        let forward = ModelFingerprint::compute_for_files(&[&first, &second]).expect("hash");
        let again = ModelFingerprint::compute_for_files(&[&first, &second]).expect("hash");
        let reversed = ModelFingerprint::compute_for_files(&[&second, &first]).expect("hash");

        assert_eq!(forward, again);
        assert_ne!(forward, reversed);
        assert_eq!(forward.len(), 64);

        let _ = std::fs::remove_file(&first);
        let _ = std::fs::remove_file(&second);
    }

    #[test]
    fn empty_shard_set_is_rejected() {
        let empty: [&std::path::Path; 0] = [];
        assert!(ModelFingerprint::compute_for_files(&empty).is_err());
    }
}
