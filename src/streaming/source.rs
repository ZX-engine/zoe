use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadMode {
    Buffered,
    SequentialHint,
    Unbuffered,
}

#[derive(Debug, Clone)]
pub struct ReadOptions {
    pub mode: ReadMode,
    pub chunk_bytes: usize,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            mode: ReadMode::Buffered,
            chunk_bytes: 4 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ReadModeCapabilities {
    pub buffered: bool,
    pub sequential_hint: bool,
    pub unbuffered: bool,
    pub unbuffered_alignment: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceFileId(pub u64);

#[derive(Debug, Clone)]
pub struct WeightSourceInfo {
    pub source_id: SourceFileId,
    pub path: PathBuf,
    pub total_len: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum WeightSourceError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("out of bounds read: offset {offset} + len {len} > {total}")]
    OutOfBounds { offset: u64, len: u64, total: u64 },
    #[error("source not found: {0}")]
    NotFound(String),
    #[error("cancelled")]
    Cancelled,
    #[error("{0}")]
    Other(String),
}

pub trait WeightSource: Send + Sync {
    fn source_id(&self) -> SourceFileId;
    fn total_len(&self) -> u64;
    fn read_exact_at(
        &self,
        offset: u64,
        destination: &mut [u8],
    ) -> std::result::Result<(), WeightSourceError>;
    fn read_exact_at_with_options(
        &self,
        offset: u64,
        destination: &mut [u8],
        options: &ReadOptions,
        cancellation: &CancellationToken,
    ) -> std::result::Result<(), WeightSourceError>;
    fn source_info(&self) -> WeightSourceInfo;
    fn supported_read_modes(&self) -> ReadModeCapabilities;
}

#[derive(Debug, Clone)]
pub struct TensorStorageLocation {
    pub source_id: SourceFileId,
    pub file_offset: u64,
    pub byte_len: u64,
}

pub trait ModelSource: Send + Sync {
    fn source_info(
        &self,
        source_id: SourceFileId,
    ) -> std::result::Result<WeightSourceInfo, WeightSourceError>;
    fn read_tensor_range(
        &self,
        location: &TensorStorageLocation,
        offset_within_tensor: u64,
        destination: &mut [u8],
    ) -> std::result::Result<(), WeightSourceError>;
    fn read_tensor_range_with_options(
        &self,
        location: &TensorStorageLocation,
        offset_within_tensor: u64,
        destination: &mut [u8],
        options: &ReadOptions,
        cancellation: &CancellationToken,
    ) -> std::result::Result<(), WeightSourceError>;
}

#[derive(Clone)]
pub struct CancellationToken {
    inner: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(AtomicBool::new(false)),
        }
    }
    pub fn cancel(&self) {
        self.inner.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        self.inner.load(Ordering::SeqCst)
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

pub struct FileWeightSource {
    source_id: SourceFileId,
    path: PathBuf,
    total: u64,
}

impl FileWeightSource {
    pub fn open<P: AsRef<Path>>(
        source_id: SourceFileId,
        path: P,
    ) -> std::result::Result<Self, WeightSourceError> {
        let path_buf = path.as_ref().to_path_buf();
        let meta = std::fs::metadata(&path_buf)?;
        Ok(Self {
            source_id,
            path: path_buf,
            total: meta.len(),
        })
    }
}

impl WeightSource for FileWeightSource {
    fn source_id(&self) -> SourceFileId {
        self.source_id
    }
    fn total_len(&self) -> u64 {
        self.total
    }
    fn read_exact_at(
        &self,
        offset: u64,
        destination: &mut [u8],
    ) -> std::result::Result<(), WeightSourceError> {
        self.read_exact_at_with_options(
            offset,
            destination,
            &ReadOptions::default(),
            &CancellationToken::new(),
        )
    }
    fn read_exact_at_with_options(
        &self,
        offset: u64,
        destination: &mut [u8],
        options: &ReadOptions,
        cancellation: &CancellationToken,
    ) -> std::result::Result<(), WeightSourceError> {
        let len = destination.len() as u64;
        if offset.saturating_add(len) > self.total {
            return Err(WeightSourceError::OutOfBounds {
                offset,
                len,
                total: self.total,
            });
        }
        // chunked read
        let mut file = File::open(&self.path)?;
        let chunk = options.chunk_bytes.max(1);
        let mut done = 0u64;
        while done < len {
            if cancellation.is_cancelled() {
                return Err(WeightSourceError::Cancelled);
            }
            let n = ((len - done) as usize).min(chunk);
            use std::io::{Read, Seek, SeekFrom};
            file.seek(SeekFrom::Start(offset + done))?;
            file.read_exact(&mut destination[done as usize..done as usize + n])?;
            done += n as u64;
        }
        let _ = options;
        Ok(())
    }
    fn source_info(&self) -> WeightSourceInfo {
        WeightSourceInfo {
            source_id: self.source_id,
            path: self.path.clone(),
            total_len: self.total,
        }
    }
    fn supported_read_modes(&self) -> ReadModeCapabilities {
        ReadModeCapabilities {
            buffered: true,
            sequential_hint: false,
            unbuffered: false,
            unbuffered_alignment: None,
        }
    }
}

/// A `ModelSource` over one or more physical shard files.
///
/// GGUF split files place whole tensors in individual shards, so a tensor read
/// never crosses a shard boundary. The source resolves `source_id` to a shard
/// and applies the tensor-relative offset on top of the tensor's file offset.
pub struct MultiShardModelSource {
    shards: Vec<Arc<dyn WeightSource>>,
}

impl MultiShardModelSource {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> std::result::Result<Self, WeightSourceError> {
        if paths.is_empty() {
            return Err(WeightSourceError::Other(
                "model source requires at least one shard".into(),
            ));
        }
        let mut shards: Vec<Arc<dyn WeightSource>> = Vec::with_capacity(paths.len());
        for (index, path) in paths.iter().enumerate() {
            let source = FileWeightSource::open(SourceFileId(index as u64), path)?;
            shards.push(Arc::new(source));
        }
        Ok(Self { shards })
    }

    pub fn from_sources(
        sources: Vec<Arc<dyn WeightSource>>,
    ) -> std::result::Result<Self, WeightSourceError> {
        if sources.is_empty() {
            return Err(WeightSourceError::Other(
                "model source requires at least one shard".into(),
            ));
        }
        for (index, source) in sources.iter().enumerate() {
            if source.source_id() != SourceFileId(index as u64) {
                return Err(WeightSourceError::Other(format!(
                    "shard {index} reports source id {:?}; expected {:?}",
                    source.source_id(),
                    SourceFileId(index as u64)
                )));
            }
        }
        Ok(Self { shards: sources })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    fn shard(
        &self,
        source_id: SourceFileId,
    ) -> std::result::Result<&Arc<dyn WeightSource>, WeightSourceError> {
        self.shards
            .get(source_id.0 as usize)
            .ok_or_else(|| WeightSourceError::NotFound(format!("shard {}", source_id.0)))
    }
}

impl ModelSource for MultiShardModelSource {
    fn source_info(
        &self,
        source_id: SourceFileId,
    ) -> std::result::Result<WeightSourceInfo, WeightSourceError> {
        Ok(self.shard(source_id)?.source_info())
    }

    fn read_tensor_range(
        &self,
        location: &TensorStorageLocation,
        offset_within_tensor: u64,
        destination: &mut [u8],
    ) -> std::result::Result<(), WeightSourceError> {
        self.read_tensor_range_with_options(
            location,
            offset_within_tensor,
            destination,
            &ReadOptions::default(),
            &CancellationToken::new(),
        )
    }

    fn read_tensor_range_with_options(
        &self,
        location: &TensorStorageLocation,
        offset_within_tensor: u64,
        destination: &mut [u8],
        options: &ReadOptions,
        cancellation: &CancellationToken,
    ) -> std::result::Result<(), WeightSourceError> {
        let len = destination.len() as u64;
        let end = offset_within_tensor
            .checked_add(len)
            .ok_or_else(|| WeightSourceError::Other("tensor read range overflows u64".into()))?;
        if end > location.byte_len {
            return Err(WeightSourceError::OutOfBounds {
                offset: offset_within_tensor,
                len,
                total: location.byte_len,
            });
        }
        let file_offset = location
            .file_offset
            .checked_add(offset_within_tensor)
            .ok_or_else(|| WeightSourceError::Other("file offset overflows u64".into()))?;
        self.shard(location.source_id)?.read_exact_at_with_options(
            file_offset,
            destination,
            options,
            cancellation,
        )
    }
}

// Keep legacy trait for backward compat
pub trait LegacyWeightSource: Send + Sync {
    fn read_weight_bytes(
        &self,
        offset: u64,
        size: usize,
        buffer: &mut [u8],
    ) -> crate::core::Result<()>;
}

impl LegacyWeightSource for FileWeightSource {
    fn read_weight_bytes(
        &self,
        offset: u64,
        size: usize,
        buffer: &mut [u8],
    ) -> crate::core::Result<()> {
        let mut tmp = vec![0u8; size];
        // reuse new path
        let dest = &mut tmp[..];
        self.read_exact_at(offset, dest)
            .map_err(|e| crate::core::ZoeError::Io(std::io::Error::other(e.to_string())))?;
        buffer[..size].copy_from_slice(&tmp);
        Ok(())
    }
}
