use byteorder::{LittleEndian, ReadBytesExt};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use super::metadata::{GgufMetadataValue, ModelArchitectureMetadata};
use super::tensors::{GgufDType, GgufTensorInfo};
use crate::core::{Result, ZoeError};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

#[derive(Debug, Clone)]
pub struct GgufFileSummary {
    pub header: GgufHeader,
    pub metadata: HashMap<String, GgufMetadataValue>,
    pub architecture: ModelArchitectureMetadata,
    pub tensors: Vec<GgufTensorInfo>,
    pub total_tensor_bytes: u64,
    /// Sum of every tensor's element count. May double count tied tensors.
    pub total_parameters: u64,
    /// Parameter count with identical (offset, size, dtype) storage counted
    /// once. This is the count used for the 1B test-stage policy.
    pub unique_parameters: u64,
    pub data_offset: u64,
}

pub struct GgufReader<R> {
    reader: R,
}

impl GgufReader<BufReader<File>> {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        Ok(Self { reader })
    }
}

impl<R: Read + Seek> GgufReader<R> {
    pub fn new(reader: R) -> Self {
        Self { reader }
    }

    pub fn inspect_summary(&mut self) -> Result<GgufFileSummary> {
        let mut magic = [0u8; 4];
        self.reader.read_exact(&mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(ZoeError::Gguf(format!(
                "Invalid GGUF magic bytes: expected {:?}, found {:?}",
                GGUF_MAGIC, magic
            )));
        }

        let version = self.reader.read_u32::<LittleEndian>()?;
        if version != 2 && version != 3 {
            return Err(ZoeError::Gguf(format!(
                "Unsupported GGUF version {}, expected 2 or 3",
                version
            )));
        }

        let tensor_count = self.reader.read_u64::<LittleEndian>()?;
        let metadata_kv_count = self.reader.read_u64::<LittleEndian>()?;

        let header = GgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
        };

        // Read metadata key-value pairs
        let mut metadata = HashMap::with_capacity(metadata_kv_count as usize);
        for _ in 0..metadata_kv_count {
            let key = self.read_string()?;
            let val = self.read_metadata_value()?;
            metadata.insert(key, val);
        }

        let architecture = ModelArchitectureMetadata::from_metadata_map(&metadata);

        // Read tensor headers
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        let mut total_tensor_bytes = 0u64;
        let mut total_parameters = 0u64;

        for _ in 0..tensor_count {
            let name = self.read_string()?;
            let n_dims = self.reader.read_u32::<LittleEndian>()?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(self.reader.read_u64::<LittleEndian>()?);
            }
            let dtype_raw = self.reader.read_u32::<LittleEndian>()?;
            let dtype = GgufDType::from(dtype_raw);
            let offset = self.reader.read_u64::<LittleEndian>()?;

            let tensor_info = GgufTensorInfo::new(name, dims, dtype, offset);
            total_tensor_bytes += tensor_info.size_bytes;
            total_parameters += tensor_info.num_elements;
            tensors.push(tensor_info);
        }

        // Align reader to GGUF alignment (default 32 bytes)
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);

        let current_pos = self.reader.stream_position()?;
        let data_offset = if current_pos % alignment != 0 {
            current_pos + (alignment - (current_pos % alignment))
        } else {
            current_pos
        };

        let unique_parameters = count_unique_parameters(&tensors);

        Ok(GgufFileSummary {
            header,
            metadata,
            architecture,
            tensors,
            total_tensor_bytes,
            total_parameters,
            unique_parameters,
            data_offset,
        })
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.reader.read_u64::<LittleEndian>()?;
        if len > 10 * 1024 * 1024 {
            return Err(ZoeError::Gguf(format!(
                "GGUF string length {} exceeds reasonable safety threshold",
                len
            )));
        }
        let mut buf = vec![0u8; len as usize];
        self.reader.read_exact(&mut buf)?;
        String::from_utf8(buf)
            .map_err(|e| ZoeError::Gguf(format!("Invalid UTF-8 in GGUF string: {}", e)))
    }

    fn read_metadata_value(&mut self) -> Result<GgufMetadataValue> {
        let type_id = self.reader.read_u32::<LittleEndian>()?;
        self.read_value_by_type(type_id)
    }

    fn read_value_by_type(&mut self, type_id: u32) -> Result<GgufMetadataValue> {
        match type_id {
            0 => Ok(GgufMetadataValue::Uint8(self.reader.read_u8()?)),
            1 => Ok(GgufMetadataValue::Int8(self.reader.read_i8()?)),
            2 => Ok(GgufMetadataValue::Uint16(
                self.reader.read_u16::<LittleEndian>()?,
            )),
            3 => Ok(GgufMetadataValue::Int16(
                self.reader.read_i16::<LittleEndian>()?,
            )),
            4 => Ok(GgufMetadataValue::Uint32(
                self.reader.read_u32::<LittleEndian>()?,
            )),
            5 => Ok(GgufMetadataValue::Int32(
                self.reader.read_i32::<LittleEndian>()?,
            )),
            6 => Ok(GgufMetadataValue::Float32(
                self.reader.read_f32::<LittleEndian>()?,
            )),
            7 => Ok(GgufMetadataValue::Bool(self.reader.read_u8()? != 0)),
            8 => Ok(GgufMetadataValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.reader.read_u32::<LittleEndian>()?;
                let count = self.reader.read_u64::<LittleEndian>()?;
                let mut arr = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    arr.push(self.read_value_by_type(elem_type)?);
                }
                Ok(GgufMetadataValue::Array(arr))
            }
            10 => Ok(GgufMetadataValue::Uint64(
                self.reader.read_u64::<LittleEndian>()?,
            )),
            11 => Ok(GgufMetadataValue::Int64(
                self.reader.read_i64::<LittleEndian>()?,
            )),
            12 => Ok(GgufMetadataValue::Float64(
                self.reader.read_f64::<LittleEndian>()?,
            )),
            other => Err(ZoeError::Gguf(format!(
                "Unknown GGUF metadata type ID: {}",
                other
            ))),
        }
    }
}

/// Count parameters without double counting tensors that share the same
/// physical storage. GGUF files with tied word embeddings may contain two
/// tensor entries pointing at the same byte range.
pub fn count_unique_parameters(tensors: &[GgufTensorInfo]) -> u64 {
    let mut seen: HashSet<(u64, u64, String)> = HashSet::new();
    let mut total = 0u64;
    for tensor in tensors {
        let key = (tensor.offset, tensor.size_bytes, tensor.dtype.to_string());
        if seen.insert(key) {
            total = total.saturating_add(tensor.num_elements);
        }
    }
    total
}
