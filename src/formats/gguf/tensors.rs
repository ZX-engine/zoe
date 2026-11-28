use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum GgufDType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    I8,
    I16,
    I32,
    I64,
    F64,
    BF16,
    Unknown(u32),
}

impl From<u32> for GgufDType {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::I8,
            17 => Self::I16,
            18 => Self::I32,
            19 => Self::I64,
            20 => Self::F64,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }
}

impl fmt::Display for GgufDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "F32"),
            Self::F16 => write!(f, "F16"),
            Self::Q4_0 => write!(f, "Q4_0"),
            Self::Q4_1 => write!(f, "Q4_1"),
            Self::Q5_0 => write!(f, "Q5_0"),
            Self::Q5_1 => write!(f, "Q5_1"),
            Self::Q8_0 => write!(f, "Q8_0"),
            Self::Q8_1 => write!(f, "Q8_1"),
            Self::Q2_K => write!(f, "Q2_K"),
            Self::Q3_K => write!(f, "Q3_K"),
            Self::Q4_K => write!(f, "Q4_K"),
            Self::Q5_K => write!(f, "Q5_K"),
            Self::Q6_K => write!(f, "Q6_K"),
            Self::Q8_K => write!(f, "Q8_K"),
            Self::I8 => write!(f, "I8"),
            Self::I16 => write!(f, "I16"),
            Self::I32 => write!(f, "I32"),
            Self::I64 => write!(f, "I64"),
            Self::F64 => write!(f, "F64"),
            Self::BF16 => write!(f, "BF16"),
            Self::Unknown(id) => write!(f, "Unknown({})", id),
        }
    }
}

impl GgufDType {
    /// Returns (block_size, type_size_bytes)
    pub fn block_traits(&self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 | Self::F64 => (1, 8),
            // Quantized GGML blocks
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            // K-quants (super-block size 256). These formulas mirror the C
            // structs in llama.cpp `ggml-common.h`; the byte counts are
            // asserted by `test_p3_04_k_quant_block_sizes`.
            //
            // Q2_K: d + dmin (4) + 16 scales + 64 quants            = 84
            // Q3_K: d (2) + 64 quants + 32 high bits + 12 scales     = 110
            // Q4_K: d + dmin (4) + 12 scales + 128 quants            = 144
            // Q5_K: d + dmin (4) + 12 scales + 128 quants + 32 high  = 176
            // Q6_K: d (2) + 16 scales + 192 quants                   = 210
            // Q8_K: d (4) + 256 quants + 16 i16 block sums (32)      = 292
            Self::Q2_K => (256, 2 * 2 + 256 / 16 + 256 / 4),
            Self::Q3_K => (256, 2 + 256 / 4 + 256 / 8 + 12),
            Self::Q4_K => (256, 2 * 2 + 12 + 256 / 2),
            Self::Q5_K => (256, 2 * 2 + 12 + 256 / 2 + 256 / 8),
            Self::Q6_K => (256, 2 + 256 / 16 + 3 * 256 / 4),
            Self::Q8_K => (256, 4 + 256 + 256 / 16 * 2),
            Self::Unknown(_) => (1, 1),
        }
    }

    pub fn calculate_size_bytes(&self, num_elements: u64) -> u64 {
        let (block_elements, block_bytes) = self.block_traits();
        let blocks = num_elements.div_ceil(block_elements as u64);
        blocks * block_bytes as u64
    }

    /// Numeric GGML type id used by the pinned llama.cpp/ggml build.
    ///
    /// GGUF tensor type ids and `enum ggml_type` share these values for every
    /// dtype present in the supported GGUF files. `Unknown` cannot be mapped
    /// and is rejected by the streaming backend instead of guessing.
    pub fn ggml_type_id(&self) -> Option<i32> {
        match self {
            Self::F32 => Some(0),
            Self::F16 => Some(1),
            Self::Q4_0 => Some(2),
            Self::Q4_1 => Some(3),
            Self::Q5_0 => Some(6),
            Self::Q5_1 => Some(7),
            Self::Q8_0 => Some(8),
            Self::Q8_1 => Some(9),
            Self::Q2_K => Some(10),
            Self::Q3_K => Some(11),
            Self::Q4_K => Some(12),
            Self::Q5_K => Some(13),
            Self::Q6_K => Some(14),
            Self::Q8_K => Some(15),
            Self::I8 => Some(16),
            Self::I16 => Some(17),
            Self::I32 => Some(18),
            Self::I64 => Some(19),
            Self::F64 => Some(20),
            Self::BF16 => Some(30),
            Self::Unknown(_) => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub dtype: GgufDType,
    pub offset: u64,
    pub num_elements: u64,
    pub size_bytes: u64,
}

impl GgufTensorInfo {
    pub fn new(name: String, dimensions: Vec<u64>, dtype: GgufDType, offset: u64) -> Self {
        let num_elements: u64 = if dimensions.is_empty() {
            0
        } else {
            dimensions.iter().product()
        };
        let size_bytes = dtype.calculate_size_bytes(num_elements);

        Self {
            name,
            dimensions,
            dtype,
            offset,
            num_elements,
            size_bytes,
        }
    }
}
