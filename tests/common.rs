use byteorder::{LittleEndian, WriteBytesExt};

pub fn build_synthetic_gguf_bytes() -> Vec<u8> {
    let mut buf = Vec::new();

    // Magic "GGUF"
    buf.extend_from_slice(b"GGUF");
    // Version 3
    buf.write_u32::<LittleEndian>(3).unwrap();
    // tensor_count = 2
    buf.write_u64::<LittleEndian>(2).unwrap();
    // metadata_kv_count = 4
    buf.write_u64::<LittleEndian>(4).unwrap();

    // Helper to write string
    let write_str = |b: &mut Vec<u8>, s: &str| {
        b.write_u64::<LittleEndian>(s.len() as u64).unwrap();
        b.extend_from_slice(s.as_bytes());
    };

    // KV 1: "general.architecture" -> String "qwen2"
    write_str(&mut buf, "general.architecture");
    buf.write_u32::<LittleEndian>(8).unwrap(); // String type
    write_str(&mut buf, "qwen2");

    // KV 2: "general.name" -> String "Qwen2-Test"
    write_str(&mut buf, "general.name");
    buf.write_u32::<LittleEndian>(8).unwrap();
    write_str(&mut buf, "Qwen2-Test");

    // KV 3: "qwen2.block_count" -> Uint64 2
    write_str(&mut buf, "qwen2.block_count");
    buf.write_u32::<LittleEndian>(10).unwrap(); // Uint64 type
    buf.write_u64::<LittleEndian>(2).unwrap();

    // KV 4: "qwen2.context_length" -> Uint64 4096
    write_str(&mut buf, "qwen2.context_length");
    buf.write_u32::<LittleEndian>(10).unwrap();
    buf.write_u64::<LittleEndian>(4096).unwrap();

    // Tensor 1: "token_embd.weight" (shape: [1024, 512], dtype: F16 (1), offset: 0)
    write_str(&mut buf, "token_embd.weight");
    buf.write_u32::<LittleEndian>(2).unwrap(); // 2 dimensions
    buf.write_u64::<LittleEndian>(1024).unwrap();
    buf.write_u64::<LittleEndian>(512).unwrap();
    buf.write_u32::<LittleEndian>(1).unwrap(); // F16
    buf.write_u64::<LittleEndian>(0).unwrap(); // offset

    // Tensor 2: "blk.0.attn_q.weight" (shape: [512, 512], dtype: F16 (1), offset: 1024 * 512 * 2)
    write_str(&mut buf, "blk.0.attn_q.weight");
    buf.write_u32::<LittleEndian>(2).unwrap();
    buf.write_u64::<LittleEndian>(512).unwrap();
    buf.write_u64::<LittleEndian>(512).unwrap();
    buf.write_u32::<LittleEndian>(1).unwrap(); // F16
    buf.write_u64::<LittleEndian>(1024 * 512 * 2).unwrap();

    // Alignment padding to 32 bytes
    let pad = (32 - (buf.len() % 32)) % 32;
    buf.extend(std::iter::repeat_n(0, pad));

    // Tensor payload dummy bytes
    let tensor_payload_size = (1024 * 512 * 2) + (512 * 512 * 2);
    buf.extend(std::iter::repeat_n(0xAA, tensor_payload_size));

    buf
}
