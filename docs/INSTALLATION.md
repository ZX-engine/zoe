# ZOE Installation

## Prerequisites

| Requirement | Notes |
|---|---|
| Windows 10/11, 64-bit | The only verified platform |
| Rust | Developed/tested with 1.95.0 (MSVC host). No formal MSRV yet — if you build with an older Rust and hit errors, please report the exact toolchain |
| MSVC Build Tools | For linking the Rust binary and the C shims |
| CMake | Only for `scripts/build-native.ps1` (llama.cpp build) |
| RAM | Development host had ~6–8 GB; use `-j 1` builds on small machines |
| Disk | Rust target dir + llama.cpp build tree need several GB free |

CPU: the native libraries are built AVX-only by the provided script, so
AVX-era CPUs (verified: i7-2620M, no AVX2/FMA/F16C) work. AVX2+ hosts are
expected to work but are not a verified configuration yet. Runtime CPUID
detection is authoritative for feature reporting.

## 1. Clone

```powershell
git clone https://github.com/ZX-engine/zoe.git
cd zoe
```

## 2. Build the pinned native libraries (required for inference)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-native.ps1
```

This fetches llama.cpp tag `b9999` (commit
`47c786924ad1ab7e91da2cdc72fcdb563780c2bd`), verifies the checkout, and
builds static AVX-only libraries under `third_party\llama.cpp\build\`.
`third_party/` is gitignored — it is a build-time fetch, not vendored
source. Options:

- `ZOE_LLAMA_DIR` — path to an existing llama.cpp checkout to build from.
- `ZOE_SKIP_NATIVE=1` — force the no-native Rust build (inference reports
  unavailable; useful for API/UI-only development).

Without this step `cargo build` still succeeds (with a warning) but chat
requests return `inference_unavailable`. That degradation is explicit in
the API, never silent.

## 3. Build ZOE

```powershell
cargo build --release -j 1
```

`-j 1` matches the pinned `.cargo/config.toml` and keeps memory use low
during Slint code generation on constrained hosts.

## 4. Obtain a model (separately licensed — not redistributed)

ZOE redistributes no weights. Download a GGUF file from the model
publisher under that model's license, e.g. a Qwen2.5 instruct Q4_K_M build,
and keep it outside git tracking (`*.gguf` and `/models/` are gitignored):

```powershell
New-Item -ItemType Directory -Force models
# place your .gguf file in models\ (name is your choice)
```

Or use the in-app Hugging Face downloader (UI or `/api/hf/*`): search,
inspect, and download into a folder you choose. HF tokens are supplied per
request (`Authorization: Bearer`), never persisted by ZOE — prefer a
read-only, minimally scoped token, and never commit it.

Import policy: local imports are gated by size class in
`src/model/policy.rs` (≤1B test-stage policy; larger classes require the
documented experimental authorization path). Multi-shard >1B execution is
experimental/blocked — see README "Known limitations" before trying 14B
class models. Do not expect 14B to complete on a 6–8 GB host today.

## 5. Run

```powershell
target\release\zoe.exe
# debug alternative:
cargo run -j 1
```

Listens on `http://127.0.0.1:8080`. Import the model (UI or
`POST /api/models/import` with `{"path": "..."}`), load it, then call the
API (README §12). For tight RAM, cap context:

```powershell
$env:ZOE_CONTEXT_LENGTH = "2048"   # 128–32768; unset = model default
```

## 6. Verify your build

```powershell
cargo fmt --all -- --check
cargo clippy -j 1 -- -D warnings
cargo test -j 1 -- --test-threads=1
```

The fast suite needs no model file. Tests marked `#[ignore]` are live
inference tests requiring a real GGUF
(`cargo test -- --ignored` once a model is present locally). Record your
environment (CPU flags, RAM, model + quantization + checksum, context,
threads) with any results you publish — unverifiable numbers help no one.

## Troubleshooting

- **`inference_unavailable` / 503 on chat**: native libraries missing or
  model not loaded. Re-run `scripts\build-native.ps1`, check
  `GET /health` and `GET /api/status`, and confirm the model is loaded.
- **Build killed / OOM**: use `-j 1`, close other applications, and build
  `--release` only after the debug build succeeds.
- **Slint UI blank on old GPUs**: the software renderer is the default
  feature set; if you changed features, restore
  `backend-winit` + `renderer-software` per `Cargo.toml`.
- **Wrong context/memory**: set `ZOE_CONTEXT_LENGTH` lower; check
  `model_runtime.context_length` in `/api/status`.
