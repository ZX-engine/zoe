# ZOE — Local AI Model Runtime & API Server

ZOE is a specialized local AI model runtime and API server engineered for resource-constrained environments. It inspects model files, computes architecture-aware execution maps, manages bounded working set streaming from disk, and serves a local OpenAI-compatible API alongside a native Windows administrative dashboard.

## Phase 1: Project Foundation & Runtime Infrastructure

### Core Principles
- **Out-of-RAM Streaming**: The entire model is not required to reside simultaneously in physical RAM. Weights are scheduled and streamed in mathematically valid execution units.
- **Architectural Fidelity**: Tensors and layers are partitioned according to model dependencies, preserving execution order and operation semantics. No arbitrary slicing.
- **Honest Telemetry**: Telemetry is queried directly from Windows 32 APIs (`GlobalMemoryStatusEx`, `GetDiskFreeSpaceExW`). If a metric cannot be read, `N/A` is reported; no fake or mock data is ever generated.
- **Honest Inference Boundary**: In Phase 1, the inference backend is typed and reports `InferenceUnavailable`. Fake tokens or simulated responses are strictly prohibited.
- **Software Rendered UI**: Built using Slint with the Winit backend and CPU software renderer to ensure full compatibility with legacy graphics hardware (e.g. Intel HD Graphics 3000) without crashing.

## Architecture

```text
ZOE/
├── config/                 # Runtime, memory, and API TOML configurations
├── docs/adr/               # Architecture Decision Records (ADRs)
├── ui/                     # Slint administrative UI definition
├── src/
│   ├── app/                # Application state and lifecycle coordination
│   ├── core/               # Domain types, typed errors, and readiness state
│   ├── model/              # Model descriptor, fingerprinting, and registry
│   ├── formats/gguf/       # GGUF v2/v3 binary header, metadata, and tensor parser
│   ├── architecture/       # Architecture adapters (Qwen2, Llama, Dense Transformers)
│   ├── mapping/            # Model execution-map compiler, validator, and serializer
│   ├── hardware/           # Windows API telemetry (CPU, RAM, storage)
│   ├── memory/             # Dynamic memory budgeting and pressure monitoring
│   ├── streaming/          # Weight streaming planner, bounded buffers, prefetching
│   ├── inference/          # Inference backend abstraction and unavailable stub
│   ├── kv_cache/           # KV cache configuration and memory budget calculator
│   ├── api/                # Axum OpenAI-compatible API and admin telemetry routes
│   └── ui/                 # Slint desktop UI integration and reactive state
└── tests/                  # Integration tests
```

## Building and Running

### Prerequisites
- Windows 10 64-bit
- Rust 1.80+ (tested on Rust 1.95.0)

### Single-Job Build (Low Memory Footprint)
To build safely on machines with 6GB RAM or low memory:
```powershell
cargo build -j 1
```

### Running the Administrative Server
```powershell
cargo run -j 1
```

By default, the server listens at `http://127.0.0.1:8080` and displays the desktop administrative dashboard.

### Runtime Context Override
`ZOE_CONTEXT_LENGTH` sets the KV-cache context window for this process without changing the model file or the persisted execution map. It accepts 128–32768 tokens; unset or blank keeps the model's trained context (32768 for Qwen2.5-0.5B). This is intended for memory-constrained hosts:

```powershell
$env:ZOE_CONTEXT_LENGTH = "2048"
target\release\zoe.exe
```

The loaded value is reported as `model_runtime.context_length` by `GET /api/status`.

### API Endpoints
- `GET /health`: Server health and subsystem readiness.
- `GET /v1/models`: OpenAI-compatible model listing.
- `GET /v1/models/:model`: OpenAI-compatible individual model details.
- `POST /v1/chat/completions`: OpenAI-compatible chat completion endpoint. (Returns HTTP 503 / `inference_unavailable` in Phase 1).
- `GET /api/status`: Complete administrative status including live memory budget.
- `GET /api/telemetry`: Live hardware metrics.
