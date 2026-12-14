# ZOE — Memory-Bounded Local AI Inference Runtime

ZOE is a local AI inference runtime written in Rust, focused on GGUF models,
tensor streaming, and resource-constrained hardware. It is **not** a chat
application and not an AI agent: it is a model runtime with an
OpenAI-compatible API server and a native Windows administrative dashboard.

ZOE inspects GGUF model files, compiles architecture-aware execution maps,
and can execute a model in two ways:

- **Native (mmap) backend** — loads the model through a pinned llama.cpp/ggml
  build via a small C shim (`native/zoe_llama_shim.c`).
- **ZOE-managed streaming backend** — streams weight tensors from disk in
  dependency-valid groups through a bounded resident cache, executing Qwen2
  layers on ggml CPU kernels (`native/zoe_stream_shim.c`). The goal is to run
  models whose weights do not need to be fully resident in RAM at once.

> **Status: alpha.** ZOE is under active development. Windows x86_64 is the
> only verified platform. Multi-shard / >1B-parameter streaming is
> experimental and currently blocked by memory pressure on the test host
> (see [Known limitations](#known-limitations)). Do not treat any feature
> below as production-ready unless it is listed as *Verified*.

Arabic companion documentation: [README.ar.md](README.ar.md)

## 1. What is ZOE?

A single Rust package (`zoe`) that combines:

- GGUF v2/v3 parsing and tensor inventory (`src/formats/gguf/`)
- Architecture adapters (Qwen2, Llama, generic dense transformers by name)
- An execution-map compiler/validator (`src/mapping/`)
- Disk-backed tensor streaming with a bounded residency cache
  (`src/streaming/`, `src/memory/`)
- Two inference backends over pinned llama.cpp/ggml kernels
  (`src/inference/`, `native/`)
- An Axum HTTP server exposing an OpenAI-compatible API plus admin/telemetry
  routes (`src/api/`)
- Windows hardware telemetry from real OS APIs (`src/hardware/`) — no
  fabricated metrics; unavailable values are reported as unavailable
- A Slint desktop UI (software renderer, for legacy GPUs) and a web UI
  (`ui/`, `src/ui/`)
- A Hugging Face model search/download backend (`src/hf/`)

## 2. The engineering problem

On small machines (older CPUs, a few GB of RAM, no AVX2), the conventional
"load the whole model into RAM, then run" approach fails before inference
starts: the working set alone can exceed physical memory. ZOE's premise is
that *execution order is a dependency graph*, so weights can be scheduled,
streamed from disk in valid units, evicted under a byte budget, and re-read
on demand — trading disk I/O for RAM while keeping numerics identical.
Honest telemetry and explicit failure (instead of silent fallback) are core
design rules: if a backend is unavailable, the API says so.

## 3. Project goals

- Run GGUF models on memory-constrained, AVX-era x86_64 Windows hosts.
- Keep peak resident memory bounded and *measured*, not assumed.
- Preserve execution-order/architectural fidelity (no arbitrary slicing).
- Report real hardware telemetry; never fabricate tokens, metrics, or
  temperatures.
- Provide a local OpenAI-compatible API surface for tooling.

## 4. Current implementation status

Classification is based on the project's test suites and its recorded
development measurements. Full evidence table: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#feature-status-evidence).

**Verified (on the development host, Windows 10 x64, i7-2620M-class CPU with
AVX but no AVX2/FMA/F16C):**

- GGUF v2/v3 header/metadata/tensor parsing, corrupt-file rejection, K-quant
  block-size accounting
- ZOE-managed streaming execution for Qwen2.5-0.5B: greedy output
  byte-identical to the native backend in the Phase-4 trace
- Weight residency cache (LRU, byte accounting) and memory-budget/pressure
  components
- KV-cache budgeting; cross-request isolation via per-request KV clear
  (native path)
- Model registry/import policy (local files, persistent JSON registry)
- OpenAI-compatible API subset: `/v1/models`, `/v1/models/{id}`,
  `/v1/chat/completions` (non-streaming), plus `/health`, `/api/status`,
  `/api/telemetry`, `/api/settings`, model load/unload routes
- CPU feature detection (runtime CPUID; detection does not gate the
  prebuilt native libraries, which are built AVX-only)
- Native execution through pinned llama.cpp (tag `b9999`) when the native
  libraries have been built (see Installation)

**Implemented but not fully verified:** tokenizer and chat-template formats
(delegated to llama.cpp's own tokenizer/template applied to the GGUF;
verified indirectly through live prompts, no dedicated tokenizer unit
tests), stochastic sampling (only greedy decoding has live equivalence
evidence), Hugging Face download flow (no automated tests yet; token is
caller-supplied per request and never persisted by ZOE), and the current
desktop UI redesign (fast UI test suite included; interactive revalidation
is pending — see roadmap).

**Experimental / blocked:** multi-shard streaming above 1B parameters,
including Qwen2.5-14B. A 30-minute soak attempt on 2026-12-06 was stopped
at ~130 s by critical memory pressure with correct partial execution and
zero engine errors (development Phase-5 records).
**14B inference is not validated.**

**Unsupported:** SSE token streaming (`stream:true` returns
`400 unsupported_parameter` by design), CPU temperature telemetry (always
unavailable), Linux/macOS (no verified build).

## 5. System architecture

```mermaid
flowchart TB
    subgraph clients [Clients]
        UI[Slint desktop UI]
        WEB[Web UI]
        API_CLIENT[OpenAI-compatible clients]
    end
    subgraph zoe [ZOE process]
        HTTP[Axum HTTP server<br/>127.0.0.1:8080]
        STATE[App state / settings / metrics]
        SEL[Selecting backend<br/>native mmap OR streaming, no silent fallback]
        NAT[NativeLlama FFI<br/>native/zoe_llama_shim.c]
        STR[StreamingModel<br/>native/zoe_stream_shim.c]
        MAP[Execution-map compiler/validator]
        GGUF[GGUF reader v2/v3]
        MEM[Memory budget, residency cache, pressure]
        SRC[Tensor sources: single-file / multi-shard]
        HF[HF search + downloader]
        HW[Windows telemetry: CPUID, memory, storage IOCTL]
    end
    LLAMA[(pinned llama.cpp / ggml<br/>built by scripts/build-native.ps1)]
    DISK[(GGUF files on disk<br/>obtained by the user)]
    HFNET[(huggingface.co)]

    UI --> HTTP
    WEB --> HTTP
    API_CLIENT --> HTTP
    HTTP --> STATE --> SEL
    SEL --> NAT --> LLAMA
    SEL --> STR --> LLAMA
    STR --> SRC --> MEM
    NAT --> DISK
    GGUF --> MAP --> STR
    HTTP --> HF --> HFNET
    STATE --> HW
```

Rust/FFI boundary: all `unsafe` is confined to Win32 calls
(`src/hardware/windows.rs`), the aligned buffer pool, and the GGML FFI
wrappers (`src/inference/native.rs`, `native/*.c`), each with SAFETY
comments. Checked arithmetic is required for offsets, sizes, and shapes.

## Interface

The Slint desktop dashboard (software-rendered for legacy GPUs), plus a web
UI serving the same information. Captures from the current build on the
development host (model unloaded; temperature shown unavailable because the
platform exposes no sensor — by design):

![ZOE overview (dark)](docs/images/overview-dark.png)

![ZOE model registry](docs/images/models.png)

![ZOE performance and telemetry](docs/images/performance.png)

![ZOE overview (Arabic, RTL)](docs/images/overview-arabic.png)

<details>
<summary>More screens (light theme, AI test, memory, API, settings)</summary>

![ZOE overview (light)](docs/images/overview-light.png)

![ZOE AI test](docs/images/ai-test.png)

![ZOE memory and storage](docs/images/memory.png)

![ZOE API and connections](docs/images/api.png)

![ZOE settings](docs/images/settings.png)

</details>

## 6. Supported hardware

- **Verified:** Windows 10/11 x86_64, MSVC toolchain, Intel Core
  i7-2620M-class CPU (2 cores / 4 threads) with AVX and **without**
  AVX2/FMA/F16C/BMI2, ~6–8 GB RAM, SATA SSD, Intel HD 3000-class graphics
  (Slint software renderer).
- The CPUID probe at runtime is authoritative for feature detection; the
  native llama.cpp libraries are built with AVX-only flags by
  `scripts/build-native.ps1`. Hosts with AVX2+ are expected to work but are
  not yet a verified configuration.
- Storage type (SSD/HDD) is detected at runtime via IOCTL; HDD behaviour is
  implemented (classification) but **not yet measured** — no HDD throughput
  claims are made.

## 7. System requirements

- Windows 10 or 11, 64-bit
- Rust toolchain (developed and tested with Rust 1.95.0 on MSVC; a formal
  MSRV has not been established yet)
- MSVC Build Tools and CMake (only for building the pinned llama.cpp
  libraries via `scripts/build-native.ps1`)
- A GGUF model file obtained separately under its own license (see
  Installation). ZOE redistributes no weights.
- Low-memory builds: use `-j 1` (see below). The repository pins
  `jobs = 1` in `.cargo/config.toml`.

## 8. Installation

```powershell
git clone https://github.com/ZX-engine/zoe.git
cd zoe
```

### Build the pinned native libraries (required for inference)

ZOE's inference backends execute on ggml kernels from a pinned llama.cpp
checkout (tag `b9999`). The checkout is **not** vendored in this repo;
fetch and build it once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-native.ps1
```

This downloads the pinned commit, verifies it, and builds static
AVX-only libraries under `third_party\llama.cpp\build\`. Without this step
the Rust build still succeeds but inference reports unavailable (the build
script emits a warning). `ZOE_LLAMA_DIR` can point at an existing checkout;
`ZOE_SKIP_NATIVE=1` forces the no-native build.

### Get a model

Download a GGUF file (for example a Qwen2.5 instruct Q4_K_M build) from its
publisher under that model's license, and place it anywhere local, e.g.
`models\qwen2.5-0.5b-instruct-q4_k_m.gguf` (`models/` is gitignored).
The Hugging Face downloader in the UI/API can also fetch models into a
folder you choose; >1B-parameter imports are gated by policy (see
`docs/INSTALLATION.md`).

## 9. Build instructions

```powershell
cargo build -j 1                 # debug build (single job: low RAM)
cargo build --release -j 1       # release build
cargo test -j 1 -- --test-threads=1
```

## 10. Getting started

```powershell
cargo run -j 1
# or, after a release build:
target\release\zoe.exe
```

The server listens on `http://127.0.0.1:8080` (loopback; admin routes are
guarded to loopback callers) and opens the desktop dashboard. Import a
model from the UI or via the API, then load it.

Runtime context override (memory-constrained hosts) — sets the KV-cache
context window without touching the model file; accepted range 128–32768,
unset keeps the model's trained context:

```powershell
$env:ZOE_CONTEXT_LENGTH = "2048"
target\release\zoe.exe
```

The effective value is reported as `model_runtime.context_length` by
`GET /api/status`.

## 11. GGUF model loading

1. ZOE parses the GGUF header/metadata/tensor inventory (v2/v3 only) and
   fingerprints the file.
2. An architecture adapter (Qwen2 / Llama / generic) plus the execution-map
   compiler produce a validated execution map (tensor groups in dependency
   order). Multi-shard sets are supported by the map compiler on an
   experimental basis.
3. Import policy (`src/model/policy.rs`) gates size classes before a model
   becomes loadable; see `docs/INSTALLATION.md`.

## 12. API usage

OpenAI-compatible subset (non-streaming):

```powershell
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"<model-id>\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
```

If no model is loaded or no backend is compiled, chat requests fail
explicitly (`503 inference_unavailable` / structured errors) — ZOE never
fabricates tokens. Admin/telemetry routes: `GET /health`, `GET /api/status`,
`GET /api/telemetry`, `GET/POST /api/settings`,
`POST /api/models/import`, `POST /api/models/{id}/load`,
`POST /api/runtime/unload`, `GET /metrics`. Full table:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#api-surface).

## 13. Configuration

- `config/api.toml`, `config/memory.toml`, `config/runtime.toml` — static
  defaults (loopback bind, AVX requirements).
- Persisted runtime settings: `data/runtime-settings.json` (created at
  runtime; gitignored), editable via `/api/settings`.
- Environment: `ZOE_CONTEXT_LENGTH` (above), `ZOE_LLAMA_DIR`,
  `ZOE_SKIP_NATIVE` (build time).

## 14. Tensor streaming

The streaming backend plans tensor groups from the execution map, reads
group bytes from disk (`seek_read`) into a bounded buffer pool, executes
each Qwen2 layer on ggml kernels with caller-owned buffers and a custom KV
layout, and evicts groups under a resident byte budget (LRU residency
cache). A vocab-only llama model handle is loaded solely to reuse the
GGUF's exact tokenizer, chat template, and EOS tokens. Measured behaviour
and its limits are documented in the development Phase-4 records
(Phase-4 trace: 26 groups, ~2.12 GB read from disk for 8 greedy tokens,
output byte-identical to native; peak resident ~199 MB at ctx 1024).

## 15. Memory management

- Dynamic memory budgeting from live OS telemetry (free RAM, pressure
  hysteresis thresholds) decides residency budgets and can refuse/window
  work instead of thrashing.
- KV-cache size is computed from context length before allocation;
  `ZOE_CONTEXT_LENGTH` lets constrained hosts trade context for RAM.
- Native (mmap) path: page-cache residency is OS-managed; ZOE does not
  claim residency control there. This distinction is documented, not hidden.

## 16. Benchmarks

Historical, single-host measurements (not general performance claims;
full tables in the linked reports):

- **Phase 3 soak (2026-11-24):** 3600 s, ctx 1024, 1464/1464 HTTP 200,
  0 inference errors, mean latency 2452 ms (max 73 727 ms), working set
  24 → 455 MB. Full 32768-context self-test failed on the 6 GB host and is
  disclosed as such. (Development Phase-3 records.)
- **Phase 4 streaming trace (2026-11-28):** ctx 1024, resident 192 MiB,
  8 greedy tokens byte-identical between streaming and native; one
  same-run comparison showed streaming 16.4 s vs native 108.8 s — a single
  run, explicitly not a general claim. (Development Phase-4 records.)
- **Phase 5 14B attempt (2026-12-06):** correct partial execution (1–2 real
  tokens, TTFT ~133 s), then blocked at ~130 s of a planned 1800 s window
  by critical memory pressure; resident budget held, 0 engine errors.
  (Development Phase-5 records.)

No claim is made that ZOE is faster than llama.cpp, Ollama, or any other
engine. Fair, reproducible comparisons are future work (see Roadmap).

## 17. Known limitations

- Windows x86_64 only (verified). No Linux/macOS build is claimed.
- >1B-parameter / multi-shard streaming: experimental, currently blocked
  by an indivisible ~609 MiB output-head group vs. available RAM on the
  test host. 14B is **not** validated.
- `stream:true` (SSE) is unsupported (`400`).
- Stochastic sampling has no seeded-distribution equivalence tests yet.
- Hugging Face downloader has no automated tests yet.
- CPU temperature is never reported (no sensor API on this platform —
  shown as unavailable).
- HDD throughput behaviour is unmeasured.
- Native libraries must be built separately (Installation); missing
  libraries degrade to an unavailable backend with a build warning.
- Binary releases: none distributed yet. Slint license election must be
  recorded before binary redistribution (see `THIRD_PARTY_NOTICES.md`).

## 18. Security considerations

See [SECURITY.md](SECURITY.md). Highlights: the server binds to loopback
by default and admin routes are loopback-guarded; Hugging Face tokens are
accepted per-request and sent as a Bearer header, never persisted by ZOE
(do not commit tokens or model files — both are gitignored); model files
are untrusted input and GGUF parsing includes corruption-rejection tests,
but treat downloaded models with the same caution as any native binary
format. Report vulnerabilities privately per SECURITY.md.

## 19. Roadmap

See [ROADMAP.md](ROADMAP.md). Near term: reproducible clean-clone builds
(native path included), HF downloader tests, seeded sampler equivalence,
chunked output-head execution for >1B models, interactive UI
revalidation, an 80-hour soak, and a first tagged alpha release with
checksums.

## 20. Contributions

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
Key engineering rules (honest telemetry, tested changes, `-j 1` builds on
low-memory hosts) are summarized in [CONTRIBUTING.md](CONTRIBUTING.md).

## 21. License

Apache-2.0. See `LICENSE`, `NOTICE`, and `THIRD_PARTY_NOTICES.md`
(llama.cpp/ggml MIT; Slint tri-license status; Rust crate licenses).
Model weights are not part of this project and keep their own licenses.
