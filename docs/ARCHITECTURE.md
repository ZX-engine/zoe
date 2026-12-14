# ZOE Architecture

This document describes the implementation as it exists in this repository.
Status claims below are distilled from the project's recorded development
measurements on the development host. Where older development documents
conflict with current code, the code and this document win; known stale
claims are listed under [Documentation debt](#documentation-debt).

## Module map

Single Rust package `zoe` (see `src/lib.rs`):

| Module | Responsibility |
|---|---|
| `core` | Domain types (`ModelId`, `TensorName`, `ByteSize`), typed errors |
| `formats/gguf` | GGUF v2/v3 header, metadata, tensor inventory |
| `architecture` | Qwen2 / Llama / generic-transformer adapters (name-based) |
| `mapping` | Execution-map compiler, schema, validator, persistence |
| `model` | Descriptors, fingerprinting, import policy, JSON registry |
| `hardware` | CPUID feature detection; Win32 memory/storage telemetry (IOCTL media classification) |
| `memory` | Memory budgeting, pressure hysteresis, telemetry service, LRU weight residency cache |
| `streaming` | Weight sources (single/multi-shard), planner, bounded buffer pool, prefetch |
| `kv_cache` | KV-cache byte budgeting from context length |
| `inference` | Backend trait, selecting backend (no silent fallback), lifecycle/cancellation, native FFI wrapper, streaming executor + own sampler |
| `api` | Axum routes (OpenAI-compatible subset, admin, HF, metrics, static web UI) |
| `app` | App state, persisted runtime settings, metrics, `ZOE_CONTEXT_LENGTH` override |
| `hf` | Hugging Face search/info/download over raw WinHttp (caller-supplied Bearer token, never persisted) |
| `ui` | Slint desktop controller, en/ar string catalogue, preferences, view state |

Native code (`native/`): two hand-written C shims over pinned
llama.cpp/ggml APIs — `zoe_llama_shim.c` (opaque model/context handle, chat
template via `llama_chat_apply_template`, tokenizer via `llama_tokenize`,
sampler chain, per-request KV clear) and `zoe_stream_shim.c` (Qwen2 layer
execution on ggml kernels with caller-owned buffers, vocab-only handle for
exact tokenizer/template reuse, custom KV layout).

Build integration (`build.rs`): compiles both shims with `cc` and links the
prebuilt static ggml/llama libraries found under
`third_party/llama.cpp/build/**` when present; sets
`cfg(zoe_native_available)`. Env overrides: `ZOE_LLAMA_DIR`,
`ZOE_SKIP_NATIVE`. Without prebuilt libraries the build succeeds with a
warning and the inference backend reports unavailable — see Roadmap for the
planned loud-failure/feature-gate improvement.

## Execution model

1. Import: GGUF is parsed and fingerprinted; import policy gates size
   classes (≤1B test-stage policy in the committed code; a fingerprint-scoped
   14B authorization exists in the freezing snapshot and is documented as
   experimental in the Phase-5 report).
2. Map: the compiler partitions tensors into dependency-ordered groups and
   the validator checks the map before any load.
3. Execute (one of, chosen explicitly — never silently downgraded):
   - *Native/mmap*: llama.cpp loads and runs the model; residency is
     OS page-cache managed.
   - *Streaming*: ZOE owns group buffers and the KV cache; weights are
     `seek_read` from disk per group, executed layer-by-layer on ggml
     kernels, evicted under the resident byte budget. Greedy equivalence
     with native was verified for Qwen2.5-0.5B (Phase 4).
4. Sampling: native uses llama.cpp's sampler chain; streaming uses ZOE's own
   sampler (temp≤0 ⇒ greedy, top-k/top-p truncation, xorshift RNG). Only
   greedy equivalence is verified (see status table).

## API surface

| Route | Purpose |
|---|---|
| `GET /health` | Health/readiness |
| `GET /v1/models`, `GET /v1/models/{id}` | OpenAI-compatible model listing/details |
| `POST /v1/chat/completions` | Chat completions (non-streaming; `stream:true` ⇒ 400) |
| `GET /api/status` | Full admin status incl. live memory budget, effective context length |
| `GET /api/telemetry` | Live hardware metrics (honest `N/A` where unavailable) |
| `GET/POST /api/settings` | Runtime settings (persisted atomically) |
| `POST /api/models/import` | Import a local GGUF by path |
| `POST /api/models/{id}/load`, `POST /api/runtime/unload`, `POST /api/runtime/shutdown` | Model lifecycle |
| `GET /api/hf/search`, `GET /api/hf/model`, `POST /api/hf/download`, `GET /api/hf/downloads`, `POST /api/hf/downloads/{id}/cancel|pause|resume` | Hugging Face flows |
| `GET /metrics` | Counters/latency metrics |
| `GET /`, `GET /ui/*` | Web administrative UI (static) |

Admin routes are loopback-guarded; the server binds loopback by default.

## Feature status (evidence)

| Feature | Status | Evidence |
|---|---|---|
| GGUF parsing v2/v3 | Verified (Qwen2 scope) | synthetic + corruption-class tests; real 0.5B inventory in development records |
| Tensor streaming (0.5B) | Verified | Phase-4 development trace: byte-identical greedy output vs native, ~2.12 GB disk reads, peak resident ~199 MB @ ctx 1024 |
| Multi-shard >1B streaming | Experimental / blocked | Phase-5 development records: blocked ~130 s/1800 s by memory pressure; 0 engine errors |
| Memory residency cache | Verified (components) | LRU/byte-accounting tests; live residency-integrity test (ignored, needs model) |
| KV cache | Verified @0.5B, ctx ≤1024 soaks | budget unit tests; cross-request isolation live test; 3600 s development soak |
| Tokenizer / chat templates | Implemented, not fully verified | delegated to llama.cpp; live prompt/token counts only; no dedicated unit tests |
| Sampler | Greedy verified; stochastic unverified | determinism ×3 (native greedy); no seeded-distribution tests |
| Model registry | Verified (basic) | API + import-policy tests |
| HF integration | Implemented, unverified | no automated tests; no recorded live download in reports |
| OpenAI-compatible API | Verified (subset) | 21 API tests; 1464-request soak 100% HTTP 200 |
| CPU feature detection | Verified (test host) | runtime CPUID; AVX yes, AVX2/FMA/F16C/BMI2 no on i7-2620M |
| Native execution | Verified when libs built | live development tests on real 0.5B; pinned b9999 AVX-only build |
| Windows compat | Verified Win10/11 x86_64 MSVC | Win32 telemetry, Slint software renderer; other OSes unsupported |
| Desktop UI | Implemented; redesign pending interactive revalidation | earlier real-click pass (old UI); fast UI tests for redesign; desktop revalidation blocked non-interactively during development |
| SSE streaming | Unsupported by design | explicit 400 |
| CPU temperature | Unsupported | always `None`; UI shows unavailable |
| 80-hour soak | Planned | plan document only; not run |

## Documentation debt

Known stale claims in older development documents (not shipped with this
repository; summarized here so readers are not misled): early texts
describe an unavailable inference stub (superseded by later runtime work);
an early backend-integration note predates the cc-shim FFI; an early 14B
readiness note predates the Phase-5 attempt; the Aurora UI direction is
superseded by the solid redesign; one Phase-4 timing pair (16.4 s streaming
vs 108.8 s native) is a single run and explicitly not a general claim. An
early ADR's English-only UI rationale predates the shipped ar/en catalogue.
