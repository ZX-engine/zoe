# Changelog

All notable changes to ZOE are recorded here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) once a first tagged release
exists. Entries before the first tag are reconstructed from the project's
development records and Git history.

## [Unreleased]

### In progress

- Pre-release hardening for a first tagged alpha: reproducible native
  build, HF downloader tests, seeded sampler equivalence tests,
  documentation reconciliation. See ROADMAP.md.

## [0.1.0] — not yet tagged (development snapshot)

State at the pre-release freeze (2026-12-14), from development records:

### Added

- GGUF v2/v3 parsing, tensor inventory, corruption rejection (Phase 3).
- Native llama.cpp backend via C shim (pinned b9999, AVX-only static build).
- ZOE-managed streaming backend for Qwen2 (disk-backed tensor groups,
  bounded residency cache, custom KV layout) with greedy output verified
  byte-identical to native on Qwen2.5-0.5B (Phase 4).
- OpenAI-compatible API subset, settings, admin/telemetry routes, metrics.
- Windows telemetry (CPUID, memory, storage IOCTL) with honest unavailable
  reporting.
- Execution-map compiler/validator; model registry and import policy.
- Desktop (Slint, software renderer) and web administrative UIs; en/ar
  localisation catalogue.
- Hugging Face search/download backend (implemented; automated tests pending).
- Multi-shard execution-map support (experimental; see Known limitations).

### Known limitations at this snapshot

- Multi-shard >1B streaming blocked by memory pressure (14B not validated).
- SSE streaming unsupported; stochastic sampling equivalence unproven.
- Windows x86_64 only verified; no binary distribution yet.
