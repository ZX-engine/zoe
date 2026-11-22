# ADR-0002: Single-Package Monolithic Rust Architecture

## Status
Accepted

## Context
The project specification requires:
- The entire ZOE application in one self-contained project root and one Rust Cargo package.
- Use Rust modules rather than multiple microcrates, separate crates, or microservices.
- Low build memory footprint on a machine with 2 cores and 6GB RAM.

Multiple crates in a Cargo workspace increase link-time memory, generate duplicate metadata, and introduce unnecessary serialization and compilation boundaries for a local runtime process.

## Decision
ZOE is structured as a single Cargo package (`zoe`) with a cohesive module hierarchy:
- `app`: Application state container and lifecycle coordinator.
- `core`: Shared domain types, error handling, readiness models.
- `hardware`: Windows API hardware telemetry and resource monitoring.
- `formats`: File format parsers, starting with GGUF binary inspection.
- `architecture`: Model architecture definitions and tensor role mapping.
- `mapping`: Execution map compiler, residency group planner, and validation.
- `memory`: Memory budget calculation, pressure tracking, and residency states.
- `streaming`: Weight streaming planner, bounded buffers, prefetching interfaces.
- `inference`: Inference backend abstraction and explicit unavailable backend.
- `kv_cache`: KV cache sizing, memory budgeting, and configuration.
- `model`: Model descriptor, cryptographic fingerprinting, and registry persistence.
- `api`: Axum-based OpenAI-compatible HTTP server and administrative endpoints.
- `ui`: Slint administrative desktop UI.

Concurrency constraint:
- Cargo build concurrency is locked to 1 (`[build] jobs = 1` in `.cargo/config.toml`) to prevent out-of-memory errors during compilation on the 6GB host.

## Consequences
- Single binary output (`zoe.exe`).
- Simplified dependency graph with deterministic compilation.
- Fast sequential compilation under strict memory limits.
