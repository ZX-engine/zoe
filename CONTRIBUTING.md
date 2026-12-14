# Contributing to ZOE

ZOE is developed against real, resource-constrained hardware. Honesty rules
come first: no fabricated inference output, metrics, temperatures, or test
results; never mark untested functionality complete. The full engineering
rules are in [AGENTS.md](AGENTS.md) — please read them before sending a pull
request.

## Setup

- Windows 10/11 x64, Rust (tested with 1.95.0, MSVC), MSVC Build Tools and
  CMake for the native libraries.
- Build the pinned llama.cpp libraries once: `scripts\build-native.ps1`
  (see README.md → Installation).
- Build with one job on low-memory machines: `cargo build -j 1`.
  The repo pins `jobs = 1` in `.cargo/config.toml`.

## Before submitting

Run, and paste the exact results in your PR description:

```powershell
cargo fmt --all -- --check
cargo clippy -j 1 -- -D warnings
cargo test -j 1 -- --test-threads=1
cargo build --release -j 1
```

- Every completed feature requires a test. Tests that need a real model
  file are `#[ignore]`d living tests; the fast suite must pass without any
  model present.
- Keep source in the existing modules; do not add duplicate implementations.
- No `unwrap`/`expect`/indexing panics on paths reachable from user input,
  files, or allocation. Allocation failures return errors. Checked
  arithmetic for offsets, sizes, and shapes.
- All `unsafe` stays confined to the Win32 calls, the aligned buffer pool,
  and the GGML FFI wrappers, with SAFETY comments.
- Never commit model weights (`*.gguf`), tokens, `.env` files, build
  outputs, screenshots of local state, or absolute local paths.
- Do not change expected test results merely to make a test pass, and do
  not remove features to force a build to succeed.

## Pull requests

- One logical change per PR; explain the engineering reason, the test
  evidence (commands + exit codes), and any measured effect. Estimates must
  be labelled as estimates with their inputs.
- Disclose AI assistance meaningfully used, per repo etiquette; the
  maintainer must be able to explain and own the change.

## Conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
