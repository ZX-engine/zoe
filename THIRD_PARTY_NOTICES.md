# Third-Party Notices

ZOE is original work by ZX, licensed under the Apache License, Version 2.0
(see `LICENSE`). This file records attribution for third-party components.
Third-party components remain under their own licenses below; ZOE's license
does not relicense them.

## llama.cpp / ggml (native inference kernels, fetched at build time)

ZOE does not vendor llama.cpp source in this repository. `scripts/build-native.ps1`
fetches a pinned llama.cpp release (tag `b9999`, commit
`47c786924ad1ab7e91da2cdc72fcdb563780c2bd`), verifies it, and builds it
statically. The fetched tree carries its own license file
(`third_party/llama.cpp/LICENSE` after fetching):

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

llama.cpp also bundles `nlohmann/json.hpp` (MIT License, Copyright (c)
2013-2023 Niels Lohmann) under `licenses/LICENSE-jsonhpp` in the fetched tree.

## Slint (desktop UI framework)

ZOE depends on Slint 1.19 (`slint` and `slint-build` crates). Slint is
available under a choice of licenses: `GPL-3.0-only` OR
`LicenseRef-Slint-Royalty-free-2.0` OR `LicenseRef-Slint-Software-3.0`
(see the Slint project's licensing terms).

Status for ZOE: this repository is a source release. **No binary containing
Slint is distributed by ZOE yet.** Before any binary redistribution, the
maintainer must record an explicit Slint license election (royalty-free or
Software license eligibility, or GPL-3.0 compliance for the combined work)
and ship the corresponding license texts. Building ZOE from source for your
own use puts your use of Slint under the election you choose with Slint.

## Rust crates (direct dependencies)

License expressions below are taken from each crate's package metadata
(`cargo metadata`, graph pinned by `Cargo.lock`, 573 packages including
transitive and platform-specific dependencies). Each crate remains under
its stated license; see `Cargo.lock` for the exact resolved graph and each
crate's own LICENSE files in the Cargo registry cache.

| Crate | License (SPDX expression) |
|---|---|
| tokio | MIT |
| axum | MIT |
| tower | MIT |
| tower-http | MIT |
| serde | MIT OR Apache-2.0 |
| serde_json | MIT OR Apache-2.0 |
| toml | MIT OR Apache-2.0 |
| chrono | MIT OR Apache-2.0 |
| tracing | MIT |
| tracing-subscriber | MIT |
| thiserror | MIT OR Apache-2.0 |
| slint / slint-build | GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0 OR LicenseRef-Slint-Software-3.0 (see above) |
| raw-window-handle | MIT OR Apache-2.0 OR Zlib |
| windows-sys | MIT OR Apache-2.0 |
| byteorder | Unlicense OR MIT |
| sha2 | MIT OR Apache-2.0 |
| hex | MIT OR Apache-2.0 |
| cc (build) | MIT OR Apache-2.0 |
| http-body-util (dev) | MIT |

## Model weights

ZOE does not redistribute model weights. GGUF model files (for example
Qwen2.5 models) are obtained by the user separately, remain under their
own model licenses/terms, and are excluded from this repository
(`*.gguf` is gitignored). See `docs/INSTALLATION.md`.
