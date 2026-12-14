# ZOE Roadmap

Honest roadmap: items move to "verified" only with tests/reports on a
recorded environment. Dates are not promised; order reflects dependency.

## Near term (alpha hardening)

- [ ] Reproducible clean-clone build including the pinned native libraries
      (fetch + verify + AVX-only static build in a fresh directory), and a
      loud, documented failure or feature gate when native libs are missing.
- [ ] Hugging Face downloader test coverage (mock HTTP), token-never-logged
      audit, loopback-admin coverage check on all mutating `/api/hf/*` routes.
- [ ] Seeded stochastic-sampler equivalence tests (streaming vs native).
- [ ] Interactive desktop UI revalidation of the solid-design redesign.
- [ ] Fix documentation/code contradictions inherited from phase reports;
      formal MSRV determination.
- [ ] First tagged alpha release (source) with SHA-256 checksums and
      recorded known limitations. No binaries until the Slint license
      election is recorded (see THIRD_PARTY_NOTICES.md).

## Medium term (multi-shard streaming)

- [ ] Chunked output-head execution so no single tensor group exceeds the
      resident budget (current >1B blocker: ~609 MiB indivisible group).
- [ ] Re-run the multi-shard 14B soak (1800 s window) after the chunked-head
      fix; publish results including failures.
- [ ] 80-hour soak run (`docs/soak/80-hour-test-plan.md`) on the test host.
- [ ] HDD throughput measurement on an HDD host (currently SSD only).
- [ ] Fair, reproducible comparison methodology vs llama.cpp on identical
      models/settings (no superiority claims until then).

## Longer term

- [ ] SSE token streaming for `/v1/chat/completions`.
- [ ] KV-cache reuse/persistence improvements across requests.
- [ ] Verified AVX2+ host builds and CI matrix once a second platform is
      actually exercised (no platform claims without evidence).
- [ ] Binary releases with the recorded Slint election and checksums.
