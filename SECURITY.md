# Security Policy

## Supported versions

ZOE is pre-1.0 (alpha). Security fixes are applied to the latest
`main` development snapshot; tagged releases will list supported versions
here once they exist.

## Reporting a vulnerability

Please report vulnerabilities privately to the maintainer (`@ZX-engine` on
GitHub — open a private vulnerability report via the repository's
**Security** tab if available, or contact the maintainer through the
GitHub profile). Do not open a public issue for security reports, and do
not include tokens, keys, model files, or private paths in reports.

Include: affected version/commit, platform, reproduction steps, and the
impact you observed. You will receive an acknowledgement; timelines depend
on maintainer availability (single-maintainer project).

## Security model and hardening notes

- The HTTP server binds to loopback (`127.0.0.1:8080`) by default;
  administrative routes are guarded to loopback callers. Do not expose the
  port beyond loopback without putting authenticated TLS termination in
  front of it — the API itself has no authentication.
- Hugging Face tokens, if used, are supplied per request and sent as an
  `Authorization: Bearer` header. ZOE does not persist them. Never commit
  tokens, `.env` files, or model files (all gitignored); use a token scoped
  to the minimum permissions you need and rotate it if it ever appears in
  logs or history — deleting a file does not revoke a committed secret.
- GGUF model files are untrusted input. ZOE includes corruption-rejection
  tests for malformed files, but a malicious model file should be treated
  with the same caution as any complex native format: run ZOE in an
  environment whose loss you can tolerate when trying untrusted models.
- The native shims execute third-party ggml/llama.cpp kernels built from a
  pinned, verified fetch (`scripts/build-native.ps1`); keep that pin
  reviewable — do not point `ZOE_LLAMA_DIR` at untrusted trees.
