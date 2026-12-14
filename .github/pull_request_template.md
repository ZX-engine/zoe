## Summary

<!-- What changed and why (engineering reason). -->

## Evidence

<!-- Paste exact commands and exit codes. Do not claim results you did not run. -->

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy -j 1 --all-targets -- -D warnings`
- [ ] `cargo test -j 1 -- --test-threads=1`
- [ ] `cargo build --release -j 1` (if the change touches buildable code)

Test environment (if measured): CPU / RAM / OS / model + quantization + checksum / context / threads:

## Honesty checklist

- [ ] No fabricated inference output, metrics, temperatures, or benchmark numbers
- [ ] Untested functionality is not described as complete/verified
- [ ] No model weights, tokens, `.env` files, or absolute local paths included
- [ ] AI assistance, if meaningfully used, is disclosed below
