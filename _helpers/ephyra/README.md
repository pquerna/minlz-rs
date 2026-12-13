# Ephyra property-based testing harness

Standalone [Ephyra](https://github.com/datadog-labs/ephyra) property-based testing harness for `minio-minlz` covering native CPU tiers (AVX-512, AVX2, Generic/Go), the clean-room `reference::decode_simd_block_strict` oracle, and a live V8 `wasm32+simd128` differential oracle (`wasm-oracle`, built with `debug-assertions` and `overflow-checks` enabled).

## Running

```bash
# 1. Build the wasm32+simd128 oracle (debug assertions + overflow checks on)
(cd _helpers/ephyra/wasm-oracle && \
  RUSTFLAGS='-C target-feature=+simd128' cargo build --release --target wasm32-unknown-unknown)

# 2. Run the Ephyra suite
(cd _helpers/ephyra && cargo test --release -- --test-threads=1)
```

With LLVM coverage feedback (filtering to `minlz`):

```bash
(cd _helpers/ephyra && \
  RUSTFLAGS='-C instrument-coverage' EPHYRA_COVERAGE_FILTER=minlz \
  cargo test --release -- --test-threads=1 --show-output)
```

Multi-seed / extended runs:

```bash
(cd _helpers/ephyra && EPHYRA_SEED=20261213 EPHYRA_TESTS=2500 cargo test --release -- --test-threads=1)
```
