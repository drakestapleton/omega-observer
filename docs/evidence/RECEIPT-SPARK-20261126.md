# DGX Spark Hardware Receipt — `omega-observer` (`UOR-Foundation/uor-matmul` + VerdantUI Observer)

- **Date (UTC):** `2026-11-26T21:27:46Z`
- **Host:** `spark-b87b` (`NVIDIA DGX Spark`, `Linux 7.0.0-1019-nvidia aarch64`, Grace Cortex-X925 CPU 5 pinned via `taskset -c 5`)
- **Evidence Class:** `MEASURED_DGX_SPARK_GRACE_A64`
- **Pinned `seed/out/omc` SHA-256:** `85b84c6de85083e4d9d2368015c1ddcab3d863aada922be0e63d774dddf23134`
- **Upstream `UOR-Foundation/uor-matmul` Commit:** `2932286c4ff2718b8e100c4a192df23457b25108`
- **Rust Toolchain:** `rustc 1.98.1` (`RUSTFLAGS="-C target-cpu=native"`, `uor_available_i8_kernels=5`, `#![forbid(unsafe_code)]` in `omega-uor-adapter`)
- **Worker Determinism (3-way identical `OP_SELF_TEST` stdout SHA-256):**
  - `omega-uor-worker-linux-aarch64` (`12 KB`, 2× fixpoint `353b91be7bacc54df255ae4c109686aeebcd524f206d0b893a1b1f3b22b4ffd1`): `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7`
  - `omega-uor-worker-macos-arm64` (`44fa8c04c5c7fad97592126cae3e390c2ef5da418aab72c6ff6d9320cf0dc62d`): `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7`
  - `omega-uor-worker-linux-x86_64` (`76 KB`, `eea2fff125c02bb0585cdeb6979bc46f46bcad93dbec2f3867edb2c95a1562f3`, via `qemu-x86_64`): `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7`
- **VerdantUI Observer Prism (`verdant-prism/omega-play-observer.holo`):**
  - Schema: `verdant-ui/holo/1`
  - Canonical Prism Digest: `sha256:3a8551b3a22f57537fb0a6e5bae9eb29404d0e9b06bd27038ed5609830322299`
  - File SHA-256: `0a6d4bfc6b5eada0e11231cc397d63898f03a7a4d2c29afc6d0eddc001bdba02` (`41,512 bytes`)
- **Gate Verdict:** `OMEGA_UOR_MATMUL_CD22 PASS` (`9/9` paired shapes bit-exact, `forbid_unsafe=true`, `refusal_alive=true`)
- **Raw JSON:** `docs/evidence/uor_matmul_omega_spark_results.json`
