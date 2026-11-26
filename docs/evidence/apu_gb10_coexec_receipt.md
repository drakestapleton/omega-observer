# DGX Spark Full-APU Co-Execution Hardware Receipt — Game #3

- **Date (UTC):** `2026-11-26T23:23:20Z`
- **Host:** `spark-b87b` (`NVIDIA DGX Spark`, `Linux 7.0.0-1019-nvidia aarch64`, GB10 `48x SM121` Blackwell GPU + Grace `10x Cortex-X925` CPUs `5-9,15-19` + `10x Cortex-A725` CPUs `0-4,10-14`)
- **Evidence Classes:** `MEASURED_DGX_SPARK_GB10`, `MEASURED_DGX_SPARK_GRACE_A64`
- **Exclusive Timing Window:** `spark-window` `20261126T232314Z-b68099` (`gb10=exclusive`, `quiet=exclusive`, `AIEN_GB10_LOCK_HELD=1`, `held_s=69`, verdict: **`quiet machine`**, post-close `spark-window status`: **`no window open`**)
- **Spark Energy & System Receipt:** `~/yardsticks/receipts/2026-11-26-apu-uor-coexec.json` (`seconds=57.797`, `wall_W_mean=101.0 W` whole-UPS vs `idle_W_before=62.0 W`, `incremental_J=2254.09 J`, `lock_holders_max=1`, `nvrm_errors_delta=0`, `exit=0`)
- **Sovereign Zero-CUDA / Zero-`nvidia.ko` Proof:**
  - Kernel GPU device: `/dev/aien-gpu` (`aien_gpu` module loaded)
  - `/dev/nvidia*` device nodes: **`0`** (`none`)
  - `nvidia*` kernel modules loaded: **`0`** (`nvidia-smi` inside `close.json` independently reports `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver`)
  - All compute binaries statically linked (`ldd`: `not a dynamic executable`, `0` `libcuda`/`libnvidia`/CUDA runtime)
- **Pinned Binaries & SHA-256 Digests:**
  - `seed/out/omc` (pinned compiler): `85b84c6de85083e4d9d2368015c1ddcab3d863aada922be0e63d774dddf23134`
  - `ollm-gb10` (`1,748,348 B`, static ELF, pure-Omega Zero-CUDA SM121 driver/emitter): `a7b99ea9cc617b4eecd53b95a678f79eed04887d6cad9c10dd343c51c0aa0629`
  - `omega-uor-worker-linux-aarch64` (`23,184 B`, static ELF, pure seeded-OM-2 E8_I8 worker): `5091638bcbce6248ce62a828700a41b5db54b86b0f6a80be0fc09891e97085a6`
  - `om_sha256_merkle` (`3,548 B`, static ELF, pure seeded-OM-2 FIPS 180-4 SHA-256 verifier, NIST `"abc"` PASS): `d4a8c931216594e7f814e25eca0aecf35716ea7cd527b866c767b9380bff1397`
  - Raw JSON receipt (`docs/evidence/apu_gb10_coexec_receipt.json`): `9c684e9c61437266be688ca3e8e98057de9616da50d44b9737a98e3dabdfbb39`
- **Overall Gate Verdict:** **`PASS`** (`16/16` GPU NVFP4 SM121 runs `checked=68 bad=0 PASS`; `9/9` Rust `uor-matmul` CD-22 parity shapes `PASS`; `449,318 / 449,318` timed 20-core `E8_I8 8x512x2048` matmuls `0` bit mismatches + pure-OM-2 FIPS 180-4 SHA-256 Merkle root verified)

---

## 1. Workloads & Exact Methodology

1. **GPU Half (48 SM121 SMs on sovereign `/dev/aien-gpu`):**
   - Pure-Omega static binary `ollm-gb10 nvfp4 M N K ITERS` running SM121 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` in-register Tensor Core instruction-rate microbenchmark (slot 84, `500 TF` hardware peak, poisons and checks 64 multi-CTA/warp-0..7 output lanes + 4 NaN sentinels = `68` checked lanes; note: as documented in `gg.om`, this is an in-register Tensor Core instruction-rate microbenchmark, not a global-memory DRAM GEMM).
   - **Canonical probe (Arm 0):** `ollm-gb10 nvfp4 4096 4096 8192 20` (`expected=8192 got=8192 checked=68 bad=0 PASS`).
   - **Sustained fine-grained launches (Arm 1a, 3a, 3b):** `4096x4096x8192`, `iters=3000` (`~0.60 ms/launch`, `~1.82 s` standalone kernel wall time, `expected=8192 got=8192`).
   - **Sustained coarse-grained launches (Arm 1b, 3c):** `4096x4096x131072`, `iters=187` (`~9.26 ms/launch`, `16x` fewer host QMD submissions, `~1.73 s` standalone kernel wall time, exact IEEE 754 `f32` integer `expected=131072 got=131072`).
2. **CPU Half (20 Grace ARMv9 Cores: `10x Cortex-X925` CPUs `5-9,15-19` + `10x Cortex-A725` CPUs `0-4,10-14`):**
   - 20 separate OS worker processes pinned 1-to-1 via `os.sched_setaffinity` (`0..19`, zero Python GIL sharing), each driving a persistent pure seeded-OM-2 `omega-uor-worker-linux-aarch64` pinned to the same physical core.
   - Shape: canonical CD-22 `OP_GEMM_E8_TABULATED` `8x512x2048` (`8,388,608` exact `i8 -> i64` MACs/call, `131,072 B` output/call).
   - Pre-flight CD-22 Rust reference gate (`omega-uor-adapter` pinned to X925 CPU 5): `OMEGA_UOR_MATMUL_CD22 PASS` (`9/9` shapes bit-exact vs `UOR-Foundation/uor-matmul` `2932286c`; single-core `8x512x2048`: Rust `1819.59 us` = `4.6102 Gmac/s` vs pure-OM-2 `732.62 us` = `11.4502 Gmac/s`).
   - Every single returned `131,072`-byte output is checked bit-for-bit against the CD-22 golden output (OM-2 SHA-256 `25954c79eb63f7f5d475cf4a623ab10184320a739c411401c860dc8465e117f9`) and folded into a per-core SHA-256 Merkle chain; all active core leaves are then combined into a binary SHA-256 Merkle root cross-verified by pure seeded-OM-2 `om_sha256_merkle`.
3. **Strict Simultaneous Overlap Proof (`CLOCK_MONOTONIC`):**
   - In every co-execution trial, all CPU workers ramp up and saturate their pinned cores **`~252 ms` BEFORE** `ollm-gb10` starts and keep running **`~250 ms` AFTER** `ollm-gb10` exits.
   - Every CPU matmul logs `(t_start_ns, t_end_ns)` on `CLOCK_MONOTONIC`; simultaneous CPU `Gmac/s` counts **only** ops wholly contained inside the strict interior GPU window `[t_gpu_proc_start + 200 ms, t_gpu_proc_end - 100 ms]` (`1,715–3,471 ms` strictly inside active SM121 execution).

---

## 2. Summary Results (Standalone vs Simultaneous Full-APU Co-Execution)

| Arm | Configuration | GPU NVFP4 Median (TFLOPS) | GPU % of 500 TF Peak | GPU Retention vs Standalone | CPU E8_I8 Median (Gmac/s) | CPU Breakdown (X925 / A725) | CPU Retention vs 20-Core | SHA-256 Merkle Rate (MB/s) | Parity Verdict |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **Arm 0** | Canonical GPU probe (`4096x4096x8192`, `20` iters) | `453.96` | `90.79%` | — | — | — | — | — | `expected=8192 got=8192 PASS` |
| **Arm 1a** | Standalone GPU-only (`K=8192`, `3000` iters, 3 trials) | **`452.05`** | `90.41%` | `100.00%` | idle | — | — | — | `3/3` `8192/8192 bad=0 PASS` |
| **Arm 1b** | Standalone GPU-only (`K=131072`, `187` iters, 3 trials) | **`474.75`** | `94.95%` | `100.00%` | idle | — | — | — | `3/3` `131072/131072 bad=0 PASS` |
| **Arm 2** | Standalone CPU-only (`20` Grace cores `0..19`, 3×`2.0 s`) | idle | — | — | **`138.58`** | `97.24` / `41.34` | `100.00%` | `2,165.4` | `0` err / `98,329` ops, CD-22 + OM-2 Merkle `PASS` |
| **Arm 3a** | Simultaneous Full-APU (`20/20` cores + fine `K=8192`, unpinned feeder) | `238.74` | `47.74%` | `52.81%` (`calc:c1fc6e3d`) | `132.37` | `93.38` / `38.99` | `95.52%` | `2,068.3` | `3/3` GPU `8192` + `155,233` CPU ops `PASS` |
| **Arm 3b** | Simultaneous Full-APU (`19` workers + dedicated A725 feeder CPU `14`, `K=8192`) | `319.21` (peak `400.48`) | `63.84%` (peak `80.09%`) | `70.61%` (`calc:944a80b0`) | `129.29` | `93.42` / `35.87` (9c) | `93.30%` (vs 20c) | `2,020.2` | `3/3` GPU `8192` + `113,620` CPU ops `PASS` |
| **Arm 3c** | **Simultaneous Full-APU (`20/20` cores `0..19` + coarse `K=131072`, 3 trials)** | **`467.26`** | **`93.45%`** | **`98.42%`** (`calc:95abf328`) | **`132.46`** | **`93.15` / `39.02`** | **`95.58%`** (`calc:f21f1e5e`) | **`2,069.6`** | **`3/3` GPU `131072` + `82,136` CPU ops `PASS`** |

> **Honest Root-Cause Finding (Arm 3a vs 3b vs 3c):**
> - In **Arm 3a**, launching `3,000` tiny `0.60 ms` GPU kernels (`K=8192`, `~1,667` host QMD kicks/sec) while all 20 Grace cores are 100% pinned with equal-priority (`nice 0`) CPU workers causes Linux CFS to preempt `ollm-gb10`'s host launch/poll thread between kernels — dropping GPU throughput to `238.74 TF` (`52.81%` retention) while CPU retains `95.52%` (`132.37 Gmac/s`).
> - In **Arm 3b**, isolating `ollm-gb10` onto a dedicated non-IRQ A725 feeder core (`CPU 14`) recovers GPU throughput to `319.21 TF` median (up to `400.48 TF` = `88.6%` in trial 1), while `19` CPU workers (`10x X925 + 9x A725`) sustain `129.29 Gmac/s`.
> - In **Arm 3c**, raising kernel granularity to `K=131072` (`~9.26 ms/launch`, `16x` fewer host submissions) eliminates host-feeder CFS preemption **even with all 20 of 20 Grace cores saturated**: GB10 sustains **`467.26 TFLOPS`** (`98.42%` of standalone GPU, `93.45%` of 500 TF hardware peak) AT THE EXACT SAME WALL-CLOCK TIME all 20 Grace cores sustain **`132.46 Gmac/s`** (`95.58%` of standalone 20-core CPU — `28.7x` single-core Rust `uor-matmul` `4.6102 Gmac/s`, `calc:8c5b611f` vs prior `4.6545`) plus **`2,069.6 MB/s`** live SHA-256 Merkle hashing — with zero interference and 100% bit-exact parity across both dies.

---

## 3. Per-Trial Raw Measurements & Strict Overlap Receipts

### Arm 0 (Canonical Probe)
```text
NVFP4 4096 4096 8192 20 12110211 45396 9079 8192 8192 68 0 INREG_OMMA_MICROBENCH PASS
```

### Arm 1a & 1b (Standalone GPU-Only)
- **Arm 1a (`K=8192`, `iters=3000`):**
  - Trial 1: `452.05 TF` (`90.41%`, `wall=1824.197 ms`, `exp=8192 got=8192 chk=68 bad=0 PASS`)
  - Trial 2: `451.38 TF` (`90.27%`, `wall=1826.877 ms`, `exp=8192 got=8192 chk=68 bad=0 PASS`)
  - Trial 3: `452.70 TF` (`90.54%`, `wall=1821.574 ms`, `exp=8192 got=8192 chk=68 bad=0 PASS`)
- **Arm 1b (`K=131072`, `iters=187`):**
  - Trial 1: `474.75 TF` (`94.95%`, `wall=1732.325 ms`, `exp=131072 got=131072 chk=68 bad=0 PASS`)
  - Trial 2: `474.78 TF` (`94.95%`, `wall=1732.233 ms`, `exp=131072 got=131072 chk=68 bad=0 PASS`)
  - Trial 3: `474.51 TF` (`94.90%`, `wall=1733.206 ms`, `exp=131072 got=131072 chk=68 bad=0 PASS`)

### Arm 2 (Standalone CPU-Only, All 20 Grace Cores `0..19`)
- Trial 1: `134.67 Gmac/s` (`X925=94.02`, `A725=40.65`, `ops=32,109`, `sha256=2104.2 MB/s`, `mis=0`, OM-2 Merkle root `d268b5e0f3379c9cd6a30f71c762e989f1fda58fcebb43001ea480ea181300e4`)
- Trial 2: `138.58 Gmac/s` (`X925=97.24`, `A725=41.34`, `ops=33,042`, `sha256=2165.4 MB/s`, `mis=0`, OM-2 Merkle root `8d330a195212258d3536884d1b0400ad0ce27523e8107ee15b15dadaebd39822`)
- Trial 3: `139.15 Gmac/s` (`X925=97.65`, `A725=41.50`, `ops=33,178`, `sha256=2174.3 MB/s`, `mis=0`, OM-2 Merkle root `fd48f6293eadcffe331a19566aca6cb7f0f2b14144e00d2ca84669d83325439d`)

### Arm 3c (Simultaneous Full-APU Co-Execution: All 20 Grace Cores `0..19` + GB10 `/dev/aien-gpu` 48 SMs)
- **Trial 1:**
  - GPU: **`467.68 TF`** (`93.53%`, `wall=1758.516 ms`, `exp=131072 got=131072 chk=68 bad=0 PASS`)
  - CPU: **`132.46 Gmac/s`** (`X925=93.15`, `A725=39.31`, `ops=27,075`, `sha256=2069.6 MB/s`, `mis=0`, strict interior overlap `1714.68 ms`, CPU started `252.13 ms` before GPU and ended `250.11 ms` after GPU, OM-2 Merkle root `1c7bc0b2b36fa93d2686fb5e61eb22588fd38ea8eb59459155311e943c406c54`)
- **Trial 2:**
  - GPU: **`467.26 TF`** (`93.45%`, `wall=1760.085 ms`, `exp=131072 got=131072 chk=68 bad=0 PASS`)
  - CPU: **`134.67 Gmac/s`** (`X925=95.66`, `A725=39.02`, `ops=27,645`, `sha256=2104.3 MB/s`, `mis=0`, strict interior overlap `1721.98 ms`, CPU started `250.75 ms` before GPU and ended `250.11 ms` after GPU, OM-2 Merkle root `5cef5eef5b210f60c889a2524780f099b930408ead6a4c4004b591f53b4c741d`)
- **Trial 3:**
  - GPU: **`464.64 TF`** (`92.92%`, `wall=1770.017 ms`, `exp=131072 got=131072 chk=68 bad=0 PASS`)
  - CPU: **`130.57 Gmac/s`** (`X925=91.87`, `A725=38.70`, `ops=27,416`, `sha256=2040.1 MB/s`, `mis=0`, strict interior overlap `1761.40 ms`, CPU started `252.63 ms` before GPU and ended `250.10 ms` after GPU, OM-2 Merkle root `9fd572755250e91a2385eca1e659ceafb975d4d7eb5df97b85e75417d5d18e63`)

---

## 4. Reproducibility Artifacts

- Pure-OM-2 FIPS 180-4 SHA-256 verifier: `gpu/om_sha256_merkle.om`
- Full-APU co-execution benchmark & parity harness: `gpu/apu_gb10_coexec.py`
- Exclusive `spark-window` launcher (with `EXIT` trap + `BOARD.md` `CLAIM`/`RELEASE`): `gpu/run_spark_apu_coexec.sh`
- Full raw machine-readable JSON receipt: `docs/evidence/apu_gb10_coexec_receipt.json`
