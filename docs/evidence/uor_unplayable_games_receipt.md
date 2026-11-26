# Hardware Receipt — Pure-Omega Unplayable Games vs `UOR-Foundation/uor-matmul` (CD-22 Bit-Exact)

- **Date (UTC):** `2026-11-26T23:17:40Z`
- **Gate Verdict:** `OMEGA_UOR_UNPLAYABLE_GAMES_CD22 PASS` (`100%` bit-exact parity across every shape, every game, both platforms; `#![forbid(unsafe_code)]`; refusal-alive verified)
- **Upstream Reference:** `UOR-Foundation/uor-matmul` commit `2932286c4ff2718b8e100c4a192df23457b25108` (`--release`, `RUSTFLAGS="-C target-cpu=native"`)
- **Pinned `seed/out/omc` SHA-256:**
  - DGX Spark (`linux-aarch64`): `85b84c6de85083e4d9d2368015c1ddcab3d863aada922be0e63d774dddf23134` (2× self-reproducible fixpoint)
  - MacBook M2 (`darwin-arm64`): `68a590c37dfb1ec37a183f0032e02db1570db299266f574f65556edfc70feb9c` (`target a64macos` + ad-hoc `codesign -s - -f`)
- **4-Way `OP_SELF_TEST` Determinism SHA-256:** `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7` (identical across `linux-aarch64`, `linux-x86_64` via `qemu-x86_64`, `omega-uor-x925-linux-aarch64`, and `darwin-arm64`)
- **Raw Machine-Readable JSON:** [`uor_unplayable_games_receipt.json`](./uor_unplayable_games_receipt.json)

## Executive Summary (Wins AND Regressions Reported Honestly)

1. **Game #1 — Pure Seeded-OM-2 `E8_I8` Weight-to-Code Partial-Evaluating JIT (`om/e8_jit_gen.om`):**
   - Reads real `E8_I8` codebook + `W` codes, erases all `0` weights (`36.1%`–`84.7%` erased), factors all `±16`/`±32` weights into pure `ulong` two's-complement bit-shifts (`<< 4`, `<< 5`) and adds/subs with **zero weight RAM** and **zero multiplies** in compute, compiled by pinned `omc` in milliseconds.
   - **DGX Spark Grace X925 (1T vs 1T, CPU 5):** Wins **10/10** shapes, from **1.54×** (`16x128x256` dense) and **1.79×** (`17x128x131` dense) up to **7.33×–7.73×** (dense GEMV) and **11.38×–21.44×** (`75%` zero-code sparse GEMV, `6.29–6.75 us`), with `6.37–143.07 ms` JIT compile time (`144–1,494` calls break-even).
   - **Apple M2 MacBook (1T vs 1T):** Wins **9/10** shapes (**1.35×** to **7.22×**). **Honest regression:** `16x128x256` dense (`0%` zero codes) is **0.50×** (`324.21 us` vs `163.21 us`) because the `371 KB` unpruned straight-line binary spills M2 L1i across 16 rows; at `75%` zero codes (`113 KB`) it flips back to **1.72× faster**.
2. **Game #2A — Optimized Single-Core `omega_uor_worker.om` (OM-2 X18–X26 pinned globals + zero-multiply algebraic E8 slab + stride-1 transposed `W` + 4× unroll, 1T vs 1T):**
   - **DGX Spark Grace X925 (CPU 5):** Beats `--release` LLVM Rust `uor-matmul` even **stateless** on `8x512x2048` (**2.51×**, `730.55 us` vs `1836.64 us`) and `16x512x1024` (**1.80×**, `739.05 us` vs `1331.40 us`); with cached transposed `W`, reaches **14.85 GMAC/s** on `1x1024x4096` (**1.25×**), **2.95×** on `8x512x2048`, **1.94×** on `16x512x1024`, and **1.00×** parity on `17x128x131`. **Honest regression:** stateless `1x1024x4096` is **0.39×** (`907.59 us` vs `351.99 us`) because piping + transposing 512 KB of `W` for `M=1` dominates compute.
   - **Apple M2 MacBook:** Wins `8x512x2048` (**1.31×** stateless / **1.45×** cached) and reaches **1.00×** parity on cached `16x512x1024`. **Honest regressions:** `17x128x131` (`0.62×` stateless / `0.66×` cached) and `1x1024x4096` (`0.17×` stateless / `0.63×` cached) due to Darwin pipe round-trip + M2 NEON/L1d advantage in `uor-matmul`.
3. **Game #2B — Exact Algebraic Merkle Delta-Matmul (`C_new = C_old + ΔA × W^T` for ~10% changed rows, full `A_new` in & full `C_new` out, 1T vs 1T):**
   - Exploits exact integer linearity over `i64` (zero drift, 100% bit-exact parity across consecutive steps mutating different 10% row subsets, with FNV-1a row hashing + byte-exact verification + 8-element block zero-skip + dirty-row `tx` patching).
   - **DGX Spark Grace X925 (1T):** **4.99× to 9.86× faster** than full `uor-matmul::gemm_tabulated` (`46.82–71.51` effective GMAC/s).
   - **Apple M2 MacBook (1T):** **4.11× to 6.72× faster** (`30.68–44.41` effective GMAC/s).
4. **Game #2C — Multi-Core Parallel `E8_I8` & Parallel Merkle Delta (vs 1T `uor-matmul`, concurrency noted explicitly):**
   - **DGX Spark Pure-Omega 10× Grace X925 (`om/omega_uor_x925.om`, native `fork` + `pipefds` + `cpuset` on cores `5-9,15-19`, mask `0xf83e0`):** Reaches **31.59 GMAC/s** (**4.05×** vs 1T `uor-matmul`) on `32x512x2048` cached and **3.04×** on `64x512x1024` stateless. **Honest bottleneck:** on small `M=1` (`1x1024x4096`: **0.54×** stateless / **0.38×** cached) and fast 10%-row Merkle Delta (`32x512x2048`: `675.51 us` 10-core vs `469.24 us` 1-core), fanning out over 9 Linux kernel pipes + cross-cluster wakeups (`5-9` + `15-19`) adds `~400–600 us` IPC overhead that exceeds single-core delta compute.
   - **Apple M2 4× Worker Pool (`OmegaUorPool`, `#![forbid(unsafe_code)]`, 4× M2 P-cores):** Beats 1T `uor-matmul` on all cached full shapes (**1.59×–3.91×**, up to **15.38 GMAC/s**; stateless `1x1024x4096` is `0.94×`) and hits **7.37×–12.25×** (**80.81** effective GMAC/s) on parallel 10%-row Merkle Delta.

## 1. DGX Spark Grace ARMv9 (`MEASURED_DGX_SPARK_GRACE_A64`)

### Game #1 — Pure-Omega `E8_I8` Weight-to-Code Partial-Evaluating JIT (Zero Weight RAM, Zero Multiplies, 1T vs 1T)

| Shape | Zero Codes | Weights Erased | Nonzeros | `uor-matmul` (us) | Omega JIT (us) | Speedup | Compile (ms: gen / omc / sign) | Binary (KB) | Break-Even Calls | Parity |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `17x128x131` | 0% | 36.2% | 10696/16768 | 61.55 | 34.45 | **1.79×** | 23.58 (0.66 / 22.92 / 0.00) | 90.5 | 870 | PASS |
| `17x128x131` | 50% | 67.2% | 5494/16768 | 61.51 | 23.20 | **2.65×** | 15.84 (3.95 / 11.90 / 0.00) | 49.7 | 414 | PASS |
| `17x128x131` | 75% | 84.7% | 2564/16768 | 61.62 | 17.28 | **3.57×** | 6.37 (0.30 / 6.07 / 0.00) | 26.5 | 144 | PASS |
| `1x256x256` | 0% | 36.1% | 41856/65536 | 71.15 | 9.71 | **7.33×** | 91.77 (8.47 / 83.30 / 0.00) | 336.4 | 1494 | PASS |
| `1x256x256` | 50% | 68.3% | 20790/65536 | 71.79 | 7.57 | **9.49×** | 46.10 (4.38 / 41.72 / 0.00) | 171.9 | 718 | PASS |
| `1x256x256` | 75% | 84.3% | 10296/65536 | 71.57 | 6.29 | **11.38×** | 30.51 (7.68 / 22.83 / 0.00) | 89.8 | 468 | PASS |
| `16x128x256` | 0% | 36.1% | 20928/32768 | 88.67 | 57.70 | **1.54×** | 45.26 (3.65 / 41.60 / 0.00) | 172.8 | 1462 | PASS |
| `16x128x256` | 75% | 83.9% | 5264/32768 | 88.86 | 26.78 | **3.32×** | 15.58 (3.69 / 11.89 / 0.00) | 50.3 | 252 | PASS |
| `1x512x256` | 0% | 36.1% | 83712/131072 | 143.28 | 18.53 | **7.73×** | 143.07 (10.18 / 132.89 / 0.00) | 663.4 | 1147 | PASS |
| `1x512x256` | 75% | 84.1% | 20842/131072 | 144.77 | 6.75 | **21.44×** | 21.82 (1.05 / 20.77 / 0.00) | 172.2 | 159 | PASS |

### Game #2A — Single-Core 4×-Unrolled + Zero-Multiply Algebraic E8 Slab (`omega_uor_worker`, 1T vs 1T)

| Shape | `uor-matmul` 1T (us) | Omega Stateless (us) | Speedup (Stateless) | Omega Cached-W (us) | Speedup (Cached-W) | Omega Cached GMAC/s | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `17x128x131` | 61.49 | 65.65 | 0.94× | 61.23 | **1.00×** | 4.66 | PASS |
| `1x1024x4096` | 351.99 | 907.59 | 0.39× | 282.50 | **1.25×** | 14.85 | PASS |
| `8x512x2048` | 1836.64 | 730.55 | 2.51× | 622.39 | **2.95×** | 13.48 | PASS |
| `16x512x1024` | 1331.40 | 739.05 | 1.80× | 687.83 | **1.94×** | 12.20 | PASS |

### Game #2B — Single-Core Exact Algebraic Merkle Delta-Matmul (`C_new = C_old + ΔA × W^T`, ~10% Changed Rows, 1T vs 1T)

| Shape | Changed Rows | `uor-matmul` Full 1T (us) | Omega Delta 1T (us) | Speedup | Eff. GMAC/s | Parity |
|---|---:|---:|---:|---:|---:|---|
| `16x512x1024` | 2/16 (12.5%) | 1331.28 | 135.09 | **9.86×** | 62.10 | PASS |
| `32x512x2048` | 3/32 (9.4%) | 4271.11 | 469.24 | **9.10×** | 71.51 | PASS |
| `64x512x1024` | 6/64 (9.4%) | 3786.37 | 535.70 | **7.07×** | 62.64 | PASS |
| `128x256x1024` | 13/128 (10.2%) | 3576.46 | 716.74 | **4.99×** | 46.82 | PASS |

### Game #2C — Multi-Core Parallel `E8_I8` & Parallel Merkle Delta (vs 1T `uor-matmul`)

| Mode | Shape | Omega Cores | `uor-matmul` 1T (us) | Omega Stateless / Delta (us) | Omega Cached (us) | Speedup vs 1T `uor` | Omega GMAC/s | Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| Parallel Full E8 | `1x1024x4096` | 10x Grace X925 (5-9,15-19) | 360.50 | 672.29 (0.54×) | 961.90 | **0.38×** | 4.36 | PASS |
| Parallel Full E8 | `8x512x2048` | 10x Grace X925 (5-9,15-19) | 1857.87 | 1148.73 (1.62×) | 988.63 | **1.88×** | 8.49 | PASS |
| Parallel Full E8 | `16x512x1024` | 10x Grace X925 (5-9,15-19) | 1343.19 | 684.58 (1.96×) | 969.80 | **1.39×** | 8.65 | PASS |
| Parallel Full E8 | `32x512x2048` | 10x Grace X925 (5-9,15-19) | 4305.24 | 1799.57 (2.39×) | 1062.04 | **4.05×** | 31.59 | PASS |
| Parallel Full E8 | `64x512x1024` | 10x Grace X925 (5-9,15-19) | 3797.18 | 1251.15 (3.04×) | 1966.21 | **1.93×** | 17.07 | PASS |
| Parallel Delta (3/32 rows) | `32x512x2048` | 10x Grace X925 (5-9,15-19) | 4299.84 | 675.51 | — | **6.37×** | 49.67 (eff) | PASS |
| Parallel Delta (6/64 rows) | `64x512x1024` | 10x Grace X925 (5-9,15-19) | 3802.32 | 1175.75 | — | **3.23×** | 28.54 (eff) | PASS |
| Parallel Delta (13/128 rows) | `128x256x1024` | 10x Grace X925 (5-9,15-19) | 3773.62 | 1226.87 | — | **3.08×** | 27.35 (eff) | PASS |

## 2. Apple M2 MacBook (`MEASURED_MACBOOK_M2_ARM64`)

### Game #1 — Pure-Omega `E8_I8` Weight-to-Code Partial-Evaluating JIT (Zero Weight RAM, Zero Multiplies, 1T vs 1T)

| Shape | Zero Codes | Weights Erased | Nonzeros | `uor-matmul` (us) | Omega JIT (us) | Speedup | Compile (ms: gen / omc / sign) | Binary (KB) | Break-Even Calls | Parity |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `17x128x131` | 0% | 36.2% | 10696/16768 | 210.92 | 156.04 | **1.35×** | 205.95 (160.23 / 32.24 / 13.48) | 193.7 | 3754 | PASS |
| `17x128x131` | 50% | 67.2% | 5494/16768 | 208.62 | 106.67 | **1.96×** | 33.88 (3.77 / 17.61 / 12.50) | 113.0 | 333 | PASS |
| `17x128x131` | 75% | 84.7% | 2564/16768 | 211.29 | 78.17 | **2.70×** | 27.01 (2.53 / 12.01 / 12.48) | 80.8 | 203 | PASS |
| `1x256x256` | 0% | 36.1% | 41856/65536 | 137.17 | 54.12 | **2.53×** | 99.13 (5.87 / 82.09 / 11.17) | 693.5 | 1194 | PASS |
| `1x256x256` | 50% | 68.3% | 20790/65536 | 86.42 | 26.21 | **3.30×** | 57.46 (3.37 / 43.13 / 10.96) | 371.0 | 955 | PASS |
| `1x256x256` | 75% | 84.3% | 10296/65536 | 88.71 | 22.38 | **3.96×** | 36.14 (2.67 / 21.34 / 12.12) | 193.7 | 545 | PASS |
| `16x128x256` | 0% | 36.1% | 20928/32768 | 163.21 | 324.21 | **0.50×** | 72.06 (3.44 / 47.24 / 21.38) | 371.0 | N/A (slower) | PASS |
| `16x128x256` | 75% | 83.9% | 5264/32768 | 215.17 | 125.08 | **1.72×** | 27.87 (2.27 / 14.99 / 10.61) | 113.0 | 310 | PASS |
| `1x512x256` | 0% | 36.1% | 83712/131072 | 387.92 | 161.75 | **2.40×** | 173.43 (10.03 / 152.07 / 11.33) | 1354.7 | 767 | PASS |
| `1x512x256` | 75% | 84.1% | 20842/131072 | 318.75 | 44.17 | **7.22×** | 64.23 (4.38 / 48.39 / 11.46) | 371.0 | 234 | PASS |

### Game #2A — Single-Core 4×-Unrolled + Zero-Multiply Algebraic E8 Slab (`omega_uor_worker`, 1T vs 1T)

| Shape | `uor-matmul` 1T (us) | Omega Stateless (us) | Speedup (Stateless) | Omega Cached-W (us) | Speedup (Cached-W) | Omega Cached GMAC/s | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `17x128x131` | 126.83 | 203.33 | 0.62× | 193.29 | **0.66×** | 1.47 | PASS |
| `1x1024x4096` | 504.38 | 2974.50 | 0.17× | 798.21 | **0.63×** | 5.25 | PASS |
| `8x512x2048` | 2126.71 | 1617.50 | 1.31× | 1467.46 | **1.45×** | 5.72 | PASS |
| `16x512x1024` | 1574.00 | 1683.46 | 0.94× | 1573.08 | **1.00×** | 5.33 | PASS |

### Game #2B — Single-Core Exact Algebraic Merkle Delta-Matmul (`C_new = C_old + ΔA × W^T`, ~10% Changed Rows, 1T vs 1T)

| Shape | Changed Rows | `uor-matmul` Full 1T (us) | Omega Delta 1T (us) | Speedup | Eff. GMAC/s | Parity |
|---|---:|---:|---:|---:|---:|---|
| `16x512x1024` | 2/16 (12.5%) | 1579.42 | 273.42 | **5.78×** | 30.68 | PASS |
| `32x512x2048` | 3/32 (9.4%) | 5074.75 | 755.50 | **6.72×** | 44.41 | PASS |
| `64x512x1024` | 6/64 (9.4%) | 4535.62 | 830.50 | **5.46×** | 40.40 | PASS |
| `128x256x1024` | 13/128 (10.2%) | 4423.12 | 1076.46 | **4.11×** | 31.17 | PASS |

### Game #2C — Multi-Core Parallel `E8_I8` & Parallel Merkle Delta (vs 1T `uor-matmul`)

| Mode | Shape | Omega Cores | `uor-matmul` 1T (us) | Omega Stateless / Delta (us) | Omega Cached (us) | Speedup vs 1T `uor` | Omega GMAC/s | Parity |
|---|---|---|---:|---:|---:|---:|---:|---|
| Parallel Full E8 | `1x1024x4096` | 4x worker pool | 433.67 | 462.96 (0.94×) | 272.71 | **1.59×** | 15.38 | PASS |
| Parallel Full E8 | `8x512x2048` | 4x worker pool | 2173.75 | 598.88 (3.63×) | 555.96 | **3.91×** | 15.09 | PASS |
| Parallel Full E8 | `16x512x1024` | 4x worker pool | 1561.67 | 698.62 (2.23×) | 653.54 | **2.39×** | 12.84 | PASS |
| Parallel Full E8 | `32x512x2048` | 4x worker pool | 5383.08 | 3073.33 (1.75×) | 3248.17 | **1.66×** | 10.33 | PASS |
| Parallel Full E8 | `64x512x1024` | 4x worker pool | 4593.17 | 2484.38 (1.85×) | 2482.75 | **1.85×** | 13.52 | PASS |
| Parallel Delta (3/32 rows) | `32x512x2048` | 4x worker pool | 5085.71 | 415.21 | — | **12.25×** | 80.81 (eff) | PASS |
| Parallel Delta (6/64 rows) | `64x512x1024` | 4x worker pool | 4598.67 | 482.58 | — | **9.53×** | 69.53 (eff) | PASS |
| Parallel Delta (13/128 rows) | `128x256x1024` | 4x worker pool | 4371.71 | 593.38 | — | **7.37×** | 56.55 (eff) | PASS |

## Reproduction Commands

```sh
# Build pure seeded-OM-2 binaries with fail-closed omc.lock SHA-256 verification:
#   DGX Spark:
OMEGA_OMC=~/omega-bench-spark/omega-mv/seed/out/omc sh om/build.sh
#   MacBook M2:
OMEGA_OMC=~/.local/bin/omc sh om/build.sh

# Build Rust #![forbid(unsafe_code)] benchmark harness against pinned uor-matmul:
cd rust && RUSTFLAGS="-C target-cpu=native" cargo build --release --bins

# Run paired interleaved A/B + CD-22 bit-exact parity gate:
#   DGX Spark (X925 core 5 for 1T; 5-9,15-19 via cpuset for omega-uor-x925):
taskset -c 5 ./target/release/unplayable_games ../om ~/omega-bench-spark/omega-mv/seed/out/omc ../om/out/omega-uor-x925-linux-aarch64 0
#   MacBook M2 (1T + 4-worker P-core pool):
./target/release/unplayable_games ../om ~/.local/bin/omc none 4
```
