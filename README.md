# Omega Observer — Pure-Omega Browser Game Pacer, VerdantUI Observer Prism & UOR-Matmul Exact Backend

![Playing Unplayable Games — Sovereign Intelligence™ Verified Silicon Receipts](docs/press/assets/omega-unplayable-games-hero.jpg)

## Press Kit, Technical Whitepaper & Brochure

> **Sovereign, not super:** intelligence you own, run on hardware you own, and can check yourself.

- **Print-Ready 4-Page Technical Brochure (PDF):** [`docs/press/omega-unplayable-games-brochure.pdf`](docs/press/omega-unplayable-games-brochure.pdf) · Interactive HTML: [`docs/press/TECHNICAL-BROCHURE.html`](docs/press/TECHNICAL-BROCHURE.html)
- **Full Technical Whitepaper (PDF & Markdown):** [`docs/press/omega-unplayable-games-whitepaper.pdf`](docs/press/omega-unplayable-games-whitepaper.pdf) · [`docs/press/WHITEPAPER-UNPLAYABLE-GAMES.md`](docs/press/WHITEPAPER-UNPLAYABLE-GAMES.md)
- **Advertising, Press & Social Launch Kit:** [`docs/press/ADVERTISING-LAUNCH-KIT.md`](docs/press/ADVERTISING-LAUNCH-KIT.md)
- **High-Resolution Architecture & Benchmark Cards (`< 1 MB`):** [`omega-unplayable-games-hero.jpg`](docs/press/assets/omega-unplayable-games-hero.jpg) · [`omega-full-apu-card.jpg`](docs/press/assets/omega-full-apu-card.jpg) · [`omega-sdot-jit-card.jpg`](docs/press/assets/omega-sdot-jit-card.jpg) · [`omega-brochure-cover.jpg`](docs/press/assets/omega-brochure-cover.jpg)
- **Live Press Room & Downloads:** https://www.aienos.com/press/ · **SHA-256 Manifest:** [`docs/press/SHA256SUMS.txt`](docs/press/SHA256SUMS.txt)

---

One inspectable, zero-telemetry repository uniting three sovereign components:

1. **VerdantUI Observer Prism (`verdant-prism/omega-play-observer.holo`)** — Verified `verdant-ui/holo/1` archive (41.5 KB, `sha256:3a8551b3a22f57537fb0a6e5bae9eb29404d0e9b06bd27038ed5609830322299`) that imports directly into **[VerdantUI Observer](https://afflom.github.io/VerdantUI/)** with zero upstream edits. Wires a 40,000-entity zero-allocation `Float32Array` browser-game arena, live 60-scene FIPS 180-4 4K Merkle studio, and live `UOR-Foundation/uor-matmul` `CD-22` exact engine (`i8`, `Trop<i8>`, real 256×8 `E8_I8` lattice) directly into VerdantUI's `ObserverStreamBus`, `window.verdant.sense.inspectCanvas()`, and bidirectional `window.verdant.onInput()`.
2. **Zero-Cheat Manifest V3 Extension (`extension/`)** — Chrome/Brave/Edge MV3 browser-game companion that measures read-only `requestAnimationFrame` `p50`/`p95`/`p99`/`1% low`/`0.1% low` frame pacing, silences idle background tabs (`chrome.tabs.discard`), relays external game-tab telemetry straight into `https://afflom.github.io/VerdantUI/` (`omega.external_game` OTel events), and optionally pairs over Chrome Native Messaging (`com.aienos.omega_play`, `DRY_RUN_READONLY` default) with local AienOS `omega-play`.
3. **Pure Seeded-OM-2 Exact `UOR-Foundation/uor-matmul` Worker & `#![forbid(unsafe_code)]` Rust Adapter (`om/` + `rust/`)** — 12 KB zero-libc pure `.om` executable rebuilt from Omega's 408-byte seed (`seed/out/omc` `85b84c6d...`) communicating over a framed little-endian binary pipe with zero `unsafe` in Rust. Verified `CD-22` bit-for-bit against [`UOR-Foundation/uor-matmul`](https://github.com/UOR-Foundation/uor-matmul) (`2932286c4ff2718b8e100c4a192df23457b25108`) across `i8` exact, `Trop<i8>` `(max, +)` with `-inf` absorption, and zero-multiply `E8_I8` (`Book<256, 8>`) tabulated codebook GEMM.

## Live Links

- **Live Browser Arena & 1-Click `.holo` Download:** https://www.aienos.com/v1/#si-play
- **Direct `.holo` Prism Download:** https://www.aienos.com/assets/omega-play-observer.holo
- **VerdantUI Observer Host:** https://afflom.github.io/VerdantUI/
- **Bundled 4-Platform AienOS Download (`sovereign-intelligence`):** https://interplane.io/drakestapleton/sovereign-intelligence
- **Upstream UOR Exact Matmul:** https://github.com/UOR-Foundation/uor-matmul

## Quickstart (30 Seconds)

### 1. Run inside VerdantUI Observer (Zero Install)
1. Download `verdant-prism/omega-play-observer.holo` (or grab it from `https://www.aienos.com/assets/omega-play-observer.holo`).
2. Open **[https://afflom.github.io/VerdantUI/](https://afflom.github.io/VerdantUI/)** → **Studio** → **Import `.holo`** → select `omega-play-observer.holo` → **Publish**.
3. The live 40,000-entity zero-alloc game arena, 60-scene WebCrypto 4K Merkle studio, and `UOR-Matmul` `CD-22` engine immediately stream OTel events and Vision Sense frames to VerdantUI's Cognitive Observer.
4. Dispatch commands from any VerdantUI Thread or Observer tool call:
   - `{"action":"benchmark"}` — 6-second paired A/B (Omega Zero-Alloc vs Unpaced Heap-Churn)
   - `{"action":"uor-matmul","uorOp":"e8"}` — live `E8_I8` zero-multiply tabulated GEMM + `CD-22` check
   - `{"action":"merkle-pass"}` / `{"action":"merkle-edit"}` / `{"action":"merkle-rerender"}`
   - `{"action":"inspect"}` — triggers `window.verdant.sense.inspectCanvas(canvas)`

### 2. Load the Zero-Cheat Manifest V3 Extension
1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `extension/`.
3. Open any browser game tab → click the **Omega Play** toolbar icon → **1. Monitor Active Game Tab** + **2. Silence Background Tabs**.
4. Open `https://afflom.github.io/VerdantUI/` with `omega-play-observer.holo` published to watch live external game-tab `p99` / `1% low` telemetry stream straight into `ObserverStreamBus`.

### 3. Build & Verify the Pure-Omega UOR-Matmul Backend
```sh
sh om/build.sh
cd rust && RUSTFLAGS="-C target-cpu=native" cargo run --release -- ../om/out/omega-uor-worker-$(uname -s | tr A-Z a-z)-$(uname -m)
```

## Hardware-Measured Receipts (`MEASURED_DGX_SPARK_GRACE_A64`)

Measured on NVIDIA DGX Spark (`spark-b87b`, Grace Cortex-X925 pinned via `taskset -c 5`, Linux `7.0.0-1019-nvidia` aarch64, `rustc 1.98.1`, `UOR-Foundation/uor-matmul` `2932286c4ff2718b8e100c4a192df23457b25108`, pinned `seed/out/omc` `85b84c6de85083e4d9d2368015c1ddcab3d863aada922be0e63d774dddf23134`). Full raw JSON receipt: [`docs/evidence/uor_matmul_omega_spark_results.json`](docs/evidence/uor_matmul_omega_spark_results.json).

### 3-Way Determinism (Identical Self-Test Reply SHA-256)
- **Linux AArch64 (`12 KB` pure `.om` ELF, 2× fixpoint):** `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7`
- **macOS Apple Silicon (`target a64macos` Mach-O):** `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7`
- **Linux x86-64 (`76 KB` `target x86linux` ELF via `qemu-x86_64`):** `26ce9cfdb6ebf0e57776888456c9fda134451233e572188025aa88d00af74ce7`

### Paired Interleaved A/B: `UOR-Foundation/uor-matmul` (Rust `--release -C target-cpu=native`, 5 NEON/SDOT kernels) vs Pure Seeded-OM-2 `omega_uor_worker` (12 KB ELF over pipe)

| Operation | Shape (`m×k×n`) | `CD-22` Parity | `uor-matmul` Rust (`us`) | Pure `.om` Worker (`us`) | Rust (`Gmac/s`) | Pure `.om` (`Gmac/s`) | Ratio (`.om` / Rust) |
|---|---|---|---:|---:|---:|---:|---:|
| `i8_exact` (extreme `-128/+127`) | `17×103×19` | **PASS** | 12.19 | 53.04 | 2.7288 | 0.6272 | 4.35× |
| `i8_exact` | `64×128×64` | **PASS** | 77.97 | 507.17 | 6.7243 | 1.0337 | 6.51× |
| `i8_exact` | `128×128×128` | **PASS** | 255.17 | 1888.46 | 8.2186 | 1.1105 | 7.40× |
| `trop_i8` (`(max,+)`, `-inf` masks) | `19×37×23` | **PASS** | 10.61 | 30.10 | 1.5242 | 0.5372 | 2.84× |
| `trop_i8` (`(max,+)`, `-inf` masks) | `64×64×64` | **PASS** | 173.59 | 413.04 | 1.5102 | 0.6347 | 2.38× |
| `e8_tabulated` (`Book<256,8>`, ragged) | `17×128×131` | **PASS** | 61.47 | 562.77 | 4.6371 | 0.5065 | 9.16× |
| `e8_tabulated` (decode `1×1024×4096`) | `1×1024×4096` | **PASS** | 349.40 | 924.52 | 12.0045 | **4.5367** | **2.65×** |
| `e8_tabulated` (`8×512×2048`) | `8×512×2048` | **PASS** | 1802.26 | 2204.13 | 4.6545 | **3.8059** | **1.22×** |
| `e8_tabulated` (`16×512×1024`) | `16×512×1024` | **PASS** | 1325.63 | 3147.48 | 6.3280 | 2.6652 | 2.37× |

**Baseline takeaway:** On dense integer dot products (`Q8_dot`), scalar `seed/out/omc` trailed hand-written NEON `vdotq_s32` by ~84× before `seed/ng` `a6_svec` SDOT. Switching to `UOR-Foundation/uor-matmul`'s zero-multiply `E8_I8` tabulated codebook algebra cut that gap to **1.22×–2.65×** of full LLVM `--release -C target-cpu=native` Rust — hitting **4.54 Gmac/s** from a **12 KB zero-libc pure `.om` binary** over a `#![forbid(unsafe_code)]` Unix pipe with 100% `CD-22` bit-exact parity.

## Unplayable Games — Beating LLVM Rust & Running Full-APU Zero-CUDA Co-Execution

Instead of competing only on dense scalar loops, `omega-observer` ships three architectural upgrades verified bit-for-bit (`OMEGA_UOR_UNPLAYABLE_GAMES_CD22 PASS` + `16/16` SM121 `bad=0 PASS` + `449,318` CPU ops `0` mismatches):

1. **Game #1 — Weight-to-Code Partial-Evaluating `E8_I8` JIT (`om/e8_jit_gen.om`, zero weight RAM, zero multiplies, 1T vs 1T):**
   - Compiles the real `E8_I8` codebook + `W` directly into straight-line pure-OM-2 bit-shifts (`<< 4`, `<< 5`) and adds/subs, erasing every zero weight (`36.1%–84.7%` erased).
   - **DGX Spark Grace X925 (`MEASURED_DGX_SPARK_GRACE_A64`):** Wins **10/10** shapes — **1.54×–7.73×** dense (`1x512x256` `18.53 us` vs `143.28 us`) and **11.38×–21.44×** at `75%` zero codes (`1x512x256` **`6.75 us` vs `144.77 us`**, `21.82 ms` compile, `159`-call break-even).
   - **Apple M2 (`MEASURED_MACBOOK_M2_ARM64`):** Wins **9/10** shapes (**1.35×–7.22×**). Honest regression: `16x128x256` `0%` zero codes is `0.50×` (371 KB straight-line binary spills M2 L1i; flips to `1.72×` at `75%` zero codes).
2. **Game #2 — Algebraic 4×-Unrolled `E8_I8`, Exact Merkle Delta (`C_new = C_old + ΔA × W^T`), & Multi-Core Parallel (`om/omega_uor_worker.om`, `om/omega_uor_x925.om`):**
   - **Single-Core 1T vs 1T (DGX Spark X925):** Beats `--release -C target-cpu=native` LLVM Rust `uor-matmul` even **stateless** on `8x512x2048` (**2.51×**, `730.55 us` vs `1836.64 us`) and `16x512x1024` (**1.80×**), and with cached transposed `W` hits **2.95×** (`13.48 GMAC/s`), **1.94×** (`12.20 GMAC/s`), and **1.25×** (`14.85 GMAC/s` on `1x1024x4096`; honest stateless regression `0.39×` from piping 512 KB `W` for `M=1`).
   - **Exact Algebraic Merkle Delta (~10% changed rows, 1T vs 1T):** **4.99×–9.86×** faster on DGX Spark (**`71.51` eff. GMAC/s** on `32x512x2048`) and **4.11×–6.72×** faster on Apple M2 (and **7.37×–12.25×** / **`80.81` eff. GMAC/s** on M2 4× P-core pool).
   - **10× Grace X925 Parallel (`om/omega_uor_x925.om`, `fork+cpuset` `0xf83e0`):** Up to **4.05×** (**`31.59 GMAC/s`**) on `32x512x2048` cached (honest bottleneck: ~400–600 us 9-pipe IPC makes `M=1` `0.38×–0.54×` slower than 1T).
   - Full raw tables & JSON receipt: [`docs/evidence/uor_unplayable_games_receipt.md`](docs/evidence/uor_unplayable_games_receipt.md) · [`docs/evidence/uor_unplayable_games_receipt.json`](docs/evidence/uor_unplayable_games_receipt.json).
3. **Game #3 — Simultaneous Full-APU Co-Execution on DGX Spark GB10 + All 20 Grace Cores (Zero CUDA / Zero `nvidia.ko`, `gpu/`):**
   - Measured inside exclusive `spark-window` `20261126T232314Z-b68099` (`verdict: quiet machine`, `nvrm_errors_delta=0`, `0` `/dev/nvidia*`, `0` `nvidia*` modules, `/dev/aien-gpu` active).
   - **Arm 3c (All 20/20 Grace cores `0..19` + 48 SM121 SMs, coarse `K=131072`, 3-trial medians):**
     - **GB10 GPU (`ollm-gb10` NVFP4 `OMMA.SF.16864` in-register microbench):** **`467.26 TF`** (`93.45%` of 500 TF peak, **`98.42%` retention** vs `474.75 TF` standalone; `16/16` runs `checked=68 bad=0 PASS`).
     - **Grace 20-Core CPU (`20×` pinned `omega-uor-worker` `E8_I8 8x512x2048` + pure-OM-2 FIPS 180-4 SHA-256 Merkle chain):** **`132.46 Gmac/s`** (**`95.58%` retention** vs `138.58 Gmac/s` standalone, **`28.7×`** 1T Rust `uor-matmul`) + **`2,069.6 MB/s`** live SHA-256 Merkle hashing strictly inside the active GPU window (`0` bit mismatches across `449,318` timed matmuls).
   - **Honest host-feeder finding:** Fine-grained `0.60 ms` launches (`K=8192`, `1,667` kicks/s) under `20/20` saturated `nice 0` CPU cores drop GPU to `238.74 TF` (`52.81%`, Arm 3a) due to CFS preempting the host submit thread; dedicating A725 CPU 14 recovers to `319.21 TF` median / `400.48 TF` peak (Arm 3b), and coarse `K=131072` (Arm 3c) removes host-feeder contention completely across all 20 cores.
   - Full raw tables & JSON receipt: [`docs/evidence/apu_gb10_coexec_receipt.md`](docs/evidence/apu_gb10_coexec_receipt.md) · [`docs/evidence/apu_gb10_coexec_receipt.json`](docs/evidence/apu_gb10_coexec_receipt.json).

## License

[MIT License](LICENSE).
