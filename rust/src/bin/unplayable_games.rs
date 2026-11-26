#![forbid(unsafe_code)]
//! Paired interleaved A/B benchmark and 100% CD-22 bit-exact parity gate for:
//!   Game #1: Pure seeded-OM-2 E8_I8 Weight-to-Code Partial-Evaluating JIT
//!            (zero weight RAM, zero multiplies, pure bit-shifts + adds)
//!   Game #2: Exact Algebraic Merkle Delta-Matmul (C_new = C_old + ΔA × W, 10% changed rows)
//!            AND 4×-unrolled / multi-core Grace X925 (5-9,15-19) / M2 P-core parallel E8_I8
//! compared honestly against `UOR-Foundation/uor-matmul` (`--release -C target-cpu=native`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use omega_uor_adapter::{OmegaE8Jit, OmegaUorPool, OmegaUorWorker, WIRE_MAGIC};
use uor_matmul_codec::{e8_codec, e8_table, Codec, CodedMatrix, Enumerable};
use uor_matmul_core::{
    as_alphabet_full, AccOf, Accumulator, Alphabet, EncodeMode, Full, MatView, MatViewMut, Shape,
    Traversal,
};
use uor_matmul_gemm::{
    gemm_tabulated, suggested_scratch, suggested_tabulation, suggested_tabulation_index,
    suggested_tabulation_lanes, suggested_tabulation_panel, Collapse, GemmOptions, Linear, Scratch,
    TabulatedTriple, Tabulation,
};

type E8Book<'a> = uor_matmul_codec::Book<'a, i8, Full<i8>, 256, 8>;

fn lcg_seq(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed ^ 0x243F_6A88_85A3_08D3;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push(s);
    }
    out
}

fn median_us(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[vals.len() / 2]
}

fn gen_a(m: usize, k: usize, seed: u64) -> Vec<i8> {
    lcg_seq(m * k, seed)
        .into_iter()
        .map(|x| ((x % 255) as i64 - 127) as i8)
        .collect()
}

fn gen_w(n: usize, blocks: usize, seed: u64, zero_pct: u64) -> Vec<u8> {
    lcg_seq(n * blocks, seed)
        .into_iter()
        .map(|x| {
            if zero_pct > 0 && ((x >> 16) % 100) < zero_pct {
                0u8
            } else {
                (x & 255) as u8
            }
        })
        .collect()
}

struct UorE8Runner<'a> {
    m: usize,
    k: usize,
    n: usize,
    w_u16: Vec<u16>,
    book: E8Book<'a>,
    accumulators: Vec<AccOf<i8>>,
    words: Vec<i64>,
    ids: Vec<usize>,
    lanes: Vec<Alphabet<i8, Full<i8>>>,
    opts: GemmOptions,
}

impl<'a> UorE8Runner<'a> {
    fn new(
        table: &'a [[Alphabet<i8, Full<i8>>; 8]; 256],
        m: usize,
        k: usize,
        n: usize,
        w_u8: &[u8],
    ) -> Self {
        let book = e8_codec(table);
        let space = <E8Book<'_> as Enumerable<i8, Full<i8>>>::CODE_SPACE;
        let block = <E8Book<'_> as Codec<i8, Full<i8>>>::MAX_BLOCK;
        let shape = Shape { m, k, n };
        let w_u16: Vec<u16> = w_u8.iter().map(|&c| c as u16).collect();
        let offer = suggested_tabulation::<i8, Full<i8>>(shape, space, block);
        let accumulators = vec![<AccOf<i8> as Accumulator>::ZERO; offer];
        let words = vec![0i64; suggested_tabulation_lanes::<i8, Full<i8>>(shape, space, block)];
        let ids = vec![0usize; suggested_tabulation_index(shape)];
        let lanes = vec![
            Alphabet::<i8, Full<i8>>::ZERO;
            suggested_tabulation_panel(space, block).max(n * k + suggested_scratch(shape))
        ];
        let opts = GemmOptions {
            traversal: Traversal::Blocked,
            encode: EncodeMode::Wrapping,
            ..Default::default()
        };
        Self {
            m,
            k,
            n,
            w_u16,
            book,
            accumulators,
            words,
            ids,
            lanes,
            opts,
        }
    }

    fn run(&mut self, a: &[i8], c: &mut [i64]) {
        let w = CodedMatrix::new(self.book, self.n, self.k, &self.w_u16).expect("coded matrix");
        let av = MatView::row_major(as_alphabet_full(a), self.m, self.k).unwrap();
        let cv = MatViewMut::row_major(c, self.m, self.n).unwrap();
        let mut tr = TabulatedTriple::new(av, w, cv).unwrap();
        gemm_tabulated(
            &mut tr,
            &Linear::OVERWRITE,
            self.opts,
            &mut Scratch::with_accumulators(&mut self.lanes, &mut self.accumulators),
            &mut Tabulation::with_index(&mut self.words, &mut self.ids),
            &mut Collapse::none(),
        );
    }
}

fn mutate_rows(a: &mut [i8], m: usize, k: usize, step: usize, pct: usize) -> usize {
    let n_dirty = ((m * pct + 50) / 100).max(1).min(m);
    let mut changed = 0;
    for d in 0..n_dirty {
        let r = (step * n_dirty + d) % m;
        let seq = lcg_seq(k, 0x9900 + (step as u64) * 97 + (r as u64));
        for p in 0..k {
            a[r * k + p] = ((seq[p] % 255) as i64 - 127) as i8;
        }
        changed += 1;
    }
    changed
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // Usage: unplayable_games <om_dir> <omc_path> [x925_bin_or_none] [pool_workers]
    let om_dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("../om"));
    let omc_path = PathBuf::from(args.get(2).map(String::as_str).unwrap_or("omc"));
    let x925_arg = args.get(3).map(String::as_str).unwrap_or("none");
    let pool_n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);

    let os = if std::env::consts::OS == "macos" {
        "darwin"
    } else {
        std::env::consts::OS
    };
    let arch = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "arm64",
        (_, a) => a,
    };

    let worker_path = om_dir.join(format!("out/omega-uor-worker-{os}-{arch}"));
    let jit_gen_path = om_dir.join(format!("out/e8-jit-gen-{os}-{arch}"));
    let lock_path = om_dir.join("omc.lock");

    let mut worker = OmegaUorWorker::spawn(&worker_path).expect("spawn omega-uor-worker");
    assert_eq!(worker.self_test().expect("self_test"), [134, 10, 64]);
    let (st_uninit, _) = worker
        .raw_call(WIRE_MAGIC, omega_uor_adapter::OP_E8_DELTA_STEP, &[0u8; 12])
        .expect("refusal before delta init");
    assert_eq!(st_uninit, 6, "expected status=6 on delta_step before init");
    assert_eq!(worker.self_test().expect("alive after refusal"), [134, 10, 64]);

    let table = e8_table::<Full<i8>>().expect("i8 holds E8");

    // -------------------------------------------------------------------------
    // GAME #1: Pure Seeded-OM-2 E8_I8 Weight-to-Code Partial-Evaluating JIT
    // -------------------------------------------------------------------------
    let jit_cases: &[(usize, usize, usize, u64)] = &[
        (17, 128, 131, 0),
        (17, 128, 131, 50),
        (17, 128, 131, 75),
        (1, 256, 256, 0),
        (1, 256, 256, 50),
        (1, 256, 256, 75),
        (16, 128, 256, 0),
        (16, 128, 256, 75),
        (1, 512, 256, 0),
        (1, 512, 256, 75),
    ];
    let mut game1_rows = Vec::new();
    let tmp_dir = std::env::temp_dir();

    for &(m, k, n, zero_pct) in jit_cases {
        let blocks = k / 8;
        let a = gen_a(m, k, 0x707 + (m as u64) + zero_pct);
        let w_u8 = gen_w(n, blocks, 0x808 + (n as u64) + zero_pct * 7, zero_pct);
        let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
        let out_bin = tmp_dir.join(format!("omega_e8_jit_{m}x{k}x{n}_z{zero_pct}"));
        let mut jit = OmegaE8Jit::compile(
            &jit_gen_path,
            &omc_path,
            &lock_path,
            k,
            n,
            &w_u8,
            &out_bin,
        )
        .expect("JIT compile");
        assert!(jit.stats.zero_muls_in_compute, "mul found in JIT compute!");
        assert!(jit.stats.zero_weight_ram, "weight array found in JIT binary!");

        let mut c_uor = vec![0i64; m * n];
        let mut c_jit = vec![0i64; m * n];
        let mut uor_times = Vec::new();
        let mut jit_times = Vec::new();

        for iter in 0..9 {
            let t0 = Instant::now();
            uor.run(&a, &mut c_uor);
            let d_uor = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            jit.run(m, &a, &mut c_jit).expect("jit run");
            let d_jit = t1.elapsed().as_secs_f64() * 1e6;

            assert_eq!(c_uor, c_jit, "CD-22 JIT parity mismatch at {m}x{k}x{n} z={zero_pct}");
            if iter >= 2 {
                uor_times.push(d_uor);
                jit_times.push(d_jit);
            }
        }
        let uor_med = median_us(&mut uor_times);
        let jit_med = median_us(&mut jit_times);
        let speedup = uor_med / jit_med;
        let macs = (m * k * n) as f64;
        let zeros_pct = (jit.stats.zeros_erased as f64) * 100.0 / (jit.stats.total_weights as f64);
        let compile_total_ms = jit.stats.gen_ms + jit.stats.omc_ms + jit.stats.sign_ms;
        let break_even = if uor_med > jit_med {
            (compile_total_ms * 1000.0 / (uor_med - jit_med)).ceil() as i64
        } else {
            -1
        };
        game1_rows.push(format!(
            "{{\"game\":\"game1_e8_jit\",\"shape\":\"{m}x{k}x{n}\",\"zero_code_pct\":{zero_pct},\"weights_erased_pct\":{zeros_pct:.2},\"nonzeros\":{},\"total_weights\":{},\"zero_weight_ram\":true,\"zero_muls\":true,\"parity\":\"PASS\",\"gen_ms\":{:.2},\"omc_ms\":{:.2},\"sign_ms\":{:.2},\"compile_total_ms\":{:.2},\"om_bytes\":{},\"bin_bytes\":{},\"uor_rust_us\":{uor_med:.2},\"omega_jit_us\":{jit_med:.2},\"uor_gmac_s\":{:.4},\"omega_jit_gmac_s\":{:.4},\"speedup_vs_uor\":{speedup:.3},\"break_even_calls\":{break_even}}}",
            jit.stats.nonzeros,
            jit.stats.total_weights,
            jit.stats.gen_ms,
            jit.stats.omc_ms,
            jit.stats.sign_ms,
            compile_total_ms,
            jit.stats.om_bytes,
            jit.stats.bin_bytes,
            macs / (uor_med * 1e3),
            macs / (jit_med * 1e3)
        ));
    }

    // -------------------------------------------------------------------------
    // GAME #2A: Optimized 1-Core 4x-Unrolled + Algebraic Zero-Mul Slab E8_I8
    // -------------------------------------------------------------------------
    let e8_shapes: &[(usize, usize, usize)] = &[
        (17, 128, 131),
        (1, 1024, 4096),
        (8, 512, 2048),
        (16, 512, 1024),
    ];
    let mut game2a_rows = Vec::new();
    for &(m, k, n) in e8_shapes {
        let blocks = k / 8;
        let a = gen_a(m, k, 0x707 + (m as u64));
        let w_u8 = gen_w(n, blocks, 0x808 + (n as u64), 0);
        let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
        let mut c_uor = vec![0i64; m * n];
        let mut c_stateless = vec![0i64; m * n];
        let mut c_cached = vec![0i64; m * n];

        // Prime cached W via delta_init
        worker
            .gemm_e8_delta_init(m, k, n, &a, &w_u8, &mut c_cached)
            .expect("delta_init");

        let mut uor_times = Vec::new();
        let mut sl_times = Vec::new();
        let mut ca_times = Vec::new();
        for iter in 0..9 {
            let t0 = Instant::now();
            uor.run(&a, &mut c_uor);
            let d_uor = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            worker
                .gemm_e8_tabulated(m, k, n, &a, &w_u8, &mut c_stateless)
                .expect("stateless e8");
            let d_sl = t1.elapsed().as_secs_f64() * 1e6;

            let t2 = Instant::now();
            worker
                .gemm_e8_cached_run(m, k, n, &a, &mut c_cached)
                .expect("cached e8");
            let d_ca = t2.elapsed().as_secs_f64() * 1e6;

            assert_eq!(c_uor, c_stateless, "CD-22 1T stateless E8 parity mismatch {m}x{k}x{n}");
            assert_eq!(c_uor, c_cached, "CD-22 1T cached E8 parity mismatch {m}x{k}x{n}");
            if iter >= 2 {
                uor_times.push(d_uor);
                sl_times.push(d_sl);
                ca_times.push(d_ca);
            }
        }
        let uor_med = median_us(&mut uor_times);
        let sl_med = median_us(&mut sl_times);
        let ca_med = median_us(&mut ca_times);
        let macs = (m * k * n) as f64;
        game2a_rows.push(format!(
            "{{\"game\":\"game2a_1t_4x_e8\",\"shape\":\"{m}x{k}x{n}\",\"threads\":1,\"parity\":\"PASS\",\"uor_rust_us\":{uor_med:.2},\"omega_stateless_us\":{sl_med:.2},\"omega_cached_us\":{ca_med:.2},\"uor_gmac_s\":{:.4},\"omega_stateless_gmac_s\":{:.4},\"omega_cached_gmac_s\":{:.4},\"speedup_stateless_vs_uor\":{:.3},\"speedup_cached_vs_uor\":{:.3}}}",
            macs / (uor_med * 1e3),
            macs / (sl_med * 1e3),
            macs / (ca_med * 1e3),
            uor_med / sl_med,
            uor_med / ca_med
        ));
    }

    // -------------------------------------------------------------------------
    // GAME #2B: Exact Algebraic Merkle Delta-Matmul (1T, 10% changed rows)
    // -------------------------------------------------------------------------
    let delta_shapes: &[(usize, usize, usize)] = &[
        (16, 512, 1024),
        (32, 512, 2048),
        (64, 512, 1024),
        (128, 256, 1024),
    ];
    let mut game2b_rows = Vec::new();
    for &(m, k, n) in delta_shapes {
        let blocks = k / 8;
        let mut a = gen_a(m, k, 0xD00 + (m as u64));
        let w_u8 = gen_w(n, blocks, 0xE00 + (n as u64), 0);
        let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
        let mut c_uor = vec![0i64; m * n];
        let mut c_om = vec![0i64; m * n];

        uor.run(&a, &mut c_uor);
        worker
            .gemm_e8_delta_init(m, k, n, &a, &w_u8, &mut c_om)
            .expect("delta_init");
        assert_eq!(c_uor, c_om, "CD-22 delta_init parity mismatch {m}x{k}x{n}");

        let mut uor_times = Vec::new();
        let mut delta_times = Vec::new();
        let mut dirty_rows = 0usize;
        for step in 0..9 {
            dirty_rows = mutate_rows(&mut a, m, k, step + 1, 10);

            let t0 = Instant::now();
            uor.run(&a, &mut c_uor);
            let d_uor = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            worker
                .gemm_e8_delta_step(m, k, n, &a, &mut c_om)
                .expect("delta_step");
            let d_om = t1.elapsed().as_secs_f64() * 1e6;

            assert_eq!(
                c_uor, c_om,
                "CD-22 1T Merkle Delta parity mismatch at {m}x{k}x{n} step={step}"
            );
            if step >= 2 {
                uor_times.push(d_uor);
                delta_times.push(d_om);
            }
        }
        let uor_med = median_us(&mut uor_times);
        let delta_med = median_us(&mut delta_times);
        let macs = (m * k * n) as f64;
        game2b_rows.push(format!(
            "{{\"game\":\"game2b_1t_merkle_delta\",\"shape\":\"{m}x{k}x{n}\",\"threads\":1,\"changed_rows\":{dirty_rows},\"total_rows\":{m},\"changed_pct\":{:.1},\"parity\":\"PASS\",\"uor_rust_full_us\":{uor_med:.2},\"omega_delta_us\":{delta_med:.2},\"uor_eff_gmac_s\":{:.4},\"omega_delta_eff_gmac_s\":{:.4},\"speedup_vs_uor\":{:.3}}}",
            (dirty_rows as f64) * 100.0 / (m as f64),
            macs / (uor_med * 1e3),
            macs / (delta_med * 1e3),
            uor_med / delta_med
        ));
    }

    // -------------------------------------------------------------------------
    // GAME #2C: Multi-Core Parallel E8_I8 & Parallel Merkle Delta
    //   - On Spark: native pure-Omega 10-core Grace X925 (fork+cpuset, 5-9,15-19)
    //   - On MacBook M2: 4-worker Rust OmegaUorPool (4x M2 P-cores)
    // -------------------------------------------------------------------------
    let mut game2c_rows = Vec::new();
    let mut x925_verified_info: Option<(u64, u64)> = None;

    if x925_arg != "none" && Path::new(x925_arg).exists() {
        let mut x925 = OmegaUorWorker::spawn(Path::new(x925_arg)).expect("spawn omega-uor-x925");
        assert_eq!(x925.self_test().expect("x925 self_test"), [134, 10, 64]);
        let info = x925.x925_info().expect("x925 info");
        assert_eq!(info, (10, 0xf83e0), "unexpected x925 topology");
        x925_verified_info = Some(info);

        // Full E8_I8 on 10x Grace X925 (stateless + cached-W)
        for &(m, k, n) in &[(1, 1024, 4096), (8, 512, 2048), (16, 512, 1024), (32, 512, 2048), (64, 512, 1024)] {
            let blocks = k / 8;
            let a = gen_a(m, k, 0xA00 + (m as u64));
            let w_u8 = gen_w(n, blocks, 0xB00 + (n as u64), 0);
            let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
            let mut c_uor = vec![0i64; m * n];
            let mut c_sl = vec![0i64; m * n];
            let mut c_ca = vec![0i64; m * n];

            x925.gemm_e8_delta_init(m, k, n, &a, &w_u8, &mut c_ca).expect("x925 init");

            let mut uor_times = Vec::new();
            let mut sl_times = Vec::new();
            let mut ca_times = Vec::new();
            for iter in 0..9 {
                let t0 = Instant::now();
                uor.run(&a, &mut c_uor);
                let d_uor = t0.elapsed().as_secs_f64() * 1e6;

                let t1 = Instant::now();
                x925.gemm_e8_tabulated(m, k, n, &a, &w_u8, &mut c_sl).expect("x925 stateless");
                let d_sl = t1.elapsed().as_secs_f64() * 1e6;

                let t2 = Instant::now();
                x925.gemm_e8_cached_run(m, k, n, &a, &mut c_ca).expect("x925 cached");
                let d_ca = t2.elapsed().as_secs_f64() * 1e6;

                assert_eq!(c_uor, c_sl, "CD-22 10x X925 stateless parity mismatch {m}x{k}x{n}");
                assert_eq!(c_uor, c_ca, "CD-22 10x X925 cached parity mismatch {m}x{k}x{n}");
                if iter >= 2 {
                    uor_times.push(d_uor);
                    sl_times.push(d_sl);
                    ca_times.push(d_ca);
                }
            }
            let uor_med = median_us(&mut uor_times);
            let sl_med = median_us(&mut sl_times);
            let ca_med = median_us(&mut ca_times);
            let macs = (m * k * n) as f64;
            game2c_rows.push(format!(
                "{{\"game\":\"game2c_10x_x925_par_e8\",\"shape\":\"{m}x{k}x{n}\",\"omega_cores\":\"10x Grace X925 (5-9,15-19)\",\"uor_threads\":1,\"parity\":\"PASS\",\"uor_rust_1t_us\":{uor_med:.2},\"omega_par_stateless_us\":{sl_med:.2},\"omega_par_cached_us\":{ca_med:.2},\"uor_gmac_s\":{:.4},\"omega_par_stateless_gmac_s\":{:.4},\"omega_par_cached_gmac_s\":{:.4},\"speedup_stateless_vs_uor_1t\":{:.3},\"speedup_cached_vs_uor_1t\":{:.3}}}",
                macs / (uor_med * 1e3),
                macs / (sl_med * 1e3),
                macs / (ca_med * 1e3),
                uor_med / sl_med,
                uor_med / ca_med
            ));
        }

        // Parallel 10-core Grace X925 Merkle Delta-Matmul (10% changed rows)
        for &(m, k, n) in &[(32, 512, 2048), (64, 512, 1024), (128, 256, 1024)] {
            let blocks = k / 8;
            let mut a = gen_a(m, k, 0xC00 + (m as u64));
            let w_u8 = gen_w(n, blocks, 0xF00 + (n as u64), 0);
            let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
            let mut c_uor = vec![0i64; m * n];
            let mut c_om = vec![0i64; m * n];

            uor.run(&a, &mut c_uor);
            x925.gemm_e8_delta_init(m, k, n, &a, &w_u8, &mut c_om).expect("x925 delta init");
            assert_eq!(c_uor, c_om);

            let mut uor_times = Vec::new();
            let mut om_times = Vec::new();
            let mut dirty_rows = 0usize;
            for step in 0..9 {
                dirty_rows = mutate_rows(&mut a, m, k, step + 1, 10);

                let t0 = Instant::now();
                uor.run(&a, &mut c_uor);
                let d_uor = t0.elapsed().as_secs_f64() * 1e6;

                let t1 = Instant::now();
                x925.gemm_e8_delta_step(m, k, n, &a, &mut c_om).expect("x925 delta step");
                let d_om = t1.elapsed().as_secs_f64() * 1e6;

                assert_eq!(c_uor, c_om, "CD-22 10x X925 Merkle Delta parity mismatch {m}x{k}x{n}");
                if step >= 2 {
                    uor_times.push(d_uor);
                    om_times.push(d_om);
                }
            }
            let uor_med = median_us(&mut uor_times);
            let om_med = median_us(&mut om_times);
            let macs = (m * k * n) as f64;
            game2c_rows.push(format!(
                "{{\"game\":\"game2c_10x_x925_par_delta\",\"shape\":\"{m}x{k}x{n}\",\"omega_cores\":\"10x Grace X925 (5-9,15-19)\",\"uor_threads\":1,\"changed_rows\":{dirty_rows},\"total_rows\":{m},\"parity\":\"PASS\",\"uor_rust_1t_full_us\":{uor_med:.2},\"omega_par_delta_us\":{om_med:.2},\"uor_eff_gmac_s\":{:.4},\"omega_par_delta_eff_gmac_s\":{:.4},\"speedup_vs_uor_1t\":{:.3}}}",
                macs / (uor_med * 1e3),
                macs / (om_med * 1e3),
                uor_med / om_med
            ));
        }
    } else if pool_n >= 2 {
        let mut pool = OmegaUorPool::spawn(&worker_path, pool_n).expect("spawn pool");
        for &(m, k, n) in &[(1, 1024, 4096), (8, 512, 2048), (16, 512, 1024), (32, 512, 2048), (64, 512, 1024)] {
            let blocks = k / 8;
            let a = gen_a(m, k, 0xA00 + (m as u64));
            let w_u8 = gen_w(n, blocks, 0xB00 + (n as u64), 0);
            let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
            let mut c_uor = vec![0i64; m * n];
            let mut c_sl = vec![0i64; m * n];
            let mut c_ca = vec![0i64; m * n];

            pool.gemm_e8_delta_init(m, k, n, &a, &w_u8, &mut c_ca).expect("pool init");

            let mut uor_times = Vec::new();
            let mut sl_times = Vec::new();
            let mut ca_times = Vec::new();
            for iter in 0..9 {
                let t0 = Instant::now();
                uor.run(&a, &mut c_uor);
                let d_uor = t0.elapsed().as_secs_f64() * 1e6;

                let t1 = Instant::now();
                pool.gemm_e8_tabulated(m, k, n, &a, &w_u8, &mut c_sl).expect("pool stateless");
                let d_sl = t1.elapsed().as_secs_f64() * 1e6;

                let t2 = Instant::now();
                pool.gemm_e8_cached_run(m, k, n, &a, &mut c_ca).expect("pool cached");
                let d_ca = t2.elapsed().as_secs_f64() * 1e6;

                assert_eq!(c_uor, c_sl, "CD-22 pool stateless parity mismatch {m}x{k}x{n}");
                assert_eq!(c_uor, c_ca, "CD-22 pool cached parity mismatch {m}x{k}x{n}");
                if iter >= 2 {
                    uor_times.push(d_uor);
                    sl_times.push(d_sl);
                    ca_times.push(d_ca);
                }
            }
            let uor_med = median_us(&mut uor_times);
            let sl_med = median_us(&mut sl_times);
            let ca_med = median_us(&mut ca_times);
            let macs = (m * k * n) as f64;
            game2c_rows.push(format!(
                "{{\"game\":\"game2c_{pool_n}x_pool_par_e8\",\"shape\":\"{m}x{k}x{n}\",\"omega_cores\":\"{pool_n}x worker pool\",\"uor_threads\":1,\"parity\":\"PASS\",\"uor_rust_1t_us\":{uor_med:.2},\"omega_par_stateless_us\":{sl_med:.2},\"omega_par_cached_us\":{ca_med:.2},\"uor_gmac_s\":{:.4},\"omega_par_stateless_gmac_s\":{:.4},\"omega_par_cached_gmac_s\":{:.4},\"speedup_stateless_vs_uor_1t\":{:.3},\"speedup_cached_vs_uor_1t\":{:.3}}}",
                macs / (uor_med * 1e3),
                macs / (sl_med * 1e3),
                macs / (ca_med * 1e3),
                uor_med / sl_med,
                uor_med / ca_med
            ));
        }

        for &(m, k, n) in &[(32, 512, 2048), (64, 512, 1024), (128, 256, 1024)] {
            let blocks = k / 8;
            let mut a = gen_a(m, k, 0xC00 + (m as u64));
            let w_u8 = gen_w(n, blocks, 0xF00 + (n as u64), 0);
            let mut uor = UorE8Runner::new(&table, m, k, n, &w_u8);
            let mut c_uor = vec![0i64; m * n];
            let mut c_om = vec![0i64; m * n];

            uor.run(&a, &mut c_uor);
            pool.gemm_e8_delta_init(m, k, n, &a, &w_u8, &mut c_om).expect("pool delta init");
            assert_eq!(c_uor, c_om);

            let mut uor_times = Vec::new();
            let mut om_times = Vec::new();
            let mut dirty_rows = 0usize;
            for step in 0..9 {
                dirty_rows = mutate_rows(&mut a, m, k, step + 1, 10);

                let t0 = Instant::now();
                uor.run(&a, &mut c_uor);
                let d_uor = t0.elapsed().as_secs_f64() * 1e6;

                let t1 = Instant::now();
                pool.gemm_e8_delta_step(m, k, n, &a, &mut c_om).expect("pool delta step");
                let d_om = t1.elapsed().as_secs_f64() * 1e6;

                assert_eq!(c_uor, c_om);
                if step >= 2 {
                    uor_times.push(d_uor);
                    om_times.push(d_om);
                }
            }
            let uor_med = median_us(&mut uor_times);
            let om_med = median_us(&mut om_times);
            let macs = (m * k * n) as f64;
            game2c_rows.push(format!(
                "{{\"game\":\"game2c_{pool_n}x_pool_par_delta\",\"shape\":\"{m}x{k}x{n}\",\"omega_cores\":\"{pool_n}x worker pool\",\"uor_threads\":1,\"changed_rows\":{dirty_rows},\"total_rows\":{m},\"parity\":\"PASS\",\"uor_rust_1t_full_us\":{uor_med:.2},\"omega_par_delta_us\":{om_med:.2},\"uor_eff_gmac_s\":{:.4},\"omega_par_delta_eff_gmac_s\":{:.4},\"speedup_vs_uor_1t\":{:.3}}}",
                macs / (uor_med * 1e3),
                macs / (om_med * 1e3),
                uor_med / om_med
            ));
        }
    }

    let x925_json = match x925_verified_info {
        Some((w, mask)) => format!("{{\"workers\":{w},\"affinity_mask\":\"0x{mask:x}\"}}"),
        None => "null".to_string(),
    };

    println!(
        "{{\"gate\":\"OMEGA_UOR_UNPLAYABLE_GAMES_CD22\",\"status\":\"PASS\",\"forbid_unsafe\":true,\"refusal_alive\":true,\"os\":\"{os}\",\"arch\":\"{arch}\",\"x925_topology\":{x925_json},\"game1_e8_jit\":[{}],\"game2a_1t_4x_e8\":[{}],\"game2b_1t_merkle_delta\":[{}],\"game2c_parallel\":[{}]}}",
        game1_rows.join(","),
        game2a_rows.join(","),
        game2b_rows.join(","),
        game2c_rows.join(",")
    );
}
