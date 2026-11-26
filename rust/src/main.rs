#![forbid(unsafe_code)]
//! CD-22 bit-exact parity gate and paired interleaved A/B benchmark between
//! `UOR-Foundation/uor-matmul` (Rust native) and pure seeded-OM-2 `omega_uor_worker`.

use std::path::PathBuf;
use std::time::Instant;

use omega_uor_adapter::{OmegaUorWorker, WIRE_MAGIC};
use uor_matmul_codec::{e8_codec, e8_table, Codec, CodedMatrix, Enumerable};
use uor_matmul_core::{
    as_alphabet_full, as_alphabet_tropical, AccOf, Accumulator, Alphabet, EncodeMode, Full,
    MatView, MatViewMut, Shape, Traversal, Triple, Trop,
};
use uor_matmul_gemm::{
    gemm_auto, gemm_tabulated, suggested_scratch, suggested_tabulation,
    suggested_tabulation_index, suggested_tabulation_lanes, suggested_tabulation_panel,
    Collapse, GemmOptions, Linear, MaxPlus, Scratch, TabulatedTriple, Tabulation,
};

type E8Book<'a> = uor_matmul_codec::Book<'a, i8, Full<i8>, 256, 8>;

fn lcg_seq(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed ^ 0x243F_6A88_85A3_08D3;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(s);
    }
    out
}

fn median_us(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    vals[vals.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let worker_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../om/out/omega-uor-worker-linux-aarch64"));

    let mut worker = OmegaUorWorker::spawn(&worker_path).expect("spawn omega_uor_worker");

    // 1. Self-test & malformed frame refusal (worker must stay alive!)
    let st = worker.self_test().expect("self_test");
    assert_eq!(st, [134, 10, 64], "self_test digest mismatch");
    let (bad_magic_st, _) = worker.raw_call(0xDEAD_BEEF, 1, &[]).expect("bad magic reply");
    assert_eq!(bad_magic_st, 1, "expected status=1 on bad magic");
    let (bad_op_st, _) = worker.raw_call(WIRE_MAGIC, 99, &[]).expect("bad op reply");
    assert_eq!(bad_op_st, 5, "expected status=5 on unknown op");
    let st_after = worker.self_test().expect("worker alive after refusals");
    assert_eq!(st_after, [134, 10, 64]);

    // 2. CD-22 Parity Gate A: i8 x i8 -> i64 exact (including extreme -128/+127 & ragged prime)
    let i8_cases: &[(usize, usize, usize, bool)] = &[
        (17, 103, 19, true),
        (64, 128, 64, false),
        (128, 128, 128, false),
    ];
    let mut i8_bench_rows = Vec::new();
    for &(m, k, n, extreme) in i8_cases {
        let a: Vec<i8> = if extreme {
            lcg_seq(m * k, 0x101)
                .into_iter()
                .map(|x| if x & 1 == 0 { i8::MIN } else { i8::MAX })
                .collect()
        } else {
            lcg_seq(m * k, 0x202 + (m as u64))
                .into_iter()
                .map(|x| (x >> 56) as i8)
                .collect()
        };
        let b: Vec<i8> = if extreme {
            lcg_seq(k * n, 0x303)
                .into_iter()
                .map(|x| if x & 1 == 0 { i8::MIN } else { i8::MAX })
                .collect()
        } else {
            lcg_seq(k * n, 0x404 + (n as u64))
                .into_iter()
                .map(|x| (x >> 56) as i8)
                .collect()
        };
        let mut c_uor = vec![0i64; m * n];
        let mut c_om = vec![0i64; m * n];
        let mut scratch = vec![Alphabet::<i8, Full<i8>>::ZERO; suggested_scratch(Shape { m, k, n })];

        let mut uor_times = Vec::new();
        let mut om_times = Vec::new();
        let iters = if m >= 128 { 5 } else { 7 };
        for iter in 0..iters {
            // Interleaved paired A/B
            let t0 = Instant::now();
            {
                let av = MatView::row_major(as_alphabet_full(&a), m, k).unwrap();
                let bv = MatView::row_major(as_alphabet_full(&b), k, n).unwrap();
                let cv = MatViewMut::row_major(&mut c_uor, m, n).unwrap();
                let mut tr = Triple::new(av, bv, cv).unwrap();
                gemm_auto(
                    &mut tr,
                    &Linear::OVERWRITE,
                    GemmOptions::default(),
                    &mut Scratch::new(&mut scratch),
                );
            }
            let d_uor = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            worker.gemm_i8_exact(m, k, n, &a, &b, &mut c_om).unwrap();
            let d_om = t1.elapsed().as_secs_f64() * 1e6;

            assert_eq!(c_uor, c_om, "CD-22 i8 parity mismatch at {m}x{k}x{n}");
            if iter > 0 {
                uor_times.push(d_uor);
                om_times.push(d_om);
            }
        }
        let uor_med = median_us(&mut uor_times);
        let om_med = median_us(&mut om_times);
        let macs = (m * k * n) as f64;
        i8_bench_rows.push(format!(
            "{{\"op\":\"i8_exact\",\"shape\":\"{m}x{k}x{n}\",\"parity\":\"PASS\",\"uor_rust_us\":{uor_med:.2},\"omega_om_us\":{om_med:.2},\"uor_gmac_s\":{:.4},\"omega_gmac_s\":{:.4},\"ratio_om_over_uor\":{:.3}}}",
            macs / (uor_med * 1e3),
            macs / (om_med * 1e3),
            om_med / uor_med
        ));
    }

    // 3. CD-22 Parity Gate B: Trop<i8> (max, +) semiring with -inf masks
    let trop_cases: &[(usize, usize, usize)] = &[(19, 37, 23), (64, 64, 64)];
    let mut trop_bench_rows = Vec::new();
    for &(m, k, n) in trop_cases {
        let mut a: Vec<Trop<i8>> = lcg_seq(m * k, 0x505 + (m as u64))
            .into_iter()
            .map(|x| {
                if (x & 3) == 0 {
                    Trop::NEG_INF
                } else {
                    Trop::finite((x >> 56) as i8)
                }
            })
            .collect();
        // Force row 0 all -inf to test absorbing semiring zero
        for p in 0..k {
            a[p] = Trop::NEG_INF;
        }
        let b: Vec<Trop<i8>> = lcg_seq(k * n, 0x606 + (n as u64))
            .into_iter()
            .map(|x| {
                if (x & 3) == 0 {
                    Trop::NEG_INF
                } else {
                    Trop::finite((x >> 56) as i8)
                }
            })
            .collect();
        let mut c_uor = vec![Trop::<i32>::NEG_INF; m * n];
        let mut c_om = vec![Trop::<i32>::NEG_INF; m * n];

        let mut uor_times = Vec::new();
        let mut om_times = Vec::new();
        for iter in 0..7 {
            let t0 = Instant::now();
            {
                let av = MatView::row_major(as_alphabet_tropical(&a), m, k).unwrap();
                let bv = MatView::row_major(as_alphabet_tropical(&b), k, n).unwrap();
                let cv = MatViewMut::row_major(&mut c_uor, m, n).unwrap();
                let mut tr = Triple::new(av, bv, cv).unwrap();
                uor_matmul_gemm::gemm(
                    &mut tr,
                    &MaxPlus::OVERWRITE,
                    GemmOptions::default(),
                    &mut Scratch::none(),
                );
            }
            let d_uor = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            worker.gemm_trop_i8(m, k, n, &a, &b, &mut c_om).unwrap();
            let d_om = t1.elapsed().as_secs_f64() * 1e6;

            assert_eq!(c_uor, c_om, "CD-22 Trop<i8> parity mismatch at {m}x{k}x{n}");
            if iter > 0 {
                uor_times.push(d_uor);
                om_times.push(d_om);
            }
        }
        let uor_med = median_us(&mut uor_times);
        let om_med = median_us(&mut om_times);
        let macs = (m * k * n) as f64;
        trop_bench_rows.push(format!(
            "{{\"op\":\"trop_i8\",\"shape\":\"{m}x{k}x{n}\",\"parity\":\"PASS\",\"uor_rust_us\":{uor_med:.2},\"omega_om_us\":{om_med:.2},\"uor_gmac_s\":{:.4},\"omega_gmac_s\":{:.4},\"ratio_om_over_uor\":{:.3}}}",
            macs / (uor_med * 1e3),
            macs / (om_med * 1e3),
            om_med / uor_med
        ));
    }

    // 4. CD-22 Parity Gate C: E8_I8 (Book<256, 8>) Tabulated Codebook GEMM (zero inner-loop multiplies!)
    let table = e8_table::<Full<i8>>().expect("i8 holds E8");
    let book = e8_codec(&table);
    let space = <E8Book<'_> as Enumerable<i8, Full<i8>>>::CODE_SPACE;
    let block = <E8Book<'_> as Codec<i8, Full<i8>>>::MAX_BLOCK;
    let e8_cases: &[(usize, usize, usize)] = &[
        (17, 128, 131),
        (1, 1024, 4096),
        (8, 512, 2048),
        (16, 512, 1024),
    ];
    let mut e8_bench_rows = Vec::new();
    for &(m, k, n) in e8_cases {
        let blocks = k / block;
        let shape = Shape { m, k, n };
        let a: Vec<i8> = lcg_seq(m * k, 0x707 + (m as u64))
            .into_iter()
            .map(|x| ((x % 255) as i64 - 127) as i8)
            .collect();
        let w_u8: Vec<u8> = lcg_seq(n * blocks, 0x808 + (n as u64))
            .into_iter()
            .map(|x| (x & 255) as u8)
            .collect();
        let w_u16: Vec<u16> = w_u8.iter().map(|&c| c as u16).collect();
        let w = CodedMatrix::new(book, n, k, &w_u16).expect("coded matrix");

        let offer = suggested_tabulation::<i8, Full<i8>>(shape, space, block);
        let mut accumulators = vec![<AccOf<i8> as Accumulator>::ZERO; offer];
        let mut words = vec![0i64; suggested_tabulation_lanes::<i8, Full<i8>>(shape, space, block)];
        let mut ids = vec![0usize; suggested_tabulation_index(shape)];
        let mut lanes = vec![
            Alphabet::<i8, Full<i8>>::ZERO;
            suggested_tabulation_panel(space, block).max(n * k + suggested_scratch(shape))
        ];
        let mut c_uor = vec![0i64; m * n];
        let mut c_om = vec![0i64; m * n];
        let opts = GemmOptions {
            traversal: Traversal::Blocked,
            encode: EncodeMode::Wrapping,
            ..Default::default()
        };

        let mut uor_times = Vec::new();
        let mut om_times = Vec::new();
        for iter in 0..7 {
            let t0 = Instant::now();
            {
                let av = MatView::row_major(as_alphabet_full(&a), m, k).unwrap();
                let cv = MatViewMut::row_major(&mut c_uor, m, n).unwrap();
                let mut tr = TabulatedTriple::new(av, w, cv).unwrap();
                gemm_tabulated(
                    &mut tr,
                    &Linear::OVERWRITE,
                    opts,
                    &mut Scratch::with_accumulators(&mut lanes, &mut accumulators),
                    &mut Tabulation::with_index(&mut words, &mut ids),
                    &mut Collapse::none(),
                );
            }
            let d_uor = t0.elapsed().as_secs_f64() * 1e6;

            let t1 = Instant::now();
            worker.gemm_e8_tabulated(m, k, n, &a, &w_u8, &mut c_om).unwrap();
            let d_om = t1.elapsed().as_secs_f64() * 1e6;

            assert_eq!(c_uor, c_om, "CD-22 E8_I8 tabulated parity mismatch at {m}x{k}x{n}");
            if iter > 0 {
                uor_times.push(d_uor);
                om_times.push(d_om);
            }
        }
        let uor_med = median_us(&mut uor_times);
        let om_med = median_us(&mut om_times);
        let macs = (m * k * n) as f64;
        e8_bench_rows.push(format!(
            "{{\"op\":\"e8_tabulated\",\"shape\":\"{m}x{k}x{n}\",\"parity\":\"PASS\",\"uor_rust_us\":{uor_med:.2},\"omega_om_us\":{om_med:.2},\"uor_gmac_s\":{:.4},\"omega_gmac_s\":{:.4},\"ratio_om_over_uor\":{:.3}}}",
            macs / (uor_med * 1e3),
            macs / (om_med * 1e3),
            om_med / uor_med
        ));
    }

    let mut all = Vec::new();
    all.extend(i8_bench_rows);
    all.extend(trop_bench_rows);
    all.extend(e8_bench_rows);

    println!(
        "{{\"gate\":\"OMEGA_UOR_MATMUL_CD22\",\"status\":\"PASS\",\"forbid_unsafe\":true,\"refusal_alive\":true,\"self_test\":[{},{},{}],\"uor_available_i8_kernels\":{},\"benchmarks\":[{}]}}",
        st[0],
        st[1],
        st[2],
        uor_matmul::kernels::available_i8().count(),
        all.join(",")
    );
}
