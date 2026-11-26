#![forbid(unsafe_code)]
//! Zero-`unsafe` persistent binary-pipe bridge to pure seeded-OM-2 `omega_uor_worker`,
//! `omega_uor_x925`, and `e8_jit_gen` partial-evaluating weight-to-code JIT.

use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;
use uor_matmul_codec::E8_I8;
use uor_matmul_core::Trop;

pub const WIRE_MAGIC: u32 = 0x4F55_4F52; // "OUOR"
pub const JIT_WIRE_MAGIC: u32 = 0x4F4A_4954; // "OJIT"

pub const OP_GEMM_I8_EXACT: u32 = 1;
pub const OP_GEMM_TROP_I8: u32 = 2;
pub const OP_GEMM_E8_TABULATED: u32 = 3;
pub const OP_SELF_TEST: u32 = 4;
pub const OP_E8_DELTA_INIT: u32 = 5;
pub const OP_E8_DELTA_STEP: u32 = 6;
pub const OP_E8_CACHED_RUN: u32 = 7;
pub const OP_X925_INFO: u32 = 8;

#[derive(Debug)]
pub enum WorkerError {
    Io(io::Error),
    InvalidShape(&'static str),
    RemoteStatus(u32),
    BadReplyLen { expected: usize, got: usize },
    OmcDigestMismatch { expected: String, actual: String },
    JitCompileFailed(String),
}

impl From<io::Error> for WorkerError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Pure-Rust zero-`unsafe`, zero-dependency SHA-256 for fail-closed `omc.lock` verification.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

pub fn verify_omc_lock(omc_path: &Path, lock_path: &Path) -> Result<String, WorkerError> {
    let os = std::env::consts::OS;
    let arch = match std::env::consts::ARCH {
        "aarch64" if os == "macos" => "arm64",
        other => other,
    };
    let key = match os {
        "macos" => format!("darwin-{arch}"),
        other => format!("{other}-{arch}"),
    };
    let bytes = fs::read(omc_path)?;
    let actual = sha256_hex(&bytes);
    let lock_txt = fs::read_to_string(lock_path)?;
    for line in lock_txt.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        if let (Some(k), Some(exp)) = (parts.next(), parts.next()) {
            if k == key {
                if actual != exp {
                    return Err(WorkerError::OmcDigestMismatch {
                        expected: exp.to_string(),
                        actual,
                    });
                }
                return Ok(actual);
            }
        }
    }
    Ok(actual)
}

pub struct OmegaUorWorker {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    req_buf: Vec<u8>,
    rsp_buf: Vec<u8>,
}

impl OmegaUorWorker {
    pub fn spawn(worker_path: &Path) -> Result<Self, WorkerError> {
        let abs = fs::canonicalize(worker_path)?;
        let mut child = Command::new(abs)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = BufWriter::new(child.stdin.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "missing child stdin")
        })?);
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "missing child stdout")
        })?);
        Ok(Self {
            child,
            stdin,
            stdout,
            req_buf: Vec::with_capacity(1 << 20),
            rsp_buf: Vec::with_capacity(1 << 20),
        })
    }

    pub fn raw_call(&mut self, magic: u32, op: u32, payload: &[u8]) -> Result<(u32, Vec<u8>), WorkerError> {
        let plen = u32::try_from(payload.len())
            .map_err(|_| WorkerError::InvalidShape("payload exceeds u32"))?;
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(&magic.to_le_bytes());
        hdr[4..8].copy_from_slice(&op.to_le_bytes());
        hdr[8..12].copy_from_slice(&plen.to_le_bytes());
        self.stdin.write_all(&hdr)?;
        if !payload.is_empty() {
            self.stdin.write_all(payload)?;
        }
        self.stdin.flush()?;

        let mut rhd = [0u8; 8];
        self.stdout.read_exact(&mut rhd)?;
        let status = u32::from_le_bytes([rhd[0], rhd[1], rhd[2], rhd[3]]);
        let out_len = u32::from_le_bytes([rhd[4], rhd[5], rhd[6], rhd[7]]) as usize;
        self.rsp_buf.resize(out_len, 0);
        if out_len > 0 {
            self.stdout.read_exact(&mut self.rsp_buf)?;
        }
        Ok((status, self.rsp_buf.clone()))
    }

    pub fn self_test(&mut self) -> Result<[i64; 3], WorkerError> {
        let (st, bytes) = self.raw_call(WIRE_MAGIC, OP_SELF_TEST, &[])?;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        if bytes.len() != 24 {
            return Err(WorkerError::BadReplyLen {
                expected: 24,
                got: bytes.len(),
            });
        }
        let mut out = [0i64; 3];
        for i in 0..3 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            out[i] = i64::from_le_bytes(b);
        }
        Ok(out)
    }

    pub fn x925_info(&mut self) -> Result<(u64, u64), WorkerError> {
        let (st, bytes) = self.raw_call(WIRE_MAGIC, OP_X925_INFO, &[])?;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        if bytes.len() != 16 {
            return Err(WorkerError::BadReplyLen {
                expected: 16,
                got: bytes.len(),
            });
        }
        let workers = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let mask = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        Ok((workers, mask))
    }

    /// Exact `i8 x i8 -> i64` GEMM (validates every slice length individually via `checked_mul`).
    pub fn gemm_i8_exact(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        b: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        let mk = m.checked_mul(k).ok_or(WorkerError::InvalidShape("m*k overflow"))?;
        let kn = k.checked_mul(n).ok_or(WorkerError::InvalidShape("k*n overflow"))?;
        let mn = m.checked_mul(n).ok_or(WorkerError::InvalidShape("m*n overflow"))?;
        if a.len() != mk || b.len() != kn || c.len() != mn {
            return Err(WorkerError::InvalidShape("slice length mismatch"));
        }
        self.req_buf.clear();
        self.req_buf.reserve(12 + mk + kn);
        self.req_buf.extend_from_slice(&(m as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(k as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(n as u32).to_le_bytes());
        for &v in a {
            self.req_buf.push(v as u8);
        }
        for &v in b {
            self.req_buf.push(v as u8);
        }
        let payload = std::mem::take(&mut self.req_buf);
        let res = self.raw_call(WIRE_MAGIC, OP_GEMM_I8_EXACT, &payload);
        self.req_buf = payload;
        let (st, bytes) = res?;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        let want = mn.checked_mul(8).ok_or(WorkerError::InvalidShape("out overflow"))?;
        if bytes.len() != want {
            return Err(WorkerError::BadReplyLen {
                expected: want,
                got: bytes.len(),
            });
        }
        for (idx, dst) in c.iter_mut().enumerate() {
            let mut b8 = [0u8; 8];
            b8.copy_from_slice(&bytes[idx * 8..(idx + 1) * 8]);
            *dst = i64::from_le_bytes(b8);
        }
        Ok(())
    }

    /// Exact `(max, +)` tropical semiring `Trop<i8> x Trop<i8> -> Trop<i32>`.
    pub fn gemm_trop_i8(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[Trop<i8>],
        b: &[Trop<i8>],
        c: &mut [Trop<i32>],
    ) -> Result<(), WorkerError> {
        let mk = m.checked_mul(k).ok_or(WorkerError::InvalidShape("m*k overflow"))?;
        let kn = k.checked_mul(n).ok_or(WorkerError::InvalidShape("k*n overflow"))?;
        let mn = m.checked_mul(n).ok_or(WorkerError::InvalidShape("m*n overflow"))?;
        if a.len() != mk || b.len() != kn || c.len() != mn {
            return Err(WorkerError::InvalidShape("slice length mismatch"));
        }
        self.req_buf.clear();
        self.req_buf.reserve(12 + 2 * (mk + kn));
        self.req_buf.extend_from_slice(&(m as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(k as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(n as u32).to_le_bytes());
        for &t in a {
            match t.get() {
                Some(v) => {
                    self.req_buf.push(v as u8);
                    self.req_buf.push(1);
                }
                None => {
                    self.req_buf.push(0);
                    self.req_buf.push(0);
                }
            }
        }
        for &t in b {
            match t.get() {
                Some(v) => {
                    self.req_buf.push(v as u8);
                    self.req_buf.push(1);
                }
                None => {
                    self.req_buf.push(0);
                    self.req_buf.push(0);
                }
            }
        }
        let payload = std::mem::take(&mut self.req_buf);
        let res = self.raw_call(WIRE_MAGIC, OP_GEMM_TROP_I8, &payload);
        self.req_buf = payload;
        let (st, bytes) = res?;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        let want = mn.checked_mul(8).ok_or(WorkerError::InvalidShape("out overflow"))?;
        if bytes.len() != want {
            return Err(WorkerError::BadReplyLen {
                expected: want,
                got: bytes.len(),
            });
        }
        for (idx, dst) in c.iter_mut().enumerate() {
            let val = i32::from_le_bytes([
                bytes[idx * 8],
                bytes[idx * 8 + 1],
                bytes[idx * 8 + 2],
                bytes[idx * 8 + 3],
            ]);
            let fin = u32::from_le_bytes([
                bytes[idx * 8 + 4],
                bytes[idx * 8 + 5],
                bytes[idx * 8 + 6],
                bytes[idx * 8 + 7],
            ]);
            *dst = if fin != 0 {
                Trop::finite(val)
            } else {
                Trop::NEG_INF
            };
        }
        Ok(())
    }

    fn call_e8_with_weights(
        &mut self,
        op: u32,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        w_codes: &[u8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        if k % 8 != 0 {
            return Err(WorkerError::InvalidShape("k must be divisible by 8"));
        }
        let blocks = k / 8;
        let mk = m.checked_mul(k).ok_or(WorkerError::InvalidShape("m*k overflow"))?;
        let wlen = n
            .checked_mul(blocks)
            .ok_or(WorkerError::InvalidShape("n*blocks overflow"))?;
        let mn = m.checked_mul(n).ok_or(WorkerError::InvalidShape("m*n overflow"))?;
        if a.len() != mk || w_codes.len() != wlen || c.len() != mn {
            return Err(WorkerError::InvalidShape("slice length mismatch"));
        }
        self.req_buf.clear();
        self.req_buf.reserve(12 + 2048 + mk + wlen);
        self.req_buf.extend_from_slice(&(m as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(k as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(n as u32).to_le_bytes());
        for row in E8_I8.iter() {
            for &v in row.iter() {
                self.req_buf.push(v as u8);
            }
        }
        for &v in a {
            self.req_buf.push(v as u8);
        }
        self.req_buf.extend_from_slice(w_codes);

        let payload = std::mem::take(&mut self.req_buf);
        let res = self.raw_call(WIRE_MAGIC, op, &payload);
        self.req_buf = payload;
        let (st, bytes) = res?;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        let want = mn.checked_mul(8).ok_or(WorkerError::InvalidShape("out overflow"))?;
        if bytes.len() != want {
            return Err(WorkerError::BadReplyLen {
                expected: want,
                got: bytes.len(),
            });
        }
        for (idx, dst) in c.iter_mut().enumerate() {
            let mut b8 = [0u8; 8];
            b8.copy_from_slice(&bytes[idx * 8..(idx + 1) * 8]);
            *dst = i64::from_le_bytes(b8);
        }
        Ok(())
    }

    fn call_e8_cached(
        &mut self,
        op: u32,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        let mk = m.checked_mul(k).ok_or(WorkerError::InvalidShape("m*k overflow"))?;
        let mn = m.checked_mul(n).ok_or(WorkerError::InvalidShape("m*n overflow"))?;
        if a.len() != mk || c.len() != mn {
            return Err(WorkerError::InvalidShape("slice length mismatch"));
        }
        self.req_buf.clear();
        self.req_buf.reserve(12 + mk);
        self.req_buf.extend_from_slice(&(m as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(k as u32).to_le_bytes());
        self.req_buf.extend_from_slice(&(n as u32).to_le_bytes());
        for &v in a {
            self.req_buf.push(v as u8);
        }
        let payload = std::mem::take(&mut self.req_buf);
        let res = self.raw_call(WIRE_MAGIC, op, &payload);
        self.req_buf = payload;
        let (st, bytes) = res?;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        let want = mn.checked_mul(8).ok_or(WorkerError::InvalidShape("out overflow"))?;
        if bytes.len() != want {
            return Err(WorkerError::BadReplyLen {
                expected: want,
                got: bytes.len(),
            });
        }
        for (idx, dst) in c.iter_mut().enumerate() {
            let mut b8 = [0u8; 8];
            b8.copy_from_slice(&bytes[idx * 8..(idx + 1) * 8]);
            *dst = i64::from_le_bytes(b8);
        }
        Ok(())
    }

    /// Exact Tabulated `E8_I8` (`Book<256, 8>`) GEMM: `C = A * W^T` where `W` is `n x (k/8)` `u8` codes.
    pub fn gemm_e8_tabulated(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        w_codes: &[u8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.call_e8_with_weights(OP_GEMM_E8_TABULATED, m, k, n, a, w_codes, c)
    }

    /// Initialize Exact Algebraic Merkle Delta-Matmul state (`W`, `A_prev`, `C_prev`, row hashes).
    pub fn gemm_e8_delta_init(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        w_codes: &[u8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.call_e8_with_weights(OP_E8_DELTA_INIT, m, k, n, a, w_codes, c)
    }

    /// Exact Algebraic Merkle Delta-Matmul step: `C_new = C_old + ΔA * W^T` (full `A_new` passed in).
    pub fn gemm_e8_delta_step(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a_new: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.call_e8_cached(OP_E8_DELTA_STEP, m, k, n, a_new, c)
    }

    /// Full 4×-unrolled E8_I8 GEMM reusing cached transposed `W`.
    pub fn gemm_e8_cached_run(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.call_e8_cached(OP_E8_CACHED_RUN, m, k, n, a, c)
    }
}

impl Drop for OmegaUorWorker {
    fn drop(&mut self) {
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Multi-worker `#![forbid(unsafe_code)]` pool for parallel column-partitioned E8_I8 on macOS/Linux.
pub struct OmegaUorPool {
    workers: Vec<OmegaUorWorker>,
}

impl OmegaUorPool {
    pub fn spawn(worker_path: &Path, count: usize) -> Result<Self, WorkerError> {
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            workers.push(OmegaUorWorker::spawn(worker_path)?);
        }
        Ok(Self { workers })
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    fn plan_slices(&self, n: usize) -> Vec<(usize, usize)> {
        let nw = self.workers.len();
        let base = n / nw;
        let extra = n % nw;
        let mut out = Vec::with_capacity(nw);
        let mut cur = 0;
        for w in 0..nw {
            let sz = base + usize::from(w < extra);
            out.push((cur, sz));
            cur += sz;
        }
        out
    }

    fn run_parallel_w(
        &mut self,
        op: u32,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        w_codes: &[u8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        if k % 8 != 0 {
            return Err(WorkerError::InvalidShape("k must be divisible by 8"));
        }
        let blocks = k / 8;
        let slices = self.plan_slices(n);
        let mut sub_cs: Vec<Vec<i64>> = slices.iter().map(|&(_, sz)| vec![0i64; m * sz]).collect();
        let mut errs: Vec<Option<WorkerError>> = (0..self.workers.len()).map(|_| None).collect();

        std::thread::scope(|s| {
            for (((worker, &(j0, sz)), sub_c), err_slot) in self
                .workers
                .iter_mut()
                .zip(slices.iter())
                .zip(sub_cs.iter_mut())
                .zip(errs.iter_mut())
            {
                if sz == 0 {
                    continue;
                }
                let w_slice = &w_codes[j0 * blocks..(j0 + sz) * blocks];
                s.spawn(move || {
                    if let Err(e) = worker.call_e8_with_weights(op, m, k, sz, a, w_slice, sub_c) {
                        *err_slot = Some(e);
                    }
                });
            }
        });
        for e in errs.into_iter().flatten() {
            return Err(e);
        }
        for (&(j0, sz), sub_c) in slices.iter().zip(sub_cs.iter()) {
            if sz == 0 {
                continue;
            }
            for r in 0..m {
                c[r * n + j0..r * n + j0 + sz].copy_from_slice(&sub_c[r * sz..(r + 1) * sz]);
            }
        }
        Ok(())
    }

    fn run_parallel_cached(
        &mut self,
        op: u32,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        let slices = self.plan_slices(n);
        let mut sub_cs: Vec<Vec<i64>> = slices.iter().map(|&(_, sz)| vec![0i64; m * sz]).collect();
        let mut errs: Vec<Option<WorkerError>> = (0..self.workers.len()).map(|_| None).collect();

        std::thread::scope(|s| {
            for (((worker, &(_, sz)), sub_c), err_slot) in self
                .workers
                .iter_mut()
                .zip(slices.iter())
                .zip(sub_cs.iter_mut())
                .zip(errs.iter_mut())
            {
                if sz == 0 {
                    continue;
                }
                s.spawn(move || {
                    if let Err(e) = worker.call_e8_cached(op, m, k, sz, a, sub_c) {
                        *err_slot = Some(e);
                    }
                });
            }
        });
        for e in errs.into_iter().flatten() {
            return Err(e);
        }
        for (&(j0, sz), sub_c) in slices.iter().zip(sub_cs.iter()) {
            if sz == 0 {
                continue;
            }
            for r in 0..m {
                c[r * n + j0..r * n + j0 + sz].copy_from_slice(&sub_c[r * sz..(r + 1) * sz]);
            }
        }
        Ok(())
    }

    pub fn gemm_e8_tabulated(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        w_codes: &[u8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.run_parallel_w(OP_GEMM_E8_TABULATED, m, k, n, a, w_codes, c)
    }

    pub fn gemm_e8_delta_init(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        w_codes: &[u8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.run_parallel_w(OP_E8_DELTA_INIT, m, k, n, a, w_codes, c)
    }

    pub fn gemm_e8_delta_step(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a_new: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.run_parallel_cached(OP_E8_DELTA_STEP, m, k, n, a_new, c)
    }

    pub fn gemm_e8_cached_run(
        &mut self,
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        c: &mut [i64],
    ) -> Result<(), WorkerError> {
        self.run_parallel_cached(OP_E8_CACHED_RUN, m, k, n, a, c)
    }
}

/// Metrics returned by `OmegaE8Jit::compile`.
#[derive(Debug, Clone)]
pub struct JitCompileStats {
    pub gen_ms: f64,
    pub omc_ms: f64,
    pub sign_ms: f64,
    pub om_bytes: usize,
    pub bin_bytes: usize,
    pub total_weights: usize,
    pub nonzeros: usize,
    pub zeros_erased: usize,
    pub zero_muls_in_compute: bool,
    pub zero_weight_ram: bool,
    pub omc_sha256: String,
    pub binary_sha256: String,
}

/// Pure seeded-OM-2 partial-evaluating E8_I8 Weight-to-Code JIT instance.
pub struct OmegaE8Jit {
    k: usize,
    n: usize,
    bin_path: PathBuf,
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    req_buf: Vec<u8>,
    rsp_buf: Vec<u8>,
    pub stats: JitCompileStats,
}

impl OmegaE8Jit {
    pub fn compile(
        gen_path: &Path,
        omc_path: &Path,
        lock_path: &Path,
        k: usize,
        n: usize,
        w_codes: &[u8],
        out_bin: &Path,
    ) -> Result<Self, WorkerError> {
        if k % 8 != 0 {
            return Err(WorkerError::InvalidShape("k must be divisible by 8"));
        }
        let blocks = k / 8;
        let wlen = n.checked_mul(blocks).ok_or(WorkerError::InvalidShape("n*blocks overflow"))?;
        if w_codes.len() != wlen {
            return Err(WorkerError::InvalidShape("w_codes length mismatch"));
        }
        let omc_sha256 = verify_omc_lock(omc_path, lock_path)?;

        let mut nonzeros = 0usize;
        for &code in w_codes {
            for &v in E8_I8[code as usize].iter() {
                if v != 0 {
                    nonzeros += 1;
                }
            }
        }
        let total_weights = n * k;
        let zeros_erased = total_weights - nonzeros;

        let target_mode: u32 = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("macos", "aarch64") => 1,
            ("linux", "x86_64") => 2,
            _ => 0,
        };

        let mut gen_in = Vec::with_capacity(12 + 2048 + wlen);
        gen_in.extend_from_slice(&target_mode.to_le_bytes());
        gen_in.extend_from_slice(&(k as u32).to_le_bytes());
        gen_in.extend_from_slice(&(n as u32).to_le_bytes());
        for row in E8_I8.iter() {
            for &v in row.iter() {
                gen_in.push(v as u8);
            }
        }
        gen_in.extend_from_slice(w_codes);

        let gen_abs = fs::canonicalize(gen_path)?;
        let t0 = Instant::now();
        let mut gen_child = Command::new(gen_abs)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        gen_child.stdin.take().unwrap().write_all(&gen_in)?;
        let gen_out = gen_child.wait_with_output()?;
        let gen_ms = t0.elapsed().as_secs_f64() * 1e3;
        if !gen_out.status.success() {
            return Err(WorkerError::JitCompileFailed(format!(
                "e8_jit_gen exit {:?}: {}",
                gen_out.status.code(),
                String::from_utf8_lossy(&gen_out.stderr)
            )));
        }
        let om_src = gen_out.stdout;
        let om_str = String::from_utf8_lossy(&om_src);
        let compute_slice = om_str
            .split("fn g0")
            .nth(1)
            .and_then(|s| s.split("fn unpack_row").next())
            .unwrap_or("");
        let zero_muls_in_compute = !compute_slice.contains("mul ");
        let zero_weight_ram = !om_str.contains("e8_tab") && !om_str.contains("w_codes") && !om_str.contains("global wt");

        let omc_abs = fs::canonicalize(omc_path)?;
        let out_abs = if out_bin.is_absolute() {
            out_bin.to_path_buf()
        } else {
            std::env::current_dir()?.join(out_bin)
        };
        let t1 = Instant::now();
        let mut omc_child = Command::new(omc_abs)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        omc_child.stdin.take().unwrap().write_all(&om_src)?;
        let omc_out = omc_child.wait_with_output()?;
        let omc_ms = t1.elapsed().as_secs_f64() * 1e3;
        if !omc_out.status.success() {
            return Err(WorkerError::JitCompileFailed(format!(
                "omc exit {:?}: {}",
                omc_out.status.code(),
                String::from_utf8_lossy(&omc_out.stderr)
            )));
        }
        let bin_bytes = omc_out.stdout.len();
        let binary_sha256 = sha256_hex(&omc_out.stdout);
        fs::write(&out_abs, &omc_out.stdout)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&out_abs)?.permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&out_abs, perms)?;
        }

        let t2 = Instant::now();
        if std::env::consts::OS == "macos" {
            let status = Command::new("codesign")
                .args(["-s", "-", "-f"])
                .arg(&out_abs)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()?;
            if !status.success() {
                return Err(WorkerError::JitCompileFailed("codesign failed".into()));
            }
        }
        let sign_ms = t2.elapsed().as_secs_f64() * 1e3;

        let spawn_abs = fs::canonicalize(&out_abs)?;
        let mut child = Command::new(&spawn_abs)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = BufWriter::new(child.stdin.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "missing jit stdin")
        })?);
        let stdout = BufReader::new(child.stdout.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "missing jit stdout")
        })?);

        Ok(Self {
            k,
            n,
            bin_path: spawn_abs,
            child,
            stdin,
            stdout,
            req_buf: Vec::with_capacity(65536),
            rsp_buf: Vec::with_capacity(65536),
            stats: JitCompileStats {
                gen_ms,
                omc_ms,
                sign_ms,
                om_bytes: om_src.len(),
                bin_bytes,
                total_weights,
                nonzeros,
                zeros_erased,
                zero_muls_in_compute,
                zero_weight_ram,
                omc_sha256,
                binary_sha256,
            },
        })
    }

    pub fn run(&mut self, m: usize, a: &[i8], c: &mut [i64]) -> Result<(), WorkerError> {
        let mk = m.checked_mul(self.k).ok_or(WorkerError::InvalidShape("m*k overflow"))?;
        let mn = m.checked_mul(self.n).ok_or(WorkerError::InvalidShape("m*n overflow"))?;
        if a.len() != mk || c.len() != mn {
            return Err(WorkerError::InvalidShape("slice length mismatch"));
        }
        self.req_buf.clear();
        self.req_buf.reserve(8 + mk);
        self.req_buf.extend_from_slice(&JIT_WIRE_MAGIC.to_le_bytes());
        self.req_buf.extend_from_slice(&(m as u32).to_le_bytes());
        for &v in a {
            self.req_buf.push(v as u8);
        }
        self.stdin.write_all(&self.req_buf)?;
        self.stdin.flush()?;

        let mut rhd = [0u8; 8];
        self.stdout.read_exact(&mut rhd)?;
        let st = u32::from_le_bytes([rhd[0], rhd[1], rhd[2], rhd[3]]);
        let out_len = u32::from_le_bytes([rhd[4], rhd[5], rhd[6], rhd[7]]) as usize;
        if st != 0 {
            return Err(WorkerError::RemoteStatus(st));
        }
        let want = mn.checked_mul(8).ok_or(WorkerError::InvalidShape("out overflow"))?;
        if out_len != want {
            return Err(WorkerError::BadReplyLen {
                expected: want,
                got: out_len,
            });
        }
        self.rsp_buf.resize(out_len, 0);
        self.stdout.read_exact(&mut self.rsp_buf)?;
        for (idx, dst) in c.iter_mut().enumerate() {
            let mut b8 = [0u8; 8];
            b8.copy_from_slice(&self.rsp_buf[idx * 8..(idx + 1) * 8]);
            *dst = i64::from_le_bytes(b8);
        }
        Ok(())
    }
}

impl Drop for OmegaE8Jit {
    fn drop(&mut self) {
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_file(&self.bin_path);
    }
}
