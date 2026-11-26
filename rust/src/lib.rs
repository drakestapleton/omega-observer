#![forbid(unsafe_code)]
//! Zero-`unsafe` persistent binary-pipe bridge to pure seeded-OM-2 `omega_uor_worker`.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use uor_matmul_codec::E8_I8;
use uor_matmul_core::Trop;

pub const WIRE_MAGIC: u32 = 0x4F55_4F52; // "OUOR"
pub const OP_GEMM_I8_EXACT: u32 = 1;
pub const OP_GEMM_TROP_I8: u32 = 2;
pub const OP_GEMM_E8_TABULATED: u32 = 3;
pub const OP_SELF_TEST: u32 = 4;

#[derive(Debug)]
pub enum WorkerError {
    Io(io::Error),
    InvalidShape(&'static str),
    RemoteStatus(u32),
    BadReplyLen { expected: usize, got: usize },
}

impl From<io::Error> for WorkerError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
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
        let abs = std::fs::canonicalize(worker_path)?;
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
        let res = self.raw_call(WIRE_MAGIC, OP_GEMM_E8_TABULATED, &payload);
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
}

impl Drop for OmegaUorWorker {
    fn drop(&mut self) {
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
