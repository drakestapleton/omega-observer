#!/usr/bin/env python3
"""
Game #3: Simultaneous Full-APU Co-Execution on DGX Spark GB10
(/dev/aien-gpu 48 SM121 SMs + 20 Grace ARMv9 Cores: 10x X925 + 10x A725)
Zero CUDA, Zero nvidia.ko, Zero /dev/nvidia*, Pure Seeded-OM-2 Compute on BOTH GPU & CPU.

Arms measured inside an exclusive spark-window:
  - CD-22 Reference Gate: omega-uor-adapter (Rust uor-matmul vs pure-OM-2 omega-uor-worker)
  - Arm 0 (Canonical Quick Probe): ollm-gb10 nvfp4 4096 4096 8192 20
  - Arm 1 (Standalone GPU-only): ollm-gb10 nvfp4 4096 4096 8192 <iters> (3 trials, CPU idle)
  - Arm 2 (Standalone CPU-only 20-core): 20 pinned pure-OM-2 omega-uor-worker processes
          (CPUs 0..19) running E8_I8 8x512x2048 + CD-22 bit-exact verification + SHA-256
          Merkle chaining (3 trials x 2.0s, GPU idle)
  - Arm 3 (Simultaneous Full-APU 20-of-20): ALL 20 pinned CPU workers (CPUs 0..19) +
          ollm-gb10 nvfp4 4096 4096 8192 <iters> on /dev/aien-gpu during the EXACT same
          wall-clock window (3 trials). CPU throughput is counted STRICTLY over ops whose
          [t_start, t_end] falls wholly inside the active GPU interior overlap window!
  - Arm 3b (Simultaneous Full-APU 19-Worker + 1 A725 GPU-Feeder Core): 19 pinned CPU workers
          (CPUs 1..19: all 10x X925 + 9x A725) + ollm-gb10 pinned to A725 CPU 0, isolating
          NVLink-C2C/silicon contention from OS time-slicing of the GPU host polling loop.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WIRE_MAGIC = 0x4F554F52  # "OUOR"
OP_GEMM_E8_TABULATED = 3
OP_SELF_TEST = 4

# Physical DGX Spark Grace interleaved topology (verified via lscpu -e)
A725_CPUS = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
X925_CPUS = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
ALL_CPUS = list(range(20))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def om_sha256_bytes(om_sha_bin: str, data: bytes) -> str:
    p = subprocess.run([om_sha_bin], input=data, capture_output=True, check=True)
    return p.stdout.decode("ascii").strip()


def load_e8_i8_from_rs(e8_rs_path: str) -> bytes:
    """Parse exact 256x8 E8_I8 codebook bytes directly from pinned UOR-Foundation/uor-matmul e8.rs."""
    src = Path(e8_rs_path).read_text(encoding="utf-8")
    m = re.search(r"pub static E8_I8:\s*\[\[i8;\s*BLOCK\];\s*ENTRIES\]\s*=\s*\[(.*?)\];", src, re.S)
    if not m:
        raise RuntimeError(f"Could not parse E8_I8 table from {e8_rs_path}")
    nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    if len(nums) != 2048:
        raise RuntimeError(f"Expected 2048 E8_I8 entries, got {len(nums)}")
    return bytes((v & 0xFF) for v in nums)


def lcg_seq(length: int, seed: int):
    s = (seed ^ 0x243F6A8885A308D3) & 0xFFFFFFFFFFFFFFFF
    out = [0] * length
    for i in range(length):
        s = (s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        out[i] = s
    return out


def build_e8_payload_and_golden(e8_bytes: bytes, m: int, k: int, n: int):
    """Build exact OP_GEMM_E8_TABULATED payload matching omega-observer/rust/src/main.rs."""
    assert k % 8 == 0
    blocks = k // 8
    a_seq = lcg_seq(m * k, 0x707 + m)
    a_i8 = [((x % 255) - 127) for x in a_seq]
    a_bytes = bytes((v & 0xFF) for v in a_i8)

    w_seq = lcg_seq(n * blocks, 0x808 + n)
    w_u8 = [(x & 255) for x in w_seq]
    w_bytes = bytes(w_u8)

    # Exact reference computation (tabulated E8_I8 in exact Python arbitrary-precision int)
    e8_signed = [b - 256 if b >= 128 else b for b in e8_bytes]
    c_golden = [0] * (m * n)
    for row in range(m):
        row_off = row * k
        acc = [0] * n
        for blk in range(blocks):
            a8 = a_i8[row_off + blk * 8 : row_off + blk * 8 + 8]
            slab = [0] * 256
            for code in range(256):
                co = code * 8
                slab[code] = (
                    a8[0] * e8_signed[co]
                    + a8[1] * e8_signed[co + 1]
                    + a8[2] * e8_signed[co + 2]
                    + a8[3] * e8_signed[co + 3]
                    + a8[4] * e8_signed[co + 4]
                    + a8[5] * e8_signed[co + 5]
                    + a8[6] * e8_signed[co + 6]
                    + a8[7] * e8_signed[co + 7]
                )
            for j in range(n):
                acc[j] += slab[w_u8[j * blocks + blk]]
        c_golden[row * n : (row + 1) * n] = acc

    golden_bytes = struct.pack(f"<{m * n}q", *c_golden)
    payload = struct.pack("<III", m, k, n) + e8_bytes + a_bytes + w_bytes
    frame = struct.pack("<III", WIRE_MAGIC, OP_GEMM_E8_TABULATED, len(payload)) + payload
    return frame, golden_bytes


def merkle_root_sha256(leaves: list[bytes], om_sha_bin: str | None = None) -> str:
    """Compute binary SHA-256 Merkle root over 32-byte leaves; verify with pure-OM-2 SHA-256 if provided."""
    assert len(leaves) > 0
    level = list(leaves)
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    py_hex = level[0].hex()
    if om_sha_bin:
        # Re-verify every internal combine via pure seeded-OM-2 FIPS 180-4 SHA-256
        om_level = list(leaves)
        while len(om_level) > 1:
            nxt = []
            for i in range(0, len(om_level), 2):
                left = om_level[i]
                right = om_level[i + 1] if (i + 1) < len(om_level) else left
                nxt.append(bytes.fromhex(om_sha256_bytes(om_sha_bin, left + right)))
            om_level = nxt
        om_hex = om_level[0].hex()
        if om_hex != py_hex:
            raise RuntimeError(f"OM-2 SHA-256 Merkle mismatch: om={om_hex} py={py_hex}")
    return py_hex


def read_exact(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError(f"Short read from worker: got {len(buf)} of {n}")
        buf.extend(chunk)
    return bytes(buf)


def write_all(fd: int, data: bytes):
    mv = memoryview(data)
    off = 0
    total = len(data)
    while off < total:
        n = os.write(fd, mv[off:])
        if n <= 0:
            raise OSError("Short write to worker")
        off += n


def cpu_worker_proc(
    cpu_id: int,
    worker_bin: str,
    frame: bytes,
    golden_bytes: bytes,
    ready_q: mp.Queue,
    start_evt: mp.Event,
    stop_evt: mp.Event,
    result_q: mp.Queue,
):
    """Dedicated OS process pinned to cpu_id driving one persistent pure-OM-2 omega-uor-worker."""
    os.sched_setaffinity(0, {cpu_id})

    # Spawn pure-OM-2 worker pinned to the exact same physical Grace core
    proc = subprocess.Popen(
        [worker_bin],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        preexec_fn=lambda: os.sched_setaffinity(0, {cpu_id}),
    )
    in_fd = proc.stdin.fileno()
    out_fd = proc.stdout.fileno()

    try:
        # 1. OP_SELF_TEST check
        st_req = struct.pack("<III", WIRE_MAGIC, OP_SELF_TEST, 0)
        write_all(in_fd, st_req)
        rhd = read_exact(out_fd, 8)
        st, olen = struct.unpack("<II", rhd)
        assert st == 0 and olen == 24, f"cpu {cpu_id} self_test bad header {(st, olen)}"
        st_vals = struct.unpack("<3q", read_exact(out_fd, 24))
        assert st_vals == (134, 10, 64), f"cpu {cpu_id} self_test mismatch {st_vals}"

        # 2. Warmup + golden CD-22 check (2 warmups)
        out_want = len(golden_bytes)
        for _ in range(2):
            write_all(in_fd, frame)
            rhd = read_exact(out_fd, 8)
            st, olen = struct.unpack("<II", rhd)
            assert st == 0 and olen == out_want
            out = read_exact(out_fd, olen)
            assert out == golden_bytes, f"cpu {cpu_id} warmup CD-22 parity mismatch!"

        ready_q.put(cpu_id)
        start_evt.wait()

        # 3. Timed compute + CD-22 exact check + SHA-256 Merkle chain loop
        chain = hashlib.sha256(struct.pack("<I", cpu_id)).digest()
        timestamps = []  # list of (t_start_ns, t_end_ns)
        mismatches = 0

        while not stop_evt.is_set():
            t0 = time.monotonic_ns()
            write_all(in_fd, frame)
            rhd = read_exact(out_fd, 8)
            st, olen = struct.unpack("<II", rhd)
            out = read_exact(out_fd, olen)
            if st != 0 or olen != out_want or out != golden_bytes:
                mismatches += 1
            chain = hashlib.sha256(chain + out).digest()
            t1 = time.monotonic_ns()
            timestamps.append((t0, t1))

        result_q.put(
            {
                "cpu_id": cpu_id,
                "cluster": "X925" if cpu_id in X925_CPUS else "A725",
                "total_ops": len(timestamps),
                "mismatches": mismatches,
                "leaf_sha256": chain.hex(),
                "timestamps": timestamps,
            }
        )
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            proc.kill()


def parse_nvfp4_line(stdout: str):
    """Parse `NVFP4 M N K ITERS wall_ns tflops_x100 pct_peak_x100 expected got checked bad INREG_OMMA_MICROBENCH PASS`."""
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("NVFP4 "):
            parts = line.split()
            if len(parts) < 14:
                raise RuntimeError(f"Malformed NVFP4 output: {line}")
            m, n, k, iters = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            wall_ns = int(parts[5])
            tflops_x100 = int(parts[6])
            pct_peak_x100 = int(parts[7])
            expected = int(parts[8])
            got = int(parts[9])
            checked = int(parts[10])
            bad = int(parts[11])
            kind = parts[12]
            verdict = parts[13]
            return {
                "raw_line": line,
                "m": m,
                "n": n,
                "k": k,
                "iters": iters,
                "wall_ns": wall_ns,
                "wall_ms": round(wall_ns / 1e6, 3),
                "tflops": round(tflops_x100 / 100.0, 2),
                "tflops_exact": round((2.0 * m * n * k * iters) / (wall_ns * 1e3), 4),
                "pct_peak": round(pct_peak_x100 / 100.0, 2),
                "expected": expected,
                "got": got,
                "checked": checked,
                "bad": bad,
                "kernel_kind": kind,
                "verdict": verdict,
            }
    raise RuntimeError(f"No NVFP4 line found in stdout:\n{stdout}")


def run_gpu_once(ollm_bin: str, m: int, n: int, k: int, iters: int, pin_cpu: int | None = None):
    cmd = [ollm_bin, "nvfp4", str(m), str(n), str(k), str(iters)]
    if pin_cpu is not None:
        cmd = ["taskset", "-c", str(pin_cpu)] + cmd
    t0 = time.monotonic_ns()
    p = subprocess.run(cmd, capture_output=True, text=True)
    t1 = time.monotonic_ns()
    if p.returncode != 0:
        raise RuntimeError(f"ollm-gb10 failed rc={p.returncode}: stdout={p.stdout} stderr={p.stderr}")
    parsed = parse_nvfp4_line(p.stdout)
    parsed["proc_start_ns"] = t0
    parsed["proc_end_ns"] = t1
    parsed["proc_wall_ms"] = round((t1 - t0) / 1e6, 3)
    parsed["pin_cpu"] = pin_cpu
    return parsed


def summarize_cpu_window(
    worker_results: list[dict],
    win_start_ns: int,
    win_end_ns: int,
    macs_per_op: int,
    out_bytes_per_op: int,
    om_sha_bin: str,
):
    win_s = (win_end_ns - win_start_ns) / 1e9
    assert win_s > 0.1, f"Window too short: {win_s}s"

    per_core = []
    x925_ops = 0
    a725_ops = 0
    total_ops = 0
    total_mismatches = 0
    leaves = []

    worker_results_sorted = sorted(worker_results, key=lambda r: r["cpu_id"])
    for r in worker_results_sorted:
        in_win = sum(1 for (ts, te) in r["timestamps"] if ts >= win_start_ns and te <= win_end_ns)
        gmac_s = (in_win * macs_per_op) / (win_s * 1e9)
        per_core.append(
            {
                "cpu_id": r["cpu_id"],
                "cluster": r["cluster"],
                "ops_in_window": in_win,
                "total_ops": r["total_ops"],
                "gmac_s": round(gmac_s, 4),
                "mismatches": r["mismatches"],
                "leaf_sha256": r["leaf_sha256"],
            }
        )
        total_ops += in_win
        total_mismatches += r["mismatches"]
        if r["cluster"] == "X925":
            x925_ops += in_win
        else:
            a725_ops += in_win
        leaves.append(bytes.fromhex(r["leaf_sha256"]))

    merkle_root = merkle_root_sha256(leaves, om_sha_bin=om_sha_bin)
    total_macs = total_ops * macs_per_op
    total_gmac_s = total_macs / (win_s * 1e9)
    x925_gmac_s = (x925_ops * macs_per_op) / (win_s * 1e9)
    a725_gmac_s = (a725_ops * macs_per_op) / (win_s * 1e9)
    sha256_mb_s = (total_ops * out_bytes_per_op) / (win_s * 1e6)

    return {
        "window_s": round(win_s, 4),
        "active_cores": len(worker_results_sorted),
        "total_ops_in_window": total_ops,
        "x925_ops_in_window": x925_ops,
        "a725_ops_in_window": a725_ops,
        "total_macs_in_window": total_macs,
        "total_gmac_s": round(total_gmac_s, 4),
        "x925_gmac_s": round(x925_gmac_s, 4),
        "a725_gmac_s": round(a725_gmac_s, 4),
        "sha256_hashed_mb_s": round(sha256_mb_s, 2),
        "total_mismatches": total_mismatches,
        "cd22_parity": "PASS" if total_mismatches == 0 else "FAIL",
        "merkle_root_sha256": merkle_root,
        "merkle_verified_om2_sha256": True,
        "per_core": per_core,
    }


def run_cpu_pool(
    cpus: list[int],
    worker_bin: str,
    frame: bytes,
    golden_bytes: bytes,
    duration_s: float,
    macs_per_op: int,
    om_sha_bin: str,
    gpu_fn=None,
):
    """
    Launch pinned CPU workers across `cpus`.
    If gpu_fn is None: standalone CPU-only run for `duration_s` (with 200ms ramp-in/out trimmed).
    If gpu_fn is provided: ramp CPU workers for 250ms, run gpu_fn() concurrently while ALL CPU
    workers keep running, ramp out 250ms after gpu_fn finishes, and measure CPU strictly inside
    the interior overlap window [gpu_start + 200ms, gpu_end - 100ms].
    """
    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    result_q = ctx.Queue()
    start_evt = ctx.Event()
    stop_evt = ctx.Event()

    procs = []
    for cpu_id in cpus:
        p = ctx.Process(
            target=cpu_worker_proc,
            args=(cpu_id, worker_bin, frame, golden_bytes, ready_q, start_evt, stop_evt, result_q),
        )
        p.start()
        procs.append(p)

    # Wait until every pinned worker finished self_test + warmup
    for _ in cpus:
        ready_q.get(timeout=30)

    t_pool_start = time.monotonic_ns()
    start_evt.set()

    gpu_res = None
    if gpu_fn is None:
        time.sleep(0.20)
        win_start = time.monotonic_ns()
        time.sleep(duration_s)
        win_end = time.monotonic_ns()
        time.sleep(0.10)
    else:
        # Ramp CPU pool to 100% saturation BEFORE GPU opens /dev/aien-gpu
        time.sleep(0.25)
        gpu_res = gpu_fn()
        # Keep CPU pool saturated 250ms AFTER GPU exits so entire GPU lifetime is covered
        time.sleep(0.25)
        # Strict interior overlap window guaranteed 100% inside active SM121 GPU loop
        # (ollm-gb10 open+fill+1 warmup takes ~50-80ms; teardown+verify takes <20ms)
        win_start = gpu_res["proc_start_ns"] + 200_000_000
        win_end = gpu_res["proc_end_ns"] - 100_000_000

    stop_evt.set()
    t_pool_end = time.monotonic_ns()

    worker_results = []
    for _ in cpus:
        worker_results.append(result_q.get(timeout=30))
    for p in procs:
        p.join(timeout=10)
        if p.exitcode != 0:
            raise RuntimeError(f"Worker process exited with code {p.exitcode}")

    cpu_summary = summarize_cpu_window(
        worker_results,
        win_start_ns=win_start,
        win_end_ns=win_end,
        macs_per_op=macs_per_op,
        out_bytes_per_op=len(golden_bytes),
        om_sha_bin=om_sha_bin,
    )
    cpu_summary["pool_wall_ms"] = round((t_pool_end - t_pool_start) / 1e6, 3)
    if gpu_res is not None:
        cpu_summary["overlap_proof"] = {
            "cpu_pool_start_ns": t_pool_start,
            "gpu_proc_start_ns": gpu_res["proc_start_ns"],
            "overlap_window_start_ns": win_start,
            "overlap_window_end_ns": win_end,
            "gpu_proc_end_ns": gpu_res["proc_end_ns"],
            "cpu_pool_end_ns": t_pool_end,
            "cpu_started_before_gpu_ms": round((gpu_res["proc_start_ns"] - t_pool_start) / 1e6, 2),
            "cpu_ended_after_gpu_ms": round((t_pool_end - gpu_res["proc_end_ns"]) / 1e6, 2),
            "strict_interior_overlap_ms": round((win_end - win_start) / 1e6, 2),
            "gpu_internal_kernel_ms": gpu_res["wall_ms"],
        }
    return cpu_summary, gpu_res


def collect_env_info(ollm_bin: str, worker_bin: str, omc_bin: str, om_sha_bin: str):
    dev_aien = os.path.exists("/dev/aien-gpu")
    dev_nvidia = [p for p in os.listdir("/dev") if p.startswith("nvidia")]
    lsmod_out = run_cmd(["lsmod"]).stdout
    nvidia_mods = [ln.split()[0] for ln in lsmod_out.splitlines() if "nvidia" in ln.lower()]
    aien_mods = [ln.split()[0] for ln in lsmod_out.splitlines() if "aien" in ln.lower()]
    ldd_ollm = run_cmd(["ldd", ollm_bin])
    ldd_worker = run_cmd(["ldd", worker_bin])
    ldd_sha = run_cmd(["ldd", om_sha_bin])

    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemFree", "MemAvailable", "Mapped"):
            meminfo[k] = v.strip()

    return {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "dev_aien_gpu_present": dev_aien,
        "dev_nvidia_nodes": dev_nvidia,
        "nvidia_kernel_modules": nvidia_mods,
        "aien_kernel_modules": aien_mods,
        "zero_nvidia_ko": len(nvidia_mods) == 0,
        "zero_dev_nvidia": len(dev_nvidia) == 0,
        "ollm_gb10": {
            "path": ollm_bin,
            "sha256": sha256_file(ollm_bin),
            "size_bytes": os.path.getsize(ollm_bin),
            "ldd": (ldd_ollm.stdout + ldd_ollm.stderr).strip(),
            "static_zero_cuda": "not a dynamic executable" in (ldd_ollm.stdout + ldd_ollm.stderr),
        },
        "omega_uor_worker": {
            "path": worker_bin,
            "sha256": sha256_file(worker_bin),
            "size_bytes": os.path.getsize(worker_bin),
            "ldd": (ldd_worker.stdout + ldd_worker.stderr).strip(),
        },
        "om_sha256_merkle": {
            "path": om_sha_bin,
            "sha256": sha256_file(om_sha_bin),
            "size_bytes": os.path.getsize(om_sha_bin),
            "ldd": (ldd_sha.stdout + ldd_sha.stderr).strip(),
        },
        "pinned_omc_sha256": sha256_file(omc_bin),
        "meminfo": meminfo,
        "loadavg_start": os.getloadavg(),
        "spark_window_id": os.environ.get("SPARK_WINDOW"),
        "aiengb10_lock_held": os.environ.get("AIEN_GB10_LOCK_HELD"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollm-bin", default="/home/drakestapleton/work/helix-nvfp4-live/build/ollm-gb10")
    ap.add_argument("--worker-bin", default="/home/drakestapleton/omega-bench-spark/omega-observer/om/out/omega-uor-worker-linux-aarch64")
    ap.add_argument("--adapter-bin", default="/home/drakestapleton/omega-bench-spark/omega-observer/rust/target/release/omega-uor-adapter")
    ap.add_argument("--e8-rs", default="/home/drakestapleton/omega-bench-spark/uor-matmul/crates/uor-matmul-codec/src/e8.rs")
    ap.add_argument("--omc-bin", default="/home/drakestapleton/omega-bench-spark/omega-mv/seed/out/omc")
    ap.add_argument("--om-sha-bin", default="/home/drakestapleton/omega-bench-spark/apu-uor/om_sha256_merkle")
    ap.add_argument("--gpu-iters", type=int, default=3000)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--cpu-shape", default="8x512x2048")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    m_cpu, k_cpu, n_cpu = [int(x) for x in args.cpu_shape.split("x")]
    macs_per_op = m_cpu * k_cpu * n_cpu

    t_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[apu-gb10] starting Full-APU co-execution suite at {t_utc}", flush=True)

    env = collect_env_info(args.ollm_bin, args.worker_bin, args.omc_bin, args.om_sha_bin)
    assert env["dev_aien_gpu_present"], "/dev/aien-gpu must be present!"
    assert env["zero_dev_nvidia"], f"Unexpected /dev/nvidia* nodes: {env['dev_nvidia_nodes']}"
    assert env["zero_nvidia_ko"], f"Unexpected nvidia modules: {env['nvidia_kernel_modules']}"
    assert env["ollm_gb10"]["static_zero_cuda"], "ollm-gb10 must be statically linked zero-CUDA!"

    # Verify pure-OM-2 FIPS 180-4 SHA-256 against NIST test vector ("abc")
    abc_om = om_sha256_bytes(args.om_sha_bin, b"abc")
    abc_nist = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert abc_om == abc_nist, f"OM-2 SHA-256 NIST 'abc' mismatch: {abc_om}"
    print(f"[apu-gb10] pure-OM-2 FIPS 180-4 SHA-256 NIST 'abc' PASS: {abc_om}", flush=True)

    # 1. CD-22 Reference Gate via Rust uor-matmul omega-uor-adapter (pinned to X925 CPU 5)
    print("[apu-gb10] running CD-22 Rust uor-matmul parity gate (omega-uor-adapter)...", flush=True)
    ad = run_cmd(["taskset", "-c", "5", args.adapter_bin, args.worker_bin], check=True)
    cd22_gate = json.loads(ad.stdout.strip())
    assert cd22_gate["status"] == "PASS" and cd22_gate["forbid_unsafe"] is True
    print(f"[apu-gb10] CD-22 gate PASS: {len(cd22_gate['benchmarks'])}/9 shapes bit-exact vs Rust uor-matmul", flush=True)

    # 2. Build exact E8_I8 frame & golden output, cross-check golden hash with pure-OM-2 SHA-256
    e8_bytes = load_e8_i8_from_rs(args.e8_rs)
    frame, golden_bytes = build_e8_payload_and_golden(e8_bytes, m_cpu, k_cpu, n_cpu)
    golden_sha_py = hashlib.sha256(golden_bytes).hexdigest()
    golden_sha_om = om_sha256_bytes(args.om_sha_bin, golden_bytes)
    assert golden_sha_py == golden_sha_om, "Golden output SHA-256 mismatch between OM-2 and Python!"
    print(f"[apu-gb10] E8_I8 {args.cpu_shape} golden output ({len(golden_bytes)} B) OM-2 SHA-256={golden_sha_om}", flush=True)

    # 3. Arm 0: Canonical brief probe (ollm-gb10 nvfp4 4096 4096 8192 20)
    print("[apu-gb10] Arm 0: canonical probe ollm-gb10 nvfp4 4096 4096 8192 20...", flush=True)
    arm0 = run_gpu_once(args.ollm_bin, 4096, 4096, 8192, 20)
    assert arm0["verdict"] == "PASS" and arm0["expected"] == 8192 and arm0["got"] == 8192 and arm0["bad"] == 0
    print(f"[apu-gb10] Arm 0 PASS: {arm0['raw_line']}", flush=True)

    # 4. Arm 1: Standalone GPU-only sustained (canonical K=8192 + coarse K=131072, 3 trials each)
    print(f"[apu-gb10] Arm 1a: Standalone GPU-only (4096x4096x8192 iters={args.gpu_iters}, {args.trials} trials)...", flush=True)
    arm1_trials = []
    for t in range(args.trials):
        r = run_gpu_once(args.ollm_bin, 4096, 4096, 8192, args.gpu_iters)
        assert r["verdict"] == "PASS" and r["expected"] == 8192 and r["got"] == 8192 and r["bad"] == 0
        arm1_trials.append(r)
        print(f"  [Arm 1a trial {t+1}] {r['tflops']} TF ({r['pct_peak']}% peak), wall={r['wall_ms']} ms, proc={r['proc_wall_ms']} ms, PASS", flush=True)
    arm1_med_tf = round(statistics.median(r["tflops"] for r in arm1_trials), 2)
    arm1_med_tf_exact = round(statistics.median(r["tflops_exact"] for r in arm1_trials), 4)

    coarse_k = 131072
    coarse_iters = max(20, args.gpu_iters // 16)
    print(f"[apu-gb10] Arm 1b: Standalone GPU-only coarse-K (4096x4096x{coarse_k} iters={coarse_iters}, {args.trials} trials)...", flush=True)
    arm1b_trials = []
    for t in range(args.trials):
        r = run_gpu_once(args.ollm_bin, 4096, 4096, coarse_k, coarse_iters)
        assert r["verdict"] == "PASS" and r["expected"] == coarse_k and r["got"] == coarse_k and r["bad"] == 0
        arm1b_trials.append(r)
        print(f"  [Arm 1b trial {t+1}] {r['tflops']} TF ({r['pct_peak']}% peak), wall={r['wall_ms']} ms, proc={r['proc_wall_ms']} ms, PASS", flush=True)
    arm1b_med_tf = round(statistics.median(r["tflops"] for r in arm1b_trials), 2)
    arm1b_med_tf_exact = round(statistics.median(r["tflops_exact"] for r in arm1b_trials), 4)

    # 5. Arm 2: Standalone CPU-only 20-core (3 trials x 2.0s)
    print(f"[apu-gb10] Arm 2: Standalone CPU-only 20-core (CPUs 0..19, {args.trials} trials x 2.0s)...", flush=True)
    arm2_trials = []
    for t in range(args.trials):
        c, _ = run_cpu_pool(ALL_CPUS, args.worker_bin, frame, golden_bytes, 2.0, macs_per_op, args.om_sha_bin, gpu_fn=None)
        assert c["cd22_parity"] == "PASS" and c["total_mismatches"] == 0
        arm2_trials.append(c)
        print(
            f"  [Arm 2 trial {t+1}] total={c['total_gmac_s']:.2f} Gmac/s (X925={c['x925_gmac_s']:.2f}, A725={c['a725_gmac_s']:.2f}), "
            f"ops={c['total_ops_in_window']}, sha256={c['sha256_hashed_mb_s']:.1f} MB/s, root={c['merkle_root_sha256'][:16]}... PASS",
            flush=True,
        )
    arm2_med_gmac = round(statistics.median(c["total_gmac_s"] for c in arm2_trials), 4)
    arm2_med_x925 = round(statistics.median(c["x925_gmac_s"] for c in arm2_trials), 4)
    arm2_med_a725 = round(statistics.median(c["a725_gmac_s"] for c in arm2_trials), 4)

    # 6. Arm 3a: Simultaneous Full-APU Co-Execution — 20-of-20 oversubscribed on 0.6ms K=8192 (honest CFS baseline, 3 trials)
    print(f"[apu-gb10] Arm 3a: Simultaneous Full-APU 20-of-20 (K=8192 0.6ms launches, CPUs 0..19, {args.trials} trials)...", flush=True)
    arm3_trials = []
    for t in range(args.trials):
        c, g = run_cpu_pool(
            ALL_CPUS,
            args.worker_bin,
            frame,
            golden_bytes,
            0.0,
            macs_per_op,
            args.om_sha_bin,
            gpu_fn=lambda: run_gpu_once(args.ollm_bin, 4096, 4096, 8192, args.gpu_iters),
        )
        assert g["verdict"] == "PASS" and g["expected"] == 8192 and g["got"] == 8192 and g["bad"] == 0
        assert c["cd22_parity"] == "PASS" and c["total_mismatches"] == 0
        arm3_trials.append({"gpu": g, "cpu": c})
        print(
            f"  [Arm 3a trial {t+1}] GPU={g['tflops']} TF ({g['pct_peak']}%, wall={g['wall_ms']} ms) + "
            f"CPU={c['total_gmac_s']:.2f} Gmac/s (X925={c['x925_gmac_s']:.2f}, A725={c['a725_gmac_s']:.2f}, "
            f"overlap={c['overlap_proof']['strict_interior_overlap_ms']} ms, ops={c['total_ops_in_window']}), "
            f"root={c['merkle_root_sha256'][:16]}... PASS",
            flush=True,
        )
    arm3_med_tf = round(statistics.median(tr["gpu"]["tflops"] for tr in arm3_trials), 2)
    arm3_med_tf_exact = round(statistics.median(tr["gpu"]["tflops_exact"] for tr in arm3_trials), 4)
    arm3_med_gmac = round(statistics.median(tr["cpu"]["total_gmac_s"] for tr in arm3_trials), 4)
    arm3_med_x925 = round(statistics.median(tr["cpu"]["x925_gmac_s"] for tr in arm3_trials), 4)
    arm3_med_a725 = round(statistics.median(tr["cpu"]["a725_gmac_s"] for tr in arm3_trials), 4)

    # 7. Arm 3b: Simultaneous Full-APU — 19 CPU workers (all 10x X925 + 9x A725) + 1 dedicated non-IRQ A725 GPU feeder (CPU 14), K=8192 (3 trials)
    feeder_cpu = 14
    worker_cpus_19 = [c for c in ALL_CPUS if c != feeder_cpu]
    print(f"[apu-gb10] Arm 3b: Simultaneous Full-APU (19 E8_I8 workers + dedicated A725 GPU feeder CPU {feeder_cpu}, K=8192, {args.trials} trials)...", flush=True)
    arm3b_trials = []
    for t in range(args.trials):
        c, g = run_cpu_pool(
            worker_cpus_19,
            args.worker_bin,
            frame,
            golden_bytes,
            0.0,
            macs_per_op,
            args.om_sha_bin,
            gpu_fn=lambda: run_gpu_once(args.ollm_bin, 4096, 4096, 8192, args.gpu_iters, pin_cpu=feeder_cpu),
        )
        assert g["verdict"] == "PASS" and g["expected"] == 8192 and g["got"] == 8192 and g["bad"] == 0
        assert c["cd22_parity"] == "PASS" and c["total_mismatches"] == 0
        arm3b_trials.append({"gpu": g, "cpu": c})
        print(
            f"  [Arm 3b trial {t+1}] GPU={g['tflops']} TF ({g['pct_peak']}%, wall={g['wall_ms']} ms) + "
            f"CPU(19c)={c['total_gmac_s']:.2f} Gmac/s (X925={c['x925_gmac_s']:.2f}, A725_9c={c['a725_gmac_s']:.2f}, "
            f"overlap={c['overlap_proof']['strict_interior_overlap_ms']} ms, ops={c['total_ops_in_window']}), "
            f"root={c['merkle_root_sha256'][:16]}... PASS",
            flush=True,
        )
    arm3b_med_tf = round(statistics.median(tr["gpu"]["tflops"] for tr in arm3b_trials), 2)
    arm3b_med_tf_exact = round(statistics.median(tr["gpu"]["tflops_exact"] for tr in arm3b_trials), 4)
    arm3b_med_gmac = round(statistics.median(tr["cpu"]["total_gmac_s"] for tr in arm3b_trials), 4)
    arm3b_med_x925 = round(statistics.median(tr["cpu"]["x925_gmac_s"] for tr in arm3b_trials), 4)
    arm3b_med_a725 = round(statistics.median(tr["cpu"]["a725_gmac_s"] for tr in arm3b_trials), 4)

    # 8. Arm 3c: Simultaneous Full-APU — ALL 20 Grace cores (0..19) + Coarse-Grained K=131072 GPU launches (16x fewer host kicks, 3 trials)
    print(f"[apu-gb10] Arm 3c: Simultaneous Full-APU ALL 20 cores (0..19) + coarse-K GPU (4096x4096x{coarse_k} iters={coarse_iters}, {args.trials} trials)...", flush=True)
    arm3c_trials = []
    for t in range(args.trials):
        c, g = run_cpu_pool(
            ALL_CPUS,
            args.worker_bin,
            frame,
            golden_bytes,
            0.0,
            macs_per_op,
            args.om_sha_bin,
            gpu_fn=lambda: run_gpu_once(args.ollm_bin, 4096, 4096, coarse_k, coarse_iters),
        )
        assert g["verdict"] == "PASS" and g["expected"] == coarse_k and g["got"] == coarse_k and g["bad"] == 0
        assert c["cd22_parity"] == "PASS" and c["total_mismatches"] == 0
        arm3c_trials.append({"gpu": g, "cpu": c})
        print(
            f"  [Arm 3c trial {t+1}] GPU={g['tflops']} TF ({g['pct_peak']}%, wall={g['wall_ms']} ms) + "
            f"CPU(20c)={c['total_gmac_s']:.2f} Gmac/s (X925={c['x925_gmac_s']:.2f}, A725={c['a725_gmac_s']:.2f}, "
            f"overlap={c['overlap_proof']['strict_interior_overlap_ms']} ms, ops={c['total_ops_in_window']}), "
            f"root={c['merkle_root_sha256'][:16]}... PASS",
            flush=True,
        )
    arm3c_med_tf = round(statistics.median(tr["gpu"]["tflops"] for tr in arm3c_trials), 2)
    arm3c_med_tf_exact = round(statistics.median(tr["gpu"]["tflops_exact"] for tr in arm3c_trials), 4)
    arm3c_med_gmac = round(statistics.median(tr["cpu"]["total_gmac_s"] for tr in arm3c_trials), 4)
    arm3c_med_x925 = round(statistics.median(tr["cpu"]["x925_gmac_s"] for tr in arm3c_trials), 4)
    arm3c_med_a725 = round(statistics.median(tr["cpu"]["a725_gmac_s"] for tr in arm3c_trials), 4)

    # Check kernel dmesg tail for any aien_gpu / MMU fault messages (non-privileged dmesg may be restricted; handle gracefully)
    dmesg_p = run_cmd(["dmesg", "-T"])
    if dmesg_p.returncode == 0:
        fault_lines = [ln for ln in dmesg_p.stdout.splitlines()[-200:] if "aien" in ln.lower() or "fault" in ln.lower()]
    else:
        fault_lines = ["dmesg_restricted_nonroot"]

    summary = {
        "gpu_standalone_k8192_median_tflops": arm1_med_tf,
        "gpu_standalone_k8192_median_tflops_exact": arm1_med_tf_exact,
        "gpu_standalone_k131072_median_tflops": arm1b_med_tf,
        "gpu_standalone_k131072_median_tflops_exact": arm1b_med_tf_exact,
        "cpu_standalone_20core_median_gmac_s": arm2_med_gmac,
        "cpu_standalone_10x_x925_median_gmac_s": arm2_med_x925,
        "cpu_standalone_10x_a725_median_gmac_s": arm2_med_a725,
        "coexec_3a_20of20_k8192_gpu_median_tflops": arm3_med_tf,
        "coexec_3a_20of20_k8192_gpu_retention_pct": round((arm3_med_tf_exact / arm1_med_tf_exact) * 100.0, 2),
        "coexec_3a_20of20_k8192_cpu_median_gmac_s": arm3_med_gmac,
        "coexec_3a_20of20_k8192_cpu_retention_pct": round((arm3_med_gmac / arm2_med_gmac) * 100.0, 2),
        "coexec_3b_19plus1_k8192_gpu_median_tflops": arm3b_med_tf,
        "coexec_3b_19plus1_k8192_gpu_retention_pct": round((arm3b_med_tf_exact / arm1_med_tf_exact) * 100.0, 2),
        "coexec_3b_19plus1_k8192_cpu_median_gmac_s": arm3b_med_gmac,
        "coexec_3b_19plus1_k8192_cpu_retention_vs_20c_pct": round((arm3b_med_gmac / arm2_med_gmac) * 100.0, 2),
        "coexec_3b_19plus1_k8192_x925_median_gmac_s": arm3b_med_x925,
        "coexec_3b_19plus1_k8192_a725_9c_median_gmac_s": arm3b_med_a725,
        "coexec_3c_20of20_k131072_gpu_median_tflops": arm3c_med_tf,
        "coexec_3c_20of20_k131072_gpu_retention_pct": round((arm3c_med_tf_exact / arm1b_med_tf_exact) * 100.0, 2),
        "coexec_3c_20of20_k131072_cpu_median_gmac_s": arm3c_med_gmac,
        "coexec_3c_20of20_k131072_cpu_retention_pct": round((arm3c_med_gmac / arm2_med_gmac) * 100.0, 2),
        "coexec_3c_20of20_k131072_x925_median_gmac_s": arm3c_med_x925,
        "coexec_3c_20of20_k131072_a725_median_gmac_s": arm3c_med_a725,
        "all_gpu_checks_pass": True,
        "all_cpu_cd22_checks_pass": True,
        "all_om2_sha256_merkle_checks_pass": True,
        "verdict": "PASS",
    }

    receipt = {
        "schema": "omega-observer/apu-gb10-coexec/v2",
        "game": "Game #3 — Simultaneous Full-APU Co-Execution (DGX Spark GB10 /dev/aien-gpu + 20 Grace Cores, Zero CUDA)",
        "timestamp_utc": t_utc,
        "evidence_classes": ["MEASURED_DGX_SPARK_GB10", "MEASURED_DGX_SPARK_GRACE_A64"],
        "environment": env,
        "loadavg_end": os.getloadavg(),
        "cd22_rust_reference_gate": cd22_gate,
        "cpu_workload": {
            "op": "OP_GEMM_E8_TABULATED",
            "shape": args.cpu_shape,
            "m": m_cpu,
            "k": k_cpu,
            "n": n_cpu,
            "macs_per_op": macs_per_op,
            "output_bytes_per_op": len(golden_bytes),
            "golden_output_sha256_python": golden_sha_py,
            "golden_output_sha256_om2": golden_sha_om,
            "nist_abc_sha256_om2": abc_om,
            "grace_topology": {"a725_cpus": A725_CPUS, "x925_cpus": X925_CPUS},
        },
        "gpu_workload": {
            "command_canonical": f"{args.ollm_bin} nvfp4 4096 4096 8192 20",
            "command_sustained_k8192": f"{args.ollm_bin} nvfp4 4096 4096 8192 {args.gpu_iters}",
            "command_sustained_k131072": f"{args.ollm_bin} nvfp4 4096 4096 {coarse_k} {coarse_iters}",
            "kernel_description": "SM121 OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X in-register Tensor Core instruction-rate microbenchmark (slot 84, 500 TF hardware peak, 68 checked output/NaN-sentinel lanes) directly on sovereign /dev/aien-gpu",
            "device": "/dev/aien-gpu",
        },
        "summary": summary,
        "arm0_canonical_gpu_probe": arm0,
        "arm1a_standalone_gpu_k8192_trials": arm1_trials,
        "arm1b_standalone_gpu_k131072_trials": arm1b_trials,
        "arm2_standalone_cpu_20core_trials": arm2_trials,
        "arm3a_coexec_20of20_k8192_trials": arm3_trials,
        "arm3b_coexec_19plus1_k8192_trials": arm3b_trials,
        "arm3c_coexec_20of20_k131072_trials": arm3c_trials,
        "dmesg_aien_tail": fault_lines[-20:],
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[apu-gb10] wrote receipt to {args.out_json}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
