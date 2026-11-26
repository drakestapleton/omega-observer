#!/bin/sh
# Safe exclusive spark-window runner for Game #3 (Simultaneous Full-APU Co-Execution).
# Guarantees:
#   - Records CLAIM / RELEASE on ~/handoffs/BOARD.md
#   - Acquires exclusive spark-window (--gb10 exclusive --quiet exclusive --wait)
#   - EXIT trap ALWAYS closes spark-window and records RELEASE even on error
#   - Never opens /dev/nvidia*, never swaps drivers, never touches UEFI/SPI
set -eu

WORK_DIR="${HOME}/omega-bench-spark/apu-uor"
OUT_JSON="${WORK_DIR}/apu_gb10_coexec_receipt.json"
BOARD="${HOME}/handoffs/BOARD.md"
OMC="${HOME}/omega-bench-spark/omega-mv/seed/out/omc"
WID=""

cleanup() {
  rc=$?
  if [ -n "${WID}" ]; then
    spark-window close "${WID}" >/dev/null 2>&1 || true
    printf '%s RELEASE apu-gb10 (%s) to all: Game #3 Full-APU co-execution complete (rc=%s)\n' \
      "$(date -u +%FT%H:%MZ)" "${WID}" "${rc}" >> "${BOARD}"
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

mkdir -p "${WORK_DIR}"

echo "=== Pre-flight checks ==="
ls -la /dev/aien-gpu
if ls /dev/nvidia* >/dev/null 2>&1; then
  echo "ERROR: /dev/nvidia* unexpectedly present; aborting per zero-nvidia rule" >&2
  exit 1
fi
grep -E "MemTotal|MemFree|MemAvailable|Mapped" /proc/meminfo
spark-window status || true

echo "=== Build pure-OM-2 FIPS 180-4 SHA-256 verifier via pinned omc ==="
"${OMC}" < "${WORK_DIR}/om_sha256_merkle.om" > "${WORK_DIR}/om_sha256_merkle.tmp"
chmod +x "${WORK_DIR}/om_sha256_merkle.tmp"
mv -f "${WORK_DIR}/om_sha256_merkle.tmp" "${WORK_DIR}/om_sha256_merkle"
ABC_DIGEST="$(printf 'abc' | "${WORK_DIR}/om_sha256_merkle")"
echo "om_sha256_merkle('abc') = ${ABC_DIGEST}"
if [ "${ABC_DIGEST}" != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" ]; then
  echo "ERROR: pure-OM-2 SHA-256 NIST vector failed!" >&2
  exit 1
fi

echo "=== Claiming ~/handoffs/BOARD.md + opening exclusive spark-window ==="
printf '%s CLAIM apu-gb10 to all: Game #3 Simultaneous Full-APU Co-Execution on /dev/aien-gpu + 20 Grace cores (~2 min, exclusive spark-window)\n' \
  "$(date -u +%FT%H:%MZ)" >> "${BOARD}"

WID="$(spark-window open apu-uor-coexec --lease 10 --gb10 exclusive --quiet exclusive --wait | tail -n 1)"
echo "Opened exclusive spark-window: ${WID}"

spark-window run spark-receipt apu-uor-coexec -- \
  python3 "${WORK_DIR}/apu_gb10_coexec.py" \
    --om-sha-bin "${WORK_DIR}/om_sha256_merkle" \
    --gpu-iters 3000 \
    --trials 3 \
    --cpu-shape 8x512x2048 \
    --out-json "${OUT_JSON}"

echo "=== Closing spark-window cleanly ==="
spark-window close "${WID}"
printf '%s RELEASE apu-gb10 (%s) to all: Game #3 Full-APU co-execution PASS (receipt=%s)\n' \
  "$(date -u +%FT%H:%MZ)" "${WID}" "${OUT_JSON}" >> "${BOARD}"
WID=""

echo "=== Post-close spark-window status ==="
spark-window status
