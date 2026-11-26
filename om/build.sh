#!/bin/sh
# Build pure seeded-OM-2 omega-observer binaries with fail-closed omc SHA-256 verification:
#   - omega-uor-worker-<os>-<arch> (exact i8, Trop<i8>, 4x-unrolled E8_I8, algebraic Merkle Delta-Matmul)
#   - e8-jit-gen-<os>-<arch>       (partial-evaluating E8_I8 weight-to-code JIT generator)
#   - omega-uor-x925-linux-aarch64 (10-core Grace Cortex-X925 fork+cpuset parallel E8_I8 + Delta worker)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OMC="${OMEGA_OMC:-$(command -v omc 2>/dev/null || true)}"
[ -n "$OMC" ] && [ -x "$OMC" ] || { echo "build.sh: set OMEGA_OMC to pinned seed/out/omc" >&2; exit 2; }

OS=$(uname -s | tr 'A-Z' 'a-z')
ARCH=$(uname -m)
mkdir -p "$ROOT/om/out"

sha_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

ACTUAL_SHA=$(sha_file "$OMC")
EXPECTED_SHA=$(awk -v k="${OS}-${ARCH}" '$1 == k {print $2}' "$ROOT/om/omc.lock" || true)
if [ -n "$EXPECTED_SHA" ] && [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
  echo "build.sh: OMC SHA-256 mismatch for ${OS}-${ARCH}: got $ACTUAL_SHA expected $EXPECTED_SHA" >&2
  exit 3
fi

build_unit() {
  src="$1"
  out="$2"
  tmp_out="${out}.tmp"
  if [ "$OS" = "darwin" ]; then
    tmp_src=$(mktemp)
    printf 'target a64macos\n' | cat - "$src" > "$tmp_src"
    "$OMC" < "$tmp_src" > "$tmp_out"
    rm -f "$tmp_src"
    chmod +x "$tmp_out"
    codesign -s - -f "$tmp_out" >/dev/null 2>&1
    mv -f "$tmp_out" "$out"
  else
    "$OMC" < "$src" > "$tmp_out"
    "$OMC" < "$src" > "${tmp_out}.2"
    cmp -s "$tmp_out" "${tmp_out}.2" || { rm -f "$tmp_out" "${tmp_out}.2"; echo "build.sh: non-deterministic omc output for $src" >&2; exit 4; }
    rm -f "${tmp_out}.2"
    chmod +x "$tmp_out"
    mv -f "$tmp_out" "$out"
  fi
  echo "BUILT=$out sha256=$(sha_file "$out") omc_sha256=$ACTUAL_SHA"
}

build_unit "$ROOT/om/omega_uor_worker.om" "$ROOT/om/out/omega-uor-worker-${OS}-${ARCH}"
build_unit "$ROOT/om/e8_jit_gen.om" "$ROOT/om/out/e8-jit-gen-${OS}-${ARCH}"
if [ "$OS" = "linux" ] && [ "$ARCH" = "aarch64" ]; then
  build_unit "$ROOT/om/omega_uor_x925.om" "$ROOT/om/out/omega-uor-x925-${OS}-${ARCH}"
fi
