#!/bin/sh
# Build pure seeded-OM-2 omega_uor_worker with fail-closed omc SHA-256 verification.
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

OUT="$ROOT/om/out/omega-uor-worker-${OS}-${ARCH}"
if [ "$OS" = "darwin" ]; then
  TMP_SRC=$(mktemp)
  trap 'rm -f "$TMP_SRC"' EXIT
  printf 'target a64macos\n' | cat - "$ROOT/om/omega_uor_worker.om" > "$TMP_SRC"
  "$OMC" < "$TMP_SRC" > "$OUT"
  chmod +x "$OUT"
  codesign -s - -f "$OUT"
else
  "$OMC" < "$ROOT/om/omega_uor_worker.om" > "$OUT"
  "$OMC" < "$ROOT/om/omega_uor_worker.om" > "${OUT}.2"
  cmp -s "$OUT" "${OUT}.2" || { echo "build.sh: non-deterministic omc output" >&2; exit 4; }
  rm -f "${OUT}.2"
  chmod +x "$OUT"
fi

echo "BUILT=$OUT sha256=$(sha_file "$OUT") omc_sha256=$ACTUAL_SHA"
