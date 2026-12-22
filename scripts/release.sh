#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-dist/release}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HIBUILD="${REPO_ROOT}/dist/bin/hibuild"

if [ ! -x "${HIBUILD}" ]; then
  cargo build --release --bin hilang --manifest-path "${REPO_ROOT}/Cargo.toml"
  mkdir -p "${REPO_ROOT}/dist/bin"
  cp -f "${REPO_ROOT}/target/release/hilang" "${REPO_ROOT}/dist/bin/hilang"
  "${REPO_ROOT}/dist/bin/hilang" install-links "${REPO_ROOT}/dist/bin"
fi

echo "Building and verifying HILANG release bundle in ${OUT_DIR}..."
"${HIBUILD}" release --root "${REPO_ROOT}" --out "${OUT_DIR}"
"${HIBUILD}" verify-release --out "${OUT_DIR}"
echo "Release bundle verified: ${OUT_DIR}"
