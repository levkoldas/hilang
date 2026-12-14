#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-dist/release}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Building and verifying HILANG release bundle in ${OUT_DIR}..."
go run ./cmd/hibuild release --root "${REPO_ROOT}" --out "${OUT_DIR}"
go run ./cmd/hibuild verify-release --out "${OUT_DIR}"
echo "Release bundle verified: ${OUT_DIR}"
