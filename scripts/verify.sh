#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/4] Verifying zero .github/workflows files ==="
if [ -d ".github/workflows" ]; then
  WORKFLOW_COUNT="$(find .github/workflows -type f | wc -l | tr -d ' ')"
  if [ "$WORKFLOW_COUNT" != "0" ]; then
    echo "FAIL: found $WORKFLOW_COUNT file(s) in .github/workflows (local CI only)." >&2
    find .github/workflows -type f >&2
    exit 1
  fi
fi
echo "OK: 0 .github/workflows files."

echo "=== [2/4] Checking formatting (cargo fmt --all -- --check) ==="
cargo fmt --all -- --check

echo "=== [3/4] Running Clippy (cargo clippy --workspace --all-targets -- -D warnings) ==="
cargo clippy --workspace --all-targets -- -D warnings

echo "=== [4/4] Running workspace release tests (cargo test --workspace --release) ==="
cargo test --workspace --release

echo "=== ALL LOCAL VERIFICATION GATES PASSED ==="
