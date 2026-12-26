#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

[[ -x "$POUW_ROOT/.venv/bin/python" ]] || fail "missing .venv; run harness/scripts/bootstrap.sh"
python_prefix="$("$POUW_ROOT/.venv/bin/python" -c 'import sys; print(sys.prefix)')"
[[ "$python_prefix" == "$POUW_ROOT/.venv" ]] || fail "python prefix is $python_prefix, expected $POUW_ROOT/.venv"
python_version="$("$POUW_ROOT/.venv/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
[[ "$python_version" == "$PYTHON_VERSION" ]] || fail "python is $python_version, expected $PYTHON_VERSION"
[[ "$POUW_ROOT/.venv" != "/users/clinton_visaya/exp/varena/.venv" ]] || fail "must not use the arena venv"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || fail "missing CUDA toolkit at $CUDA_HOME"
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 13\.0' || fail "nvcc is not CUDA 13.0"
[[ -x "$CARGO_HOME/bin/cargo" ]] || fail "missing cargo at $CARGO_HOME/bin/cargo"
[[ -d "$POUW_ROOT/.pearl/src/.git" ]] || fail "missing Pearl checkout at $POUW_ROOT/.pearl/src"
pearl_head="$(git -C "$POUW_ROOT/.pearl/src" rev-parse HEAD)"
[[ "$pearl_head" == "$PEARL_COMMIT" ]] || fail "Pearl is $pearl_head, expected $PEARL_COMMIT"
[[ -f "$POUW_ROOT/.pearl/src/miner/pearl-gemm/third_party/cutlass/CMakeLists.txt" ]] || fail "missing CUTLASS submodule"

echo "environment OK"
echo "  repo:      $POUW_ROOT"
echo "  venv:      $POUW_ROOT/.venv (Python $("$POUW_ROOT/.venv/bin/python" -V 2>&1))"
echo "  CUDA:      $("$CUDA_HOME/bin/nvcc" --version | grep 'release' | head -1)"
echo "  cargo:     $("$CARGO_HOME/bin/cargo" --version)"
echo "  Pearl:     $pearl_head"
