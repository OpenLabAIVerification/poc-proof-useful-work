#!/usr/bin/env bash
# Build the selected pinned Pearl packages into the harness venv.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

PEARL_SRC="$POUW_ROOT/.pearl/src"
PATCH="$POUW_ROOT/harness/patches/0001-standalone-imports.patch"
PY="$POUW_ROOT/.venv/bin/python"
export MAX_JOBS="${MAX_JOBS:-8}"

[[ -d "$PEARL_SRC/.git" ]] || { echo "missing Pearl checkout; run bootstrap.sh" >&2; exit 1; }
[[ "$(git -C "$PEARL_SRC" rev-parse HEAD)" == "$PEARL_COMMIT" ]] || {
  echo "Pearl checkout is not at $PEARL_COMMIT" >&2
  exit 1
}

# Restore the disposable checkout, then apply the reviewed standalone patch.
git -C "$PEARL_SRC" reset --hard "$PEARL_COMMIT" >/dev/null
git -C "$PEARL_SRC" apply "$PATCH"
[[ "$(git -C "$PEARL_SRC" rev-parse HEAD)" == "$PEARL_COMMIT" ]] || {
  echo "applying the patch changed the Pearl commit" >&2
  exit 1
}

# Harness and pinned third-party Python dependencies.
"$POUW_ROOT/.tools/bin/uv" sync --project "$POUW_ROOT/harness" --no-dev

# Pearl CUDA kernels and their build-time helper package.
"$POUW_ROOT/.tools/bin/uv" pip install --python "$PY" \
  "$PEARL_SRC/miner/pearl-gemm-build-utils"
"$POUW_ROOT/.tools/bin/uv" pip install --python "$PY" --no-build-isolation \
  "$PEARL_SRC/miner/pearl-gemm"

# Rust/ZK bindings, including the Merkle helpers used by miner-base.
"$POUW_ROOT/.tools/bin/uv" pip install --python "$PY" "$PEARL_SRC/py-pearl-mining"

# Selected miner-base modules. No gateway package is installed.
"$POUW_ROOT/.tools/bin/uv" pip install --python "$PY" "$PEARL_SRC/miner/miner-utils"
"$POUW_ROOT/.tools/bin/uv" pip install --python "$PY" --no-deps "$PEARL_SRC/miner/miner-base"

if ! "$PY" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("pearl_gateway") is None else 1)'; then
  echo "pearl_gateway was installed; the extraction is not standalone" >&2
  exit 1
fi

echo "Pearl build complete"
