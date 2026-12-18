#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/[[:space:]]*$//')"
[[ "$gpu_name" == *"H100 NVL"* ]] || fail "run requires an NVIDIA H100 NVL, found '$gpu_name'"

"$POUW_ROOT/.venv/bin/python" -m pouw_bench run "$@"
