#!/usr/bin/env bash
# Environment for the isolated Pearl PoUW harness. Safe to source repeatedly.

POUW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export POUW_ROOT

# shellcheck source=../configs/toolchain.env
source "$POUW_ROOT/harness/configs/toolchain.env"

export CUDA_HOME="$POUW_ROOT/.tools/cuda"
export CUDA_PATH="$CUDA_HOME"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/targets/x86_64-linux/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$POUW_ROOT/.venv/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export UV_CACHE_DIR="$POUW_ROOT/.tools/uv-cache"
export UV_PYTHON_INSTALL_DIR="$POUW_ROOT/.tools/python"
export UV_PYTHON_BIN_DIR="$POUW_ROOT/.tools/bin"
export UV_PROJECT_ENVIRONMENT="$POUW_ROOT/.venv"
export MAMBA_ROOT_PREFIX="$POUW_ROOT/.tools/mamba"
export CONDA_PKGS_DIRS="$POUW_ROOT/.tools/conda-pkgs"
export CARGO_HOME="$POUW_ROOT/.tools/rust/cargo"
export RUSTUP_HOME="$POUW_ROOT/.tools/rust/rustup"
export CARGO_TARGET_DIR="$POUW_ROOT/.tools/cargo-target"

_pouw_path="$POUW_ROOT/.venv/bin:$CUDA_HOME/bin:$CARGO_HOME/bin:$POUW_ROOT/.tools/bin"
case ":$PATH:" in
  *":$POUW_ROOT/.tools/bin:"*) ;;
  *) export PATH="$_pouw_path:$PATH" ;;
esac
unset _pouw_path
