#!/usr/bin/env bash
# Install the isolated Pearl PoUW toolchain without root or containers.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

DOWNLOADS="$POUW_ROOT/.tools/downloads"
mkdir -p "$DOWNLOADS" "$POUW_ROOT/.tools/bin"

download() {
  local url="$1" dest="$2"
  if [[ ! -f "$dest" ]]; then
    curl -fL --retry 3 --retry-delay 2 -o "$dest" "$url"
  fi
}

sha256_of() {
  sha256sum "$1" | awk '{print $1}'
}

# --- uv ---------------------------------------------------------------------
if ! "$POUW_ROOT/.tools/bin/uv" --version 2>/dev/null | grep -q "uv $UV_VERSION"; then
  uv_tar="$DOWNLOADS/uv-$UV_VERSION-x86_64-unknown-linux-gnu.tar.gz"
  uv_sha="$uv_tar.sha256"
  download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" "$uv_tar"
  download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz.sha256" "$uv_sha"
  expected="$(awk '{print $1}' "$uv_sha")"
  [[ "$(sha256_of "$uv_tar")" == "$expected" ]] || { echo "uv checksum mismatch" >&2; exit 1; }
  rm -rf "$DOWNLOADS/uv-extract"
  mkdir -p "$DOWNLOADS/uv-extract"
  tar -xzf "$uv_tar" -C "$DOWNLOADS/uv-extract"
  install -m 0755 "$(find "$DOWNLOADS/uv-extract" -type f -name uv -print -quit)" "$POUW_ROOT/.tools/bin/uv"
fi

# --- Python 3.12 and dedicated .venv ---------------------------------------
if [[ ! -x "$POUW_ROOT/.venv/bin/python" ]]; then
  "$POUW_ROOT/.tools/bin/uv" python install "$PYTHON_VERSION"
  "$POUW_ROOT/.tools/bin/uv" venv --python "$PYTHON_VERSION" "$POUW_ROOT/.venv"
fi

# --- CUDA toolkit (user-space, conda-forge) --------------------------------
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  mamba_bin="$POUW_ROOT/.tools/bin/micromamba"
  mamba_base="https://github.com/mamba-org/micromamba-releases/releases/download/$MICROMAMBA_VERSION/micromamba-linux-64"
  if [[ ! -x "$mamba_bin" ]]; then
    download "$mamba_base" "$mamba_bin"
    download "$mamba_base.sha256" "$DOWNLOADS/micromamba-linux-64.sha256"
    expected="$(awk '{print $1}' "$DOWNLOADS/micromamba-linux-64.sha256")"
    [[ "$(sha256_of "$mamba_bin")" == "$expected" ]] || { echo "micromamba checksum mismatch" >&2; exit 1; }
    chmod 0755 "$mamba_bin"
  fi
  "$mamba_bin" create -y -p "$CUDA_HOME" -c conda-forge --override-channels \
    "cuda-toolkit=$CUDA_VERSION"
fi

# --- Rust (user-local rustup, no shell profile edits) ----------------------
# The version the 2026-12-15 run recorded.
if [[ ! -x "$CARGO_HOME/bin/cargo" ]]; then
  rustup_init="$DOWNLOADS/rustup-init.sh"
  download "https://sh.rustup.rs" "$rustup_init"
  sh "$rustup_init" -y --no-modify-path --profile minimal --default-toolchain 1.100.1
fi

# --- Pinned Pearl checkout and CUTLASS submodule ----------------------------
if [[ ! -d "$POUW_ROOT/.pearl/src/.git" ]]; then
  mkdir -p "$POUW_ROOT/.pearl"
  git clone --filter=blob:none "$PEARL_REPO" "$POUW_ROOT/.pearl/src"
fi

pearl_src="$POUW_ROOT/.pearl/src"
if [[ "$(git -C "$pearl_src" rev-parse HEAD)" != "$PEARL_COMMIT" ]]; then
  if ! git -C "$pearl_src" cat-file -e "$PEARL_COMMIT^{commit}" 2>/dev/null; then
    git -C "$pearl_src" fetch origin "$PEARL_COMMIT"
  fi
  git -C "$pearl_src" checkout --detach "$PEARL_COMMIT"
fi

if [[ ! -f "$pearl_src/miner/pearl-gemm/third_party/cutlass/CMakeLists.txt" ]]; then
  git -C "$pearl_src" submodule update --init --depth 1 miner/pearl-gemm/third_party/cutlass
fi

echo "bootstrap complete"
