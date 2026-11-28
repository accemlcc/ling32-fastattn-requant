#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_DIR="${1:-${GGML_LIB_DIR:-}}"

find_lib_dir() {
  local candidates=(
    "$HOME/bin/llama-vulkan"
    "$HOME/llama.cpp/build/bin"
    "$HOME/llama.cpp/build-vulkan/bin"
    "$HOME/llama.cpp/build-rocm/bin"
    "$HOME/llamacpp-rocm/master-bin"
    "/usr/local/lib"
    "/usr/lib"
  )
  for d in "${candidates[@]}"; do
    if [ -e "${d}/libggml-base.so" ] || [ -e "${d}/libggml-base.so.0" ]; then
      echo "$d"
      return 0
    fi
  done
  return 1
}

if [ -z "$LIB_DIR" ]; then
  if ! LIB_DIR="$(find_lib_dir)"; then
    echo "ERROR: Could not find libggml-base.so automatically." >&2
    echo "Usage: $0 /path/to/dir-containing-libggml-base.so" >&2
    echo "   or: GGML_LIB_DIR=/path/to/lib $0" >&2
    exit 1
  fi
fi

if [ ! -e "${LIB_DIR}/libggml-base.so" ]; then
  echo "ERROR: ${LIB_DIR}/libggml-base.so not found." >&2
  exit 1
fi

echo "Building ling32-requant using libggml-base.so from: ${LIB_DIR}"
g++ -O3 -fopenmp -std=c++17 \
  "${SCRIPT_DIR}/ling32-requant.cpp" \
  -L"${LIB_DIR}" \
  -Wl,-rpath,"${LIB_DIR}" \
  -lggml-base \
  -o "${SCRIPT_DIR}/ling32-requant"

echo "Running quantization round-trip self-test..."
"${SCRIPT_DIR}/ling32-requant" --test
echo "Build successful: ${SCRIPT_DIR}/ling32-requant"
