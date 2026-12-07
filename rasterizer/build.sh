#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
nvcc_bin=${nvcc_path:-${NVCC:-nvcc}}
arch=${CUDAARCHS:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')}
[[ "$arch" =~ ^[0-9]+$ ]] || { echo "Set CUDAARCHS to a GPU architecture such as 89" >&2; exit 2; }
build_dir=$(mktemp -d "$PWD/.build.XXXXXXXX")
trap 'rm -rf "$build_dir"' EXIT
"$nvcc_bin" -std=c++17 -O3 -shared -Xcompiler=-fPIC -arch="sm_$arch" \
  -I"${GLM_INCLUDE_DIR:-/usr/include}" cuda_rasterizer/{forward,backward,rasterizer_impl}.cu \
  -o "$build_dir/libpangaussian_jt.so"
mv "$build_dir/libpangaussian_jt.so" libpangaussian_jt.so
