#!/usr/bin/env bash
set -euo pipefail

repro=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(git -C "$repro" rev-parse --show-toplevel)
base=8b95baaf18fca504ec438732b5f4258d13aadf92
sources=(
  flashinfer/fused_moe/cute_dsl/sm90_contiguous_gather_grouped_gemm_act_fusion.py
  flashinfer/fused_moe/cute_dsl/hopper/contiguous_gather_grouped_gemm_act_fusion.py
)
bundle=$(mktemp -d)
trap 'rm -rf -- "$bundle"' EXIT
mkdir "$bundle/baseline" "$bundle/overlay"
git -C "$root" archive "$base" "${sources[@]}" | tar -xf - -C "$bundle/baseline"
git -C "$root" archive HEAD "${sources[@]}" | tar -xf - -C "$bundle/overlay"
cp "$repro/compose_map_triton.py" "$bundle/"

python "$repro/bench_borrowed_sm90.py" --bundle "$bundle" "$@"
