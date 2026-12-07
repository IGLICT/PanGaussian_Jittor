#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 SCENE_DIR OUTPUT_DIR [training options...]" >&2
    exit 2
fi
scene=$(realpath "$1")
out=$(realpath -m "$2")
shift 2
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --skip-masks ]]; then shift; fi
candidate_override=false
for arg in "$@"; do
    case "$arg" in --candidates|--candidates=*|--candidate-suffix|--candidate-suffix=*) candidate_override=true ;; esac
done
if ! "$candidate_override" && [[ -d "$scene/sam" ]] &&
    [[ -z $(find "$scene/sam" -name '*_sam3.npz' -print -quit) ]] &&
    [[ -n $(find "$scene/sam" -name '*_nms.npz' -print -quit) ]]; then
    set -- --candidate-suffix _nms "$@"
fi
exec "${PANGAUSSIAN_PYTHON:-python}" "$root/train_pangaussian.py" -s "$scene" -m "$out" \
    --reciprocal --resolution 1.5 --squared-anchor --steps 2000 --stride 4 --view-storage recompute "$@"
