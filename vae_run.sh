#!/bin/bash
# run.sh, but with a GPU visible (GPU=0 by default; GPU= for CPU): ./vae_run.sh gph_ring_n300
HERE=$(dirname "$(realpath "$0")")
mkdir -p "$HERE/results" "$HERE/writeup/figures"   # untracked output folders; a fresh clone has neither
GRAPHDIFF=$(realpath "${GRAPHDIFF:-$HERE/../graphdiff}")
PY=${PY:-/array/dahlenw/miniconda3/envs/digress/bin/python3}
cd "$GRAPHDIFF" && LD_PRELOAD=/array/dahlenw/miniconda3/envs/digress/lib/libgomp.so.1 PYTHONPATH="$GRAPHDIFF:$HERE/src" \
  CUDA_VISIBLE_DEVICES=${GPU-0} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$HERE/src/vae_positions.py" "$@"
