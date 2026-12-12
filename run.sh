#!/bin/bash
# Run a project script on CPU with the graphdiff checkout (library + splits) on the path:
#   ./run.sh em_positions.py gph_sbm5_n300        (a bare name is looked up in src/)
#   ./run.sh tests/test_relabel.py                (or give a path from the repo root)
HERE=$(dirname "$(realpath "$0")")
mkdir -p "$HERE/results" "$HERE/writeup/figures"   # untracked output folders; a fresh clone has neither
GRAPHDIFF=$(realpath "${GRAPHDIFF:-$HERE/../graphdiff}")
PY=${PY:-/array/dahlenw/miniconda3/envs/digress/bin/python3}
SCRIPT=$1; shift
if [ -f "$HERE/$SCRIPT" ]; then SCRIPT="$HERE/$SCRIPT"; else SCRIPT="$HERE/src/$SCRIPT"; fi
cd "$GRAPHDIFF" && LD_PRELOAD=/array/dahlenw/miniconda3/envs/digress/lib/libgomp.so.1 PYTHONPATH="$GRAPHDIFF:$HERE/src" \
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} nice -n 10 "$PY" "$SCRIPT" "$@"
