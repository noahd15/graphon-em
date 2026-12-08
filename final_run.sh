#!/bin/bash
# Final report runs (PROTOCOL_final.md). Launch only after the protocol is committed.
#   ./final_run.sh cpu    items 1-3: 58 CPU jobs, 12 at a time (8 threads each), logs in results/_final_*.log
#   ./final_run.sh gpu    item 4: 100 PARAS runs, 3 at a time on each of GPUs 0 and 1, logs in results/final_h3/logs/
#   ./final_run.sh report item 4's report (results/final_h3/report.txt)
set -u
HERE=$(dirname "$(realpath "$0")")
PY=${PY:-/array/dahlenw/miniconda3/envs/digress/bin/python3}
FAMILIES="sbm5 ring smooth_decay powerlaw"
case "${1:-}" in
cpu)
  {
    for f in $FAMILIES; do for n in 100 300 1000; do for df in 0.25 0.5 1; do
      echo "N=$n DF=$df ./run.sh final_heldout.py gph_${f}_n300 > results/_final_heldout_${f}_n${n}_df${df}.log 2>&1"
    done; done; done
    for f in sbm5 ring; do echo "./run.sh final_hardem.py gph_${f}_n300 > results/_final_hardem_gph_${f}_n300.log 2>&1"; done
    for f in $FAMILIES; do for m in 16 32 64 128 256; do
      echo "GRID_M=$m ./run.sh final_grid.py gph_${f}_n300 > results/_final_grid_gph_${f}_n300_M${m}.log 2>&1"
    done; done
  } | (cd "$HERE" && xargs -P 12 -I{} bash -c "{}")
  ;;
gpu)
  mkdir -p "$HERE/results/final_h3/logs"
  job_list() {   # DD first (the longest runs), then the synthetic families; every arm and seed
    for ds in dd gph_sbm5_n300 gph_ring_n300 gph_smooth_decay_n300 gph_powerlaw_n300; do
      for s in 5 6 7 8 9; do for arm in fiedler em_rank em_map em_jitter; do echo "$ds $arm $s"; done; done
    done
  }
  run_queue() {   # $1: GPU; reads "dataset arm seed" lines
    xargs -P 3 -L 1 bash -c 'cd ~/repos/paras && LD_PRELOAD=/array/dahlenw/miniconda3/envs/digress/lib/libgomp.so.1 CUDA_VISIBLE_DEVICES='"$1"' \
      ARM=$1 SEED=$2 '"$PY"' '"$HERE"'/src/final_h3_paras.py $0 > '"$HERE"'/results/final_h3/logs/$0_$1_s$2.log 2>&1'
  }
  job_list | awk 'NR % 2 == 1' | run_queue 0 &
  job_list | awk 'NR % 2 == 0' | run_queue 1 &
  wait
  ;;
report)
  cd "$HERE" && "$PY" src/final_h3_report.py | tee results/final_h3/report.txt
  ;;
*) echo "usage: $0 cpu|gpu|report"; exit 1 ;;
esac
