#!/bin/bash
# H3 rerun with 20 fresh seeds (PROTOCOL_h3_more.md). Launch only after the protocol is committed.
#   ./h3_more_run.sh splits   the splits for seeds 10-29 (CPU), in results/final_h3_more/splits/
#   ./h3_more_run.sh gpu      200 PARAS runs (fiedler, em_rank), 3 at a time on each of GPUs 0 and 1,
#                             logs in results/final_h3_more/logs/
#   ./h3_more_run.sh report   the report (results/final_h3_more/report.txt and report.json)
set -u
HERE=$(dirname "$(realpath "$0")")
PY=${PY:-/array/dahlenw/miniconda3/envs/digress/bin/python3}
SEEDS=$(seq -s, 10 29)
export H3_DIR=results/final_h3_more
case "${1:-}" in
splits)
  SEEDS_H3=$SEEDS "$HERE/run.sh" final_h3_splits.py
  ;;
gpu)
  mkdir -p "$HERE/$H3_DIR/logs"
  job_list() {   # DD first (the longest runs), then the synthetic families; both arms, every seed
    for ds in dd gph_sbm5_n300 gph_ring_n300 gph_smooth_decay_n300 gph_powerlaw_n300; do
      for s in $(seq 10 29); do for arm in fiedler em_rank; do   # skip runs whose result exists (resume after a kill)
        suf=_fin; [ $arm = em_rank ] && suf=_fin_emrank
        [ -f "$HERE/$H3_DIR/${ds}_graphon_L2_global_momentnet_k4_draw_fiedler_s${s}${suf}.json" ] || echo "$ds $arm $s"
      done; done
    done
  }
  run_queue() {   # $1: GPU; reads "dataset arm seed" lines
    xargs -r -P 3 -L 1 bash -c 'cd ~/repos/paras && LD_PRELOAD=/array/dahlenw/miniconda3/envs/digress/lib/libgomp.so.1 CUDA_VISIBLE_DEVICES='"$1"' \
      ARM=$1 SEED=$2 '"$PY"' '"$HERE"'/src/final_h3_paras.py $0 > '"$HERE/$H3_DIR"'/logs/$0_$1_s$2.log 2>&1; rc=$?; echo "$(date +%T) $0 $1 s$2 exit $rc"'
  }
  job_list | awk 'NR % 2 == 1' | run_queue 0 &
  job_list | awk 'NR % 2 == 0' | run_queue 1 &
  wait
  echo "all done $(date +%T)"
  ;;
report)
  cd "$HERE" && "$PY" src/final_h3_more_report.py | tee "$H3_DIR/report.txt"
  ;;
*) echo "usage: $0 splits|gpu|report"; exit 1 ;;
esac
