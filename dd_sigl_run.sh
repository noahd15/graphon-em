#!/bin/bash
# DD with a SIGL graphon (PROTOCOL_dd_sigl.md). Launch only after the protocol is committed.
#   ./dd_sigl_run.sh fit      phase 1: the 20 SIGL grids (seeds 10-29), 10 per GPU at once; each GPU admits 2 at a time
#                             to SIGL's stage 1 (about 20 GB each); cached in results/dd_sigl/sigl_W/
#   ./dd_sigl_run.sh gpu      phase 2: 40 PARAS runs (fiedler, em_rank), 3 at a time on each GPU, reading the cache
#   ./dd_sigl_run.sh check    phase 3: the graphon check on the DD test graphs (GPU 0), results/dd_sigl/graphon_check.json
#   ./dd_sigl_run.sh all      fit, gpu, then check
#   ./dd_sigl_run.sh report   the report (results/dd_sigl/report.txt and report.json)
# A job waits to start while the root disk has under 2 GB free. Logs in results/dd_sigl/logs/. Runs whose output exists are skipped, so a killed launch can be restarted unchanged.
set -u
HERE=$(dirname "$(realpath "$0")")
PY=${PY:-/array/dahlenw/miniconda3/envs/digress/bin/python3}
OUT=$HERE/results/dd_sigl
export LD_PRELOAD=/array/dahlenw/miniconda3/envs/digress/lib/libgomp.so.1
mkdir -p "$OUT/logs"
fit() {
  jobs_fit() { for s in $(seq 10 29); do [ -f "$OUT/sigl_W/dd_s$s.npz" ] || echo "$s"; done; }
  q() { xargs -r -P 10 -L 1 bash -c 'until [ $(df --output=avail -k / | tail -1) -ge 2000000 ]; do sleep 60; done; cd ~/repos/paras && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='"$1"' FIT=1 SEED=$0 '"$PY"' '"$HERE"'/src/dd_sigl_paras.py dd \
          > '"$OUT"'/logs/fit_s$0.log 2>&1; rc=$?; echo "$(date +%T) fit s$0 exit $rc"'; }
  jobs_fit | awk 'NR % 2 == 1' | q 0 &
  jobs_fit | awk 'NR % 2 == 0' | q 1 &
  wait; echo "fits done $(date +%T)"
}
gpu() {
  job_list() {   # every seed's fiedler run, then every seed's em_rank run
    for arm in fiedler em_rank; do for s in $(seq 10 29); do
      suf=_fin_sigl; [ $arm = em_rank ] && suf=_fin_emrank_sigl
      [ -f "$OUT/dd_graphon_L2_global_momentnet_k4_draw_fiedler_s${s}${suf}.json" ] || echo "$arm $s"
    done; done
  }
  q() { xargs -r -P 3 -L 1 bash -c 'until [ $(df --output=avail -k / | tail -1) -ge 2000000 ]; do sleep 60; done; cd ~/repos/paras && CUDA_VISIBLE_DEVICES='"$1"' ARM=$0 SEED=$1 '"$PY"' '"$HERE"'/src/dd_sigl_paras.py dd \
          > '"$OUT"'/logs/dd_$0_s$1.log 2>&1; rc=$?; echo "$(date +%T) dd $0 s$1 exit $rc"'; }
  job_list | awk 'NR % 2 == 1' | q 0 &
  job_list | awk 'NR % 2 == 0' | q 1 &
  wait; echo "all done $(date +%T)"
}
case "${1:-}" in
fit) fit ;;
gpu) gpu ;;
check) cd "$HERE" && CUDA_VISIBLE_DEVICES=0 "$PY" src/dd_sigl_graphon_check.py > "$OUT/logs/graphon_check.log" 2>&1; echo "check exit $? $(date +%T)" ;;
all) fit; gpu; cd "$HERE" && CUDA_VISIBLE_DEVICES=0 "$PY" src/dd_sigl_graphon_check.py > "$OUT/logs/graphon_check.log" 2>&1; echo "check exit $? $(date +%T)" ;;
report) cd "$HERE" && "$PY" src/dd_sigl_report.py | tee "$OUT/report.txt" ;;
*) echo "usage: $0 fit|gpu|check|all|report"; exit 1 ;;
esac
