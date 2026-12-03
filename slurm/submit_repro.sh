#!/bin/bash
# Job B (low priority): rerun squad / needles / hard_needles at tier 1 and compare with runs/v4_colab.
#   B1 v4_repro_replay: v4's stored first passes, rerun compression + evaluation (tests the method/eval port)
#   B2 v4_repro_fresh:  everything recomputed with the repo and the uploaded heads
# Both run at --nice=10000 with at most 2 GPUs each, and start only after Job A's eval array has ended.
#   slurm/submit_repro.sh [--after JOBID] [--smoke] [other submit_pipeline.sh options, e.g. --after-ok IDS]
# Without --after, waits for the eval array recorded in runs/multihop/logs/submitted.txt if it is still queued.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
AFTER=""; OPTS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --after) AFTER=$2; shift ;;
        *) OPTS+=("$1") ;;
    esac
    shift
done
if [ -z "$AFTER" ] && [ -f runs/multihop/logs/submitted.txt ]; then
    cand=$(tail -1 runs/multihop/logs/submitted.txt | sed -n 's/.* eval=\([0-9]*\).*/\1/p')
    if [ -n "$cand" ] && squeue -h -j "$cand" 2>/dev/null | grep -q .; then AFTER=$cand; fi
fi
[ -n "$AFTER" ] && echo "waiting for job $AFTER" || echo "not waiting for another job"
COMMON=(--tasks 4 --throttle 2 --nice 10000 ${AFTER:+--after "$AFTER"} "${OPTS[@]}")
slurm/submit_pipeline.sh v4_repro_replay --no-score --tag rB1 "${COMMON[@]}"
slurm/submit_pipeline.sh v4_repro_fresh --tag rB2 "${COMMON[@]}"
