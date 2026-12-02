#!/bin/bash
# Shared body of gpu.sbatch and cpu.sbatch. They exec into it, so this shell keeps the batch PID and receives
# --signal=B:USR1.        job_body.sh <lkv command> [lkv args...]
#
# Requeue and resume:
# - Preemption: Slurm requeues the job itself (--requeue, PreemptMode=REQUEUE; 30 s KillWait). Every output is written
#   atomically (tmp file + rename), so a kill loses at most the document in flight.
# - Time limit: Slurm does not requeue, so USR1 (5 min before the limit) triggers `scontrol requeue`.
# - Each attempt reruns the same command; score/eval skip documents whose outputs all exist. A requeued array task
#   keeps its task id, hence its shard.
set -uo pipefail
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"

CMD=${1:?lkv command}; shift
ATTEMPT=${SLURM_RESTART_COUNT:-0}
TASK=${SLURM_ARRAY_TASK_ID:-0}
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ]; then NTASKS=$SLURM_ARRAY_TASK_COUNT
elif [ -n "${SLURM_ARRAY_TASK_MAX:-}" ]; then NTASKS=$(( SLURM_ARRAY_TASK_MAX - ${SLURM_ARRAY_TASK_MIN:-0} + 1 ))
else NTASKS=1; fi
EXTRA=()
case "$CMD" in score|eval) EXTRA=(--shard "$(( TASK - ${SLURM_ARRAY_TASK_MIN:-0} ))/$NTASKS") ;; esac

echo "=== $(date -Is) job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_JOB_ID:-}_${TASK} attempt=$ATTEMPT host=$(hostname)" \
     "cmd=$CMD ${EXTRA[*]} $* git=$(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo -dirty)"
command -v nvidia-smi >/dev/null && { nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true; }

trap 'echo "=== $(date -Is) near the time limit: requeueing job ${SLURM_JOB_ID:-}"; scontrol requeue "${SLURM_JOB_ID:-}"' USR1

"$PY" -m lkv "$CMD" "$@" "${EXTRA[@]}" &
PID=$!
# `wait` returns early when a trapped signal arrives; keep waiting until python has really exited.
while true; do
    wait "$PID"; RC=$?
    kill -0 "$PID" 2>/dev/null || break
done
echo "=== $(date -Is) $CMD exited with $RC"
exit "$RC"
