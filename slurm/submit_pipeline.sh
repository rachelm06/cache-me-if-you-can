#!/bin/bash
# Submit one run's chain of stages:  P prepare -> S score (array) -> E eval (array) -> F report (CPU)
#
#   slurm/submit_pipeline.sh <config> [--smoke] [--no-score] [--tasks N] [--throttle K] [--nice N] [--after JOBID]
#                                     [--tag NAME] [--set key=value ...]
#
#   --smoke       tiny run into runs/<run>_smoke: 1 document per dataset, 2 budgets, 1 array task
#   --no-score    skip S (replay runs read the reference run's first passes)
#   --tasks N     array size of S and E (default 4 = the per-user GPU cap on mit_preemptable)
#   --throttle K  at most K array tasks at once (--array=0-(N-1)%K)
#   --nice N      lower priority (sbatch --nice)
#   --after ID    P waits until job ID has ended (afterany), e.g. a higher-priority run's eval array
#   --after-ok IDS  P runs only if these jobs (colon-separated) succeed, e.g. the smoke run's eval (afterok); if one
#                 fails, Slurm cancels this whole chain
#   --gpu TYPE    GPU type for every stage (default a100; with --smoke, rtx_a6000). Keep one type per run: results
#                 differ in the last bits across GPU types. (The site plugin turns an untyped request into l40s.)
#
# Dependencies: S afterok:P; E afterok:P,afterany:S (eval scores any document S missed); F afterok:P,afterany:E.
# The cluster kills jobs whose dependency can never be met, so a failed prepare cancels the rest.
# Prints the job ids; the last line is "EVAL_JOB=<id>".
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export LKV_REPO=$(pwd)
CONFIG=${1:?config}; shift
SMOKE=() ; GPU=""; NO_SCORE=0; TASKS=4; THROTTLE=""; NICE=(); AFTER=""; AFTER_OK=""; TAG=""; SETS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --smoke) SMOKE=(--smoke) ;;
        --no-score) NO_SCORE=1 ;;
        --tasks) TASKS=$2; shift ;;
        --throttle) THROTTLE="%$2"; shift ;;
        --nice) NICE=(--nice="$2"); shift ;;
        --after) AFTER=$2; shift ;;
        --after-ok) AFTER_OK=$2; shift ;;
        --tag) TAG=$2; shift ;;
        --gpu) GPU=$2; shift ;;
        --set) SETS+=(--set "$2"); shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
source slurm/common.sh
[ ${#SMOKE[@]} -gt 0 ] && { TASKS=1; GPU=${GPU:-rtx_a6000}; }
GPU=${GPU:-a100}
GRES=gpu:$GPU:1
ARGS=(-c "$CONFIG" "${SMOKE[@]}" "${SETS[@]}")
RUN=$("$PY" -m lkv run-dir "${ARGS[@]}" 2>/dev/null | tail -1)
[ -n "$RUN" ] || { echo "could not resolve the run folder of $CONFIG" >&2; exit 1; }
LOGS="$RUN/logs"; mkdir -p "$LOGS"
TAG=${TAG:-$(basename "$RUN")}
ARRAY="0-$((TASKS - 1))$THROTTLE"
T_PREP=02:00:00; T_SCORE=03:00:00; T_EVAL=08:00:00
[ ${#SMOKE[@]} -gt 0 ] && { T_SCORE=01:00:00; T_EVAL=02:00:00; }

sb() { sbatch --parsable "${NICE[@]}" "$@"; }
gpu_sb() { sb --gres="$GRES" "$@"; }
DEP_P=$(echo "${AFTER:+afterany:$AFTER},${AFTER_OK:+afterok:$AFTER_OK}" | sed 's/^,//; s/,$//')
P=$(gpu_sb -J "lkv-$TAG-prep" --time=$T_PREP -o "$LOGS/%x_%j.out" ${DEP_P:+--dependency=$DEP_P} \
       slurm/gpu.sbatch prepare "${ARGS[@]}")
if [ "$NO_SCORE" = 0 ]; then
    S=$(gpu_sb -J "lkv-$TAG-score" --array="$ARRAY" --time=$T_SCORE -o "$LOGS/%x_%A_%a.out" \
           --dependency=afterok:$P slurm/gpu.sbatch score "${ARGS[@]}")
    DEP_E="afterok:$P,afterany:$S"
else
    S=-; DEP_E="afterok:$P"
fi
E=$(gpu_sb -J "lkv-$TAG-eval" --array="$ARRAY" --time=$T_EVAL -o "$LOGS/%x_%A_%a.out" --dependency=$DEP_E \
       slurm/gpu.sbatch eval "${ARGS[@]}")
F=$(sb -J "lkv-$TAG-report" -o "$LOGS/%x_%j.out" --dependency=afterok:$P,afterany:$E \
       slurm/cpu.sbatch report "${ARGS[@]}")
echo "$(date -Is) config=$CONFIG ${SMOKE[*]} ${SETS[*]} gres=$GRES prepare=$P score=$S eval=$E report=$F" >> "$LOGS/submitted.txt"
echo "run $RUN"
echo "prepare $P  score $S  eval $E  report $F   (logs: $LOGS)"
echo "EVAL_JOB=$E"
