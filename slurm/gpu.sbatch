#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --account=mit_general
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
# Usage (from the repo root): sbatch --gres=gpu:<type>:1 [-J name -o log --time ...] slurm/gpu.sbatch <cmd> [args...]
# The GPU type is not fixed here (a --gres on the command line would be merged with one here, not replace it).
# One GPU type per run (the typed gres is kept on requeue): results across GPU types differ in the last bits.
exec "${LKV_REPO:-${SLURM_SUBMIT_DIR:?}}/slurm/job_body.sh" "$@"
