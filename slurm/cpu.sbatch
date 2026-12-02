#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --account=mit_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
# Usage (from the repo root): sbatch [-J name -o log] slurm/cpu.sbatch <lkv command> [args...]   (status, report...)
exec "${LKV_REPO:-${SLURM_SUBMIT_DIR:?}}/slurm/job_body.sh" "$@"
