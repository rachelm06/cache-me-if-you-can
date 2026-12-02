#!/bin/bash
# Shared environment for every learned_kv job (sourced by job_body.sh; also usable on a login node).
# Never sources ~/.bashrc: jobs need no tokens (everything is prefetched; jobs run offline).
# The repo: LKV_REPO (exported by the submit scripts), else this file's folder. Not SLURM_SUBMIT_DIR, which is
# stale when submitting from inside an interactive allocation.
LKV_REPO=${LKV_REPO:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)}
export LKV_REPO
cd "$LKV_REPO" || exit 1
LKV_VENV=${LKV_VENV:-/orcd/pool/007/alsalali/venvs/learned_kv-gpu}
PY="$LKV_VENV/bin/python"

# One HF cache on pool (scratch is unreliable). Run `python -m lkv prefetch` once on a login node first.
export HF_HOME=${LKV_HF_HOME:-$HOME/orcd/pool/hf}
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
unset TRANSFORMERS_CACHE HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
