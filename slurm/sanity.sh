#!/bin/bash
# The v4 sanity checks on one GPU (~10 min):  slurm/sanity.sh
cd "$(dirname "$(readlink -f "$0")")/.."
export LKV_REPO=$(pwd)
mkdir -p slurm/logs
sbatch -J lkv-sanity --time=00:45:00 -o slurm/logs/%x_%j.out slurm/gpu.sbatch sanity -c multihop
