#!/bin/bash
# Job A (priority): the SQuAD-trained heads + every v4 baseline on HotpotQA and MuSiQue, tier 1, full roster.
#   slurm/submit_multihop.sh [--smoke] [extra submit_pipeline.sh options]
exec "$(dirname "$(readlink -f "$0")")/submit_pipeline.sh" multihop --tasks 4 --tag mh "$@"
