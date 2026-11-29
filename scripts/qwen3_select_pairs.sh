#!/usr/bin/env bash
# Layer-pair selection only (BI / XMerge / greedy loss); see experiments/select_pairs.py.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 PYTHONPATH="$root"
python -m experiments.select_pairs --model "$root/models/Qwen3-8B-Base" \
    --output "$root/results/qwen3-search-selectors/pairs.json"
