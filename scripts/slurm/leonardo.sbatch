#!/bin/bash
#SBATCH --account=EUHPC_D36_236
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=/leonardo_scratch/large/userexternal/mcao0000/prune-loop-runs/logs/%x-%j.out
# One prune + loop step on a single Leonardo A100. Compute nodes are offline, so run
# "prepare" on a login node first.
# Usage: sbatch -J pl-u60 -t 02:00:00 scripts/slurm/leonardo.sbatch extra --setting u60
#        sbatch -J pl-shared -t 01:00:00 scripts/slurm/leonardo.sbatch shared
# Distillation needs four GPUs and the other module:
#        sbatch -J pl-distill -t 04:00:00 --gres=gpu:4 --cpus-per-task=32 --mem=240G \
#            --export=ALL,PL_MODULE=experiments.prune_loop_distill scripts/slurm/leonardo.sbatch train ...
set -euo pipefail
S=/leonardo_scratch/large/userexternal/mcao0000
R=/leonardo/home/userexternal/mcao0000/llm-merge-loop
export HF_HOME=$S/prune-loop-runs/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_DATASETS_OFFLINE=1 PYTHONPATH=$R/evaluate
cd "$R"
echo "job=$SLURM_JOB_ID node=$(hostname) git=$(git rev-parse --short HEAD) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec "$S/envs/prune-loop-py311/bin/python" -u -m "${PL_MODULE:-experiments.prune_loop}" "$@" \
    --model "$S/models/Qwen3-8B-Base" --data "$S/prune-loop-runs/data/blocks.pt"
