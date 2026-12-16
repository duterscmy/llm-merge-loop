#!/bin/bash
#SBATCH --account=EUHPC_D36_236
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/leonardo_scratch/large/userexternal/mcao0000/ouro-tta/logs/%x-%j.out
# One GPU job on Ouro-1.4B. transformers 4.54.1 sits in its own directory because the official
# model code needs it and the pruning environment is pinned to an older version.
# Usage: sbatch --qos=boost_qos_dbg -t 00:30:00 -J tta-dev scripts/slurm/leonardo_ouro.sbatch dev
set -euo pipefail
S=/leonardo_scratch/large/userexternal/mcao0000
R=/leonardo/home/userexternal/mcao0000/llm-merge-loop
export HF_HOME=$S/ouro-tta/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$S/envs/ouro-overlay:$R
cd "$R"
echo "job=$SLURM_JOB_ID node=$(hostname) git=$(git rev-parse --short HEAD) args=$*"
exec "$S/envs/prune-loop-py311/bin/python" -u -m "${OURO_MODULE:-experiments.ouro_tta}" "$@" \
    --model "$S/models/${OURO_MODEL:-Ouro-1.4B}" --work "${OURO_WORK:-$S/ouro-tta/work}"
