#!/bin/bash
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH --export=NONE
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
# Runs one Qwen3 step inside the ROCm container (AMD MI355X) with the project venv.
# Usage: sbatch -J qwen3-smoke scripts/slurm/qwen3.sbatch scripts/qwen3_smoke.sh
#        sbatch -J qwen3-prepare scripts/slurm/qwen3.sbatch scripts/qwen3_pilot.sh prepare
# One-time venv setup (inside the container): python -m venv --system-site-packages .venv,
# pip install -r requirements-qwen3.txt scikit-learn, and a .venv/bin/torchrun shim that
# calls the venv python (the container's torchrun uses the system interpreter).
set -euo pipefail
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
R=$P/llm-merge-loop
SIF=$P/containers/verl-0.7.1-rocm7.0.2-vllm0.20.2.sif
GPUS=${ROCR_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-0}}
ENVFILE=$(mktemp /local/$USER-apptainer-env.XXXXXX)
trap 'rm -f $ENVFILE' EXIT
cat > $ENVFILE <<ENV
HIP_VISIBLE_DEVICES="$GPUS"
HF_HOME=$P/cache/hf
PIP_CACHE_DIR=$P/cache/pip
PYTHONNOUSERSITE=1
SLURM_JOB_ID=$SLURM_JOB_ID
ENV
cd $R
echo "job=$SLURM_JOB_ID node=$(hostname) gpus=$GPUS git=$(git rev-parse --short HEAD) cmd=$*"
apptainer exec --rocm --cleanenv -B /rds -B /local --env-file $ENVFILE $SIF \
    bash -c 'source "$0/.venv/bin/activate" && cd "$0" && exec bash "$@"' "$R" "$@"
