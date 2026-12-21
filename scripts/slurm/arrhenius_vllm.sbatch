#!/bin/bash
#SBATCH --account=ehpc-reg-2026r01-278-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%j.out
# Ouro on vLLM 0.26.0, the last vLLM release with native Ouro, on one Arrhenius GH200 (aarch64).
# vLLM and its dependencies (torch 2.11 for CUDA 13) sit in envs/vllm026, installed from the login node with
#   pip install --target envs/vllm026 --platform manylinux_2_{17..34}_aarch64 --python-version 3.12 \
#       --implementation cp --only-binary=:all: vllm==0.26.0
# and run with the Python 3.12 of the opsa-slime environment, with -S so that none of its packages load. Submit from the repository root.
# Usage: OURO_MODULE=experiments.ouro_vllm sbatch -J name -t 00:30:00 scripts/slurm/arrhenius_vllm.sbatch sample ...
# Several GPUs (torchrun): OURO_GPUS=4 sbatch --gres=gpu:4 --cpus-per-task=64 ...
set -eo pipefail
R=$SLURM_SUBMIT_DIR
cd "$R"
test "$(uname -m)" = aarch64
ENV=/nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/envs/vllm026
export PYTHONPATH=$ENV:$R PYTHONNOUSERSITE=1 PATH=$ENV/bin:$PATH
export HF_HOME=$R/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT=$R/.cache/vllm TRITON_CACHE_DIR=$R/.cache/triton FLASHINFER_WORKSPACE_BASE=$R/.cache
# No CUDA compiler on the nodes: keep vLLM away from FlashInfer kernels that are built at run time.
export VLLM_USE_FLASHINFER_SAMPLER=0
PY=$HOME/miniconda3/envs/opsa-slime/bin/python3.12
echo "job=$SLURM_JOB_ID node=$(hostname) git=$(git rev-parse --short HEAD) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=${OURO_MODEL:-$R/../opsa/models/Ouro-1.4B-Thinking}
if [[ ${OURO_GPUS:-1} -gt 1 ]]; then
    # torchrun's own workers would start Python without -S, so hand it the whole command with --no-python.
    exec $PY -S -u -m torch.distributed.run --standalone --nproc-per-node "$OURO_GPUS" --no-python \
        $PY -S -u -m "${OURO_MODULE:-experiments.ouro_vllm}" "$@" --model "$MODEL" --work "$R/checkpoints/ouro-stage0"
fi
exec $PY -S -u -m "${OURO_MODULE:-experiments.ouro_vllm}" "$@" --model "$MODEL" --work "$R/checkpoints/ouro-stage0"
