#!/bin/bash
#SBATCH --account=ehpc-reg-2026r01-278-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%j.out
# Loops versus reasoning length on Ouro-1.4B-Thinking, on one Arrhenius GH200 (aarch64).
# Runs "think" and then "answer" with the same arguments. Submit from the repository root.
# transformers 4.54.1, tokenizers 0.21.4 and huggingface_hub 0.34.4 sit in their own directory,
# because the model code does not run on the version in the environment.
# That directory also holds a kernels/__init__.py that only raises ImportError: the environment's
# kernels package breaks with this huggingface_hub. For the same reason _kernels_available is set to
# False in transformers/utils/import_utils.py there.
# Usage: sbatch -J ouro-dl -t 01:30:00 scripts/slurm/arrhenius_ouro.sbatch --name b2048 --depths 2 \
#            --samples 16 --seed 102 --temperature 0.7 --budget 2048 --memory 70 --minutes 40
set -eo pipefail
R=$SLURM_SUBMIT_DIR
cd "$R"
test "$(uname -m)" = aarch64
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate opsa-slime
export PYTHONPATH=$R/.cache/ouro-transformers-4.54.1:$R PYTHONNOUSERSITE=1
export HF_HOME=$R/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "job=$SLURM_JOB_ID node=$(hostname) git=$(git rev-parse --short HEAD) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
MODEL=${OURO_MODEL:-$R/../opsa/models/Ouro-1.4B-Thinking} WORK=${OURO_WORK:-$R/checkpoints/ouro-depth-length}
if [[ -n "${OURO_MODULE:-}" ]]; then  # any other experiment; with OURO_GPUS > 1 one process per GPU
    if [[ "${OURO_GPUS:-1}" -gt 1 ]]; then
        exec python -u -m torch.distributed.run --standalone --nproc-per-node "$OURO_GPUS" -m "$OURO_MODULE" "$@" \
            --model "$MODEL" --work "$WORK"
    fi
    exec python -u -m "$OURO_MODULE" "$@" --model "$MODEL" --work "$WORK"
fi
for stage in think answer; do
    python -u -m experiments.ouro_depth_length $stage "$@" \
        --model "$MODEL" --work "$WORK"
done
