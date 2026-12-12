#!/bin/bash
#SBATCH --account=ehpc-reg-2026r01-278-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%j.out
# One prune + loop step on Arrhenius (aarch64 GH200 nodes; they have internet access, so
# models and evaluation datasets are fetched inside the job).
# Submit from the repository root. The first run is "setup": it installs the Transformers
# overlay, downloads the model, packs the data and prunes the 2:4 SparseGPT base.
# Usage: sbatch -J pl-setup -t 04:00:00 scripts/slurm/arrhenius.sbatch setup
#        sbatch -J pl-tasks -t 04:00:00 scripts/slurm/arrhenius.sbatch tasks --tag ...
# Distillation fits on two 96 GB GPUs (--layers-per-gpu 18,18) and uses the other module:
#        sbatch -J pl-distill -t 04:00:00 --gres=gpu:2 --cpus-per-task=32 \
#            --export=ALL,PL_MODULE=experiments.prune_loop_distill scripts/slurm/arrhenius.sbatch train ...
set -eo pipefail
R=$SLURM_SUBMIT_DIR
W=$R/checkpoints/prune-loop
OVERLAY=$R/.cache/qwen3-transformers-4.51.3
MODEL=$R/models/Qwen3-8B-Base
DATA=$W/data/blocks.pt
cd "$R"
test "$(uname -m)" = aarch64
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate /nobackup/proj/disk/ehpc-reg-2026r01-278/personal/mingyu/conda/envs/come
export HF_HOME=$R/.cache/huggingface TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH=$OVERLAY:$R:$R/evaluate
echo "job=$SLURM_JOB_ID node=$(hostname) git=$(git rev-parse --short HEAD) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ "$1" == setup ]]; then
    if [[ ! -d "$OVERLAY/transformers" ]]; then
        pip install --no-deps --target "$OVERLAY" transformers==4.51.3 tokenizers==0.21.4 huggingface_hub==0.30.2
    fi
    python -c "import transformers, torch, datasets; print(transformers.__version__, torch.__version__, datasets.__version__)"
    if [[ ! -f "$MODEL/config.json" ]]; then
        python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B-Base', local_dir='$MODEL')"
    fi
    [[ -f "$DATA" ]] || python -u -m experiments.prune_loop prepare --model "$MODEL" --data "$DATA"
    [[ -f "$W/data/train-blocks.pt" ]] || python -u -m experiments.prune_loop_distill prepare \
        --model "$MODEL" --data "$DATA" --train-data "$W/data/train-blocks.pt"
    exec python -u -m experiments.prune_loop extra --model "$MODEL" --data "$DATA" \
        --setting nm24 --pruner sparsegpt --loop-only --val-blocks 32 --max-moves 8 \
        --save-weights "$W/nm24-sparsegpt" --tag nm24-sparsegpt-select-arrhenius
fi
exec python -u -m "${PL_MODULE:-experiments.prune_loop}" "$@" --model "$MODEL" --data "$DATA"
