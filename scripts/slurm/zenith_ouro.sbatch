#!/bin/bash
#SBATCH -A airr-p130-zenith-gpu
#SBATCH -p airr-mi355x
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
# Ouro-1.4B-Thinking on AIRR Zenith (CSD3, AMD MI355X), inside the ROCm container
# verl-0.7.1-rocm7.0.2-vllm0.20.2.sif (torch 2.9 ROCm, vLLM 0.20.2 with native Ouro, transformers 5.14).
#
#   OURO_ENV=vllm (default): the container's own packages; for experiments.ouro_vllm (fixed loop counts).
#   OURO_ENV=hf: transformers 4.54.1, tokenizers 0.21.4, huggingface_hub 0.34.4 put first on PYTHONPATH from
#     $P/pyuser-ouro/transformers-4.54.1, because the model's own code does not run on newer transformers;
#     for our own decoding (ouro_depth_controller.py, ouro_budget_rl.py, ...). Installed with
#       apptainer exec $SIF pip install --no-deps --target $P/pyuser-ouro/transformers-4.54.1 \
#           transformers==4.54.1 tokenizers==0.21.4 huggingface_hub==0.34.4
#
# Usage (from the repository root): OURO_MODULE=experiments.ouro_vllm [OURO_WORK=...] [OURO_GPUS=N] \
#   sbatch -J name -t 01:00:00 [--gres=gpu:N -c 16N] scripts/slurm/zenith_ouro.sbatch <module arguments>
# --model and --work are appended. Outputs, checkpoints and logs belong on RDS ($P), not in the home quota.
set -eo pipefail
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
R=$SLURM_SUBMIT_DIR
cd "$R"
SIF=${SIF:-$P/containers/verl-0.7.1-rocm7.0.2-vllm0.20.2.sif}
MODEL=${OURO_MODEL:-$P/models/Ouro-1.4B-Thinking}
WORK=${OURO_WORK:-$P/ouro/work}
MODULE=${OURO_MODULE:?set OURO_MODULE, e.g. experiments.ouro_vllm}
GPUS=${ROCR_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-0}}
mkdir -p "$WORK" "$P/cache/ouro"
PYPATH=$R
[[ ${OURO_ENV:-vllm} == hf ]] && PYPATH=$P/pyuser-ouro/transformers-4.54.1:$R

# Slurm hands the AMD GPUs over as ROCR_VISIBLE_DEVICES, which --cleanenv drops: pass them as HIP_VISIBLE_DEVICES.
# An env file, not --env, because --env splits a list of GPUs on its commas.
ENVFILE=$(mktemp "$P/cache/ouro/env.XXXXXX")
# vLLM's compile cache key ignores hf_overrides, so a run with another --depth loads a graph compiled for a
# different loop count and dies ("too many values to unpack"): give each --depth its own OURO_VLLM_CACHE.
# A torch compile cache per job: jobs on the same node with different loop counts shared /tmp/torchinductor_$USER
# and loaded each other's compiled graphs ("too many values to unpack").
INDUCTOR=/tmp/torchinductor-$SLURM_JOB_ID
trap 'rm -rf "$ENVFILE" "$INDUCTOR"' EXIT
cat > "$ENVFILE" <<ENV
HIP_VISIBLE_DEVICES="$GPUS"
HOME=$HOME
PYTHONPATH=$PYPATH
PYTHONNOUSERSITE=1
PYTHONUNBUFFERED=1
HF_HOME=$P/cache/hf
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
TOKENIZERS_PARALLELISM=false
VLLM_CACHE_ROOT=${OURO_VLLM_CACHE:-$P/cache/ouro/vllm}
TRITON_CACHE_DIR=$P/cache/ouro/triton
TORCHINDUCTOR_CACHE_DIR=$INDUCTOR
ENV

echo "job=$SLURM_JOB_ID node=$(hostname) git=$(git rev-parse --short HEAD) env=${OURO_ENV:-vllm} gpus=$GPUS module=$MODULE args=$*"
# The loader memory-maps the weights and page faults on the shared filesystem can crawl: read them once first.
cat "$MODEL"/*.safetensors > /dev/null
RUN=(apptainer exec --rocm --cleanenv -B /rds --pwd "$R" --env-file "$ENVFILE" "$SIF")
"${RUN[@]}" rocm-smi --showproductname --showmeminfo vram 2>/dev/null | grep -E "Card series|Total Memory" | head -2 || true
if [[ ${OURO_GPUS:-1} -gt 1 ]]; then
    exec "${RUN[@]}" python -u -m torch.distributed.run --standalone --nproc-per-node "$OURO_GPUS" -m "$MODULE" "$@" \
        --model "$MODEL" --work "$WORK"
fi
exec "${RUN[@]}" python -u -m "$MODULE" "$@" --model "$MODEL" --work "$WORK"
