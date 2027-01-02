#!/bin/bash
#SBATCH -A airr-p129-zenith-gpu
#SBATCH -p mi355x
#SBATCH -N 1
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
# R-11 standby: queued while a training job is still running so the next leg does not start queueing only after the
# current one ends. On start: if another R-11 training job is running (or training is finished), exit at once
# (a few seconds of allocation); otherwise resume from the newest save via zenith_ouro.sbatch.
# Submitted and replaced by scripts/slurm/ouro_rl_mixed.sh; never run by hand.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-mixed/softgate
cd /home/rc-cao1/caomingyu/llm-merge-loop
other=$(squeue -h -u $USER -t R,CG -o "%i %j" | awk -v me=$SLURM_JOB_ID '$1 != me && $2 ~ /^ouro-rl-mixed/' | head -1)
if [ -n "$other" ] || [ -f $R/step-${MIX_STEPS:-200}/model.safetensors ]; then
  echo "standby $SLURM_JOB_ID: training job running ($other) or finished; exiting"; exit 0
fi
latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
[ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ] || { echo "no resumable save"; exit 1; }
echo "standby $SLURM_JOB_ID: resuming from step $latest"
exec bash scripts/slurm/zenith_ouro.sbatch train "$@" --start $R/step-$latest --first-step $latest
