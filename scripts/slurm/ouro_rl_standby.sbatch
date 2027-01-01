#!/bin/bash
#SBATCH -A airr-p129-zenith-gpu
#SBATCH -p mi355x
#SBATCH -N 1
#SBATCH -o /rds/project/rds-ANp1r5rmWwQ/rc-cao1/logs/%x-%j.out
# Generic standby leg for a training watcher (as ouro_rl_mixed_standby.sbatch, parameterised): queued while a leg runs;
# on start, exit at once if another running job's name starts with $SB_PREFIX or $SB_RUN/step-$SB_STEPS exists,
# otherwise resume from the newest save in $SB_RUN. Env (exported by sbatch): SB_PREFIX, SB_RUN, SB_STEPS, OURO_*.
cd /home/rc-cao1/caomingyu/llm-merge-loop
other=$(squeue -h -u $USER -t R,CG -o "%i %j" | awk -v me=$SLURM_JOB_ID -v p="$SB_PREFIX" '$1 != me && index($2, p) == 1' | head -1)
if [ -n "$other" ] || [ -f $SB_RUN/step-$SB_STEPS/model.safetensors ]; then
  echo "standby $SLURM_JOB_ID: training job running ($other) or finished; exiting"; exit 0
fi
latest=$(ls -d $SB_RUN/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
[ -n "$latest" ] && [ -f $SB_RUN/step-$latest/optimizer.pt ] || { echo "no resumable save"; exit 1; }
echo "standby $SLURM_JOB_ID: resuming from step $latest"
exec bash scripts/slurm/zenith_ouro.sbatch train "$@" --start $SB_RUN/step-$latest --first-step $latest
