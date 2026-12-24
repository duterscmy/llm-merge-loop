#!/bin/bash
# Watch one 16k RL run: dev eval (dev.json x 2, budget 16384) for every saved step; resubmit after a time-out
# until step LAST or until $R/RUN/STOP exists.
#   [DEV_Q=questions.json DEV_SAMPLES=2 DEV_DIR=dev] watch_run.sh RUN JOBID LAST GROUP -- TRAIN ARGS
#   (TRAIN ARGS without --start/--first-step/--steps/--out)
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
R=$P/ouro/rl-16k
RUN=$1; JOB=$2; LAST=$3; GROUP=$4; shift 5; TRAIN=("$@")
cd /home/rc-cao1/caomingyu/llm-merge-loop
DEV_Q=${DEV_Q:-results/ouro-dapo/dev.json}; DEV_SAMPLES=${DEV_SAMPLES:-2}; DD=$R/${DEV_DIR:-dev}
tries=0; done_list=$DD/submitted.txt; mkdir -p $DD; touch $done_list
while true; do
  for step in $(ls -d $R/$RUN/step-* 2>/dev/null | sed 's/.*step-//' | sort -n); do
    [ -f $R/$RUN/step-$step/model.safetensors ] || continue
    tag=$RUN-$step; grep -qx $tag $done_list && continue
    sleep 60  # let the save finish
    id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/$RUN/step-$step sbatch --parsable \
      -J ouro-dev16k-$tag -t 08:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $GROUP --quantile 0.2857 \
      --budgets 16384 --answer-depth 4 --questions $DEV_Q --samples $DEV_SAMPLES --memory 230 \
      --out $DD/$RUN-step-$step/$GROUP)
    echo $tag >> $done_list; echo "$(date '+%F %T') $RUN dev $tag as $id"
  done
  if ! squeue -h -j $JOB 2>/dev/null | grep -q .; then
    latest=$(ls -d $R/$RUN/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
    if [ -n "$latest" ] && [ "$latest" -lt "$LAST" ] && [ -f $R/$RUN/step-$latest/optimizer.pt ] && [ ! -f $R/$RUN/STOP ] && [ $tries -lt 6 ]; then
      tries=$((tries + 1))
      JOB=$(OURO_ENV=hf OURO_GPUS=8 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl16k-$RUN \
        --gres=gpu:8 -c 128 --mem=900G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" \
        --start $R/$RUN/step-$latest --first-step $latest --steps $LAST --out $R/$RUN)
      echo "$(date '+%F %T') $RUN resubmitted from step $latest as $JOB"
    else
      echo "$(date '+%F %T') $RUN training over (latest step ${latest:-none}); watcher finished"; break
    fi
  fi
  sleep 120
done
