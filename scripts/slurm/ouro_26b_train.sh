#!/bin/bash
# R-8 training watcher (user 2027-01-01: submit 2.6B now at single budget 4096; if R-11 favours mixed budgets, continue
# from these checkpoints with mixed training later). One watcher per run:
#   bash scripts/slurm/ouro_26b_train.sh fixed2|softgate      (nohup, login node)
# Training as ouro_26b_main.sh train (4 GPUs, 200 steps, saves every 25, q from $O/gate-q.txt, tau 0.25), in 36-hour
# legs (the gpu1 QOS maximum; user 2027-01-01), softgate first: the fixed-2 baseline runs at nice 5. Legs with one standby leg always queued (scripts/slurm/ouro_rl_standby.sbatch, job name ouro-26b-rl-NAME-sb).
# Dev (256 x 4, gate, 4096) of every save from step 100 as soon as it exists; after training and dev, the best dev step
# goes to $O/rl/NAME/best.txt; the watcher that finishes second submits the full test of both best steps (the original
# model's test is submitted separately by ouro_26b_main.sh test-base).
NAME=$1; MODE=$([ "$NAME" = fixed2 ] && echo 2 || echo softgate); NICE=$([ "$NAME" = fixed2 ] && echo 5 || echo 0)
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; O=$P/ouro/26b; M=$P/models/Ouro-2.6B-Thinking; R=$O/rl/$NAME; D=$O/dev
Q=$(cat $O/gate-q.txt); STEPS=200
cd /home/rc-cao1/caomingyu/llm-merge-loop
mkdir -p $R $D
TRAIN=(--mode $MODE --quantile $Q --tau 0.25 --questions results/ouro-dapo-26b/mixed-2048.json --budget 4096
       --steps $STEPS --save-every 25 --questions-per-gpu 8 --group 8 --memory 75 --batch-tokens 20000 --minutes 2130
       --out $R)
export OURO_ENV=hf OURO_MODEL=$M OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl
submit() { sbatch --parsable --nice=$NICE -J ouro-26b-rl-$NAME --gres=gpu:4 -c 64 --mem=1125G -t 36:00:00 \
  scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" "$@"; }
standby() { SB_PREFIX=ouro-26b-rl-$NAME SB_RUN=$R SB_STEPS=$STEPS sbatch --parsable --nice=$NICE -J ouro-26b-rl-$NAME-sb "$@" \
  --gres=gpu:4 -c 64 --mem=1125G -t 36:00:00 scripts/slurm/ouro_rl_standby.sbatch "${TRAIN[@]}"; }
dev() {
  for s in 100 125 150 175 200; do
    [ -f $R/step-$s/model.safetensors ] || continue
    [ -e $D/$NAME-step-$s/submitted ] && continue
    mkdir -p $D/$NAME-step-$s
    id=$(OURO_ENV=hf OURO_MODEL=$R/step-$s OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
      -J ouro-26b-dev-$NAME-$s -t 05:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile $Q \
      --budgets 4096 --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 \
      --out $D/$NAME-step-$s/gate) && echo $id > $D/$NAME-step-$s/submitted
    echo "$(date '+%F %T') dev step $s: $id"
  done
}
running() { squeue -h -j "$1" -o %T 2>/dev/null | grep -qE "RUNNING|COMPLETING"; }
queued() { squeue -h -j "$1" 2>/dev/null | grep -q .; }
job=$(squeue -h -u $USER -n ouro-26b-rl-$NAME -o %i | head -1)
sb=$(squeue -h -u $USER -n ouro-26b-rl-$NAME-sb -o %i | head -1)
latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
if [ -z "$job" ] && [ ! -f $R/step-$STEPS/model.safetensors ]; then
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then job=$(submit --start $R/step-$latest --first-step $latest)
  else job=$(submit); fi
  echo "$(date '+%F %T') training $job (from ${latest:-scratch})"
else echo "$(date '+%F %T') adopted training $job, standby ${sb:-none}"; fi
tries=0
while [ ! -f $R/step-$STEPS/model.safetensors ]; do
  sleep 120
  dev
  if running "$job" && { [ -z "$sb" ] || ! queued "$sb"; }; then
    sb=$(standby --begin=now+10minutes); echo "$(date '+%F %T') standby $sb queued"
  fi
  queued "$job" && continue
  [ -f $R/step-$STEPS/model.safetensors ] && break
  if [ -n "$sb" ] && queued "$sb"; then
    sleep 60
    if running "$sb" || queued "$sb"; then job=$sb; sb=; echo "$(date '+%F %T') standby $job is the next leg"; continue; fi
  fi
  latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
  [ $tries -ge 8 ] && { echo "$(date '+%F %T') giving up at step ${latest:-none}"; exit 1; }
  tries=$((tries + 1))
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then job=$(submit --start $R/step-$latest --first-step $latest)
  else job=$(submit); fi
  echo "$(date '+%F %T') resubmitted from ${latest:-scratch} as $job"
done
[ -n "$sb" ] && scancel $sb 2>/dev/null
dev
ids=($(cat $D/$NAME-step-*/submitted 2>/dev/null))
echo "$(date '+%F %T') training done; waiting for dev ${ids[*]}"
while squeue -h -j $(IFS=,; echo "${ids[*]}") 2>/dev/null | grep -q .; do sleep 300; done
python3 - "$D" "$NAME" > $R/best.txt <<'PY'
import json, sys, glob
acc = {}
for s in (100, 125, 150, 175, 200):
    rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/{sys.argv[2]}-step-{s}/gate/eval-*.jsonl") for l in open(f)]
    if len(rows) == 1024:
        acc[s] = sum(r["correct"] for r in rows) / len(rows)
print(max(acc, key=acc.get)); print(acc, file=sys.stderr)
PY
echo "$(date '+%F %T') best dev step $(cat $R/best.txt)"
other=$([ $NAME = fixed2 ] && echo softgate || echo fixed2)
if [ -s $O/rl/$other/best.txt ] && mkdir $O/test-submitted 2>/dev/null; then
  bash scripts/slurm/ouro_26b_main.sh test-trained
  echo "$(date '+%F %T') test submitted"
fi
