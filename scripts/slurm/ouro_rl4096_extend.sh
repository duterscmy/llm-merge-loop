#!/bin/bash
# Extend a finished 4096 RL run from step 200 to at most 300 (user 2027-01-02: dev accuracy of the length-penalty run
# was still rising at step 200; softgate extended too, for the same treatment). NAME = lenpen | softgate | fixed2 | abl-gate | abl-rand.
# Uniform rule (user 2027-01-02): every 4096 RL run trains at least 200 and at most 300 steps, early stop checked after 200.
# Same recipe as the original run; LR is constant after warm-up and the optimizer state is saved, so this equals one
# longer run. Dev (256 x 4, budget 4096, same eval depth as the run's original dev) at every save 225-300.
# Early stop: once the two newest dev results both fail to beat the best earlier dev accuracy (patience 50 steps),
# cancel training. Best dev step over 100-300 -> full test with the gate and at fixed 2 (as R-5), unless that step was
# already tested. Nice 5 so R-11 goes first. Run on the login node with nohup: bash ... NAME; restart-safe.
NAME=$1
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-4096/$NAME; D=$P/ouro/rl-4096/dev; T=$P/ouro/rl-4096/test
STEPS=300; TESTG="gate 2"; NICE=5
cd /home/rc-cao1/caomingyu/llm-merge-loop
case $NAME in
  lenpen) RECIPE=(--mode 2 --length-penalty 0.2); DEVG=gate ;;
  softgate) RECIPE=(--mode softgate --quantile 0.2857 --tau 0.25); DEVG=gate ;;
  fixed2) RECIPE=(--mode 2); DEVG=2 ;;
  abl-gate|abl-rand) RECIPE=(--mode ${NAME#abl-} --quantile 0.2857); DEVG=gate; TESTG=gate; NICE=10 ;;
  *) echo "usage: $0 lenpen|softgate|fixed2|abl-gate|abl-rand"; exit 1 ;;
esac
TRAIN=("${RECIPE[@]}" --questions results/ouro-dapo/mixed-2048.json --budget 4096 --steps $STEPS
       --save-every 25 --questions-per-gpu 8 --group 8 --memory 150 --minutes 690 --out $R)
submit() {
  latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
  OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-$NAME --nice=$NICE \
    --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" \
    --start $R/step-$latest --first-step $latest
}
dev() {
  for s in $(seq 225 25 $STEPS); do
    [ -f $R/step-$s/model.safetensors ] || continue
    [ -e $D/$NAME-step-$s/submitted ] && continue
    mkdir -p $D/$NAME-step-$s
    id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$s sbatch --parsable \
      -J ouro-dev-$NAME-$s -t 03:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $DEVG --quantile 0.2857 \
      --budgets 4096 --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 \
      --out $D/$NAME-step-$s/$DEVG) && echo $id > $D/$NAME-step-$s/submitted
    echo "$(date '+%F %T') dev step $s: $id"
  done
}
devacc() {  # "step acc" for every finished dev (1,024 rows), steps in order; mode "best" prints the best step
  python3 - "$D" "$1" "$NAME" "$DEVG" <<'PY'
import json, sys, glob
d, mode, name, g = sys.argv[1:5]
acc = {}
for s in range(100, 301, 25):
    rows = [json.loads(l) for f in glob.glob(f"{d}/{name}-step-{s}/{g}/eval-*.jsonl") for l in open(f)]
    if len(rows) == 1024:
        acc[s] = sum(r["correct"] for r in rows) / len(rows)
if mode == "best":
    print(max(acc, key=acc.get)); print(acc, file=sys.stderr)
else:  # early stop: the two newest evaluated steps after 200 both fail to beat the best before them
    s = sorted(acc)
    late = [x for x in s if x > 200]
    stop = len(late) >= 2 and max(acc[late[-1]], acc[late[-2]]) <= max(acc[x] for x in s if x < late[-2])
    print("stop" if stop else "go")
PY
}
job=$(until out=$(squeue -h -u $USER -n ouro-rl-$NAME -o %i); do sleep 30; done; echo "$out" | head -1)  # retry: slurm is slow
if [ -z "$job" ] && [ ! -f $R/step-$STEPS/model.safetensors ] && [ ! -e $R/early-stopped ]; then
  job=$(submit); echo "$(date '+%F %T') training $job (from step 200)"
else echo "$(date '+%F %T') adopted training ${job:-none}"; fi
tries=0
while [ ! -f $R/step-$STEPS/model.safetensors ] && [ ! -e $R/early-stopped ]; do
  sleep 120
  dev
  if [ "$(devacc stop)" = stop ]; then
    scancel $job 2>/dev/null; touch $R/early-stopped
    echo "$(date '+%F %T') early stop (two newest dev results below the earlier best); training $job cancelled"; break
  fi
  squeue -h -j $job 2>/dev/null | grep -q . && continue
  [ -f $R/step-$STEPS/model.safetensors ] && break
  [ $tries -ge 4 ] && { echo "$(date '+%F %T') giving up"; exit 1; }
  tries=$((tries + 1)); job=$(submit); echo "$(date '+%F %T') resubmitted from the newest save as $job"
done
dev
ids=($(cat $D/$NAME-step-*/submitted 2>/dev/null))
echo "$(date '+%F %T') training done; waiting for dev ${ids[*]}"
while [ ${#ids[@]} -gt 0 ] && squeue -h -j $(IFS=,; echo "${ids[*]}") 2>/dev/null | grep -q .; do
  sleep 300
done
best=$(devacc best)
echo "$(date '+%F %T') best dev step $best"
[ -d $T/$NAME-$best ] && { echo "$(date '+%F %T') step $best already tested"; exit 0; }
for g in $TESTG; do for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$best sbatch --parsable \
    -J ouro-test-$NAME-$best-$1-$g -t 06:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $g --quantile 0.2857 \
    --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 --memory 230 \
    --out $T/$NAME-$best/$1/$g
done; done
echo "$(date '+%F %T') test submitted"
