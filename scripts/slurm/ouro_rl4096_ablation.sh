#!/bin/bash
# Training-mechanism ablations of softgate (user 2027-01-01, "第一优先"): same recipe as the 4096 softgate run
# (mixed-2048 questions, 200 steps, 4 GPUs, from the original model), but the depth during RL comes from
#   gate: the original deterministic gate rule (q 0.2857), gate frozen, no decision log-probabilities
#   rand: random depth independent of the gate (third loop p 0.41, fourth p 0.055 after a third: the softgate run's
#         average depth), gate frozen
# Dev (256 x 4, gate q 0.2857) at steps 100-200, best dev step -> full test with the gate. Jobs at nice 10 (behind R-11).
# Run on the login node with nohup:  bash scripts/slurm/ouro_rl4096_ablation.sh gate|rand
MODE=$1; NAME=abl-$MODE
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-4096/$NAME; D=$P/ouro/rl-4096/dev; T=$P/ouro/rl-4096/test
cd /home/rc-cao1/caomingyu/llm-merge-loop
TRAIN=(--mode $MODE --quantile 0.2857 --questions results/ouro-dapo/mixed-2048.json --budget 4096 --steps 200
       --save-every 25 --questions-per-gpu 8 --group 8 --memory 150 --minutes 690 --out $R)
submit() {
  OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable --nice=10 -J ouro-rl-$NAME \
    --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" "$@"
}
job=$(submit)
echo "$(date '+%F %T') training $job"
tries=0
while true; do  # resubmit from the newest save if the job ends early
  sleep 300
  squeue -h -j $job 2>/dev/null | grep -q . && continue
  [ -f $R/step-200/model.safetensors ] && break
  latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
  [ $tries -ge 6 ] && { echo "$(date '+%F %T') giving up at step ${latest:-none}"; exit 1; }
  tries=$((tries + 1))
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then
    job=$(submit --start $R/step-$latest --first-step $latest)
  else
    job=$(submit)
  fi
  echo "$(date '+%F %T') resubmitted from ${latest:-scratch} as $job"
done
ids=()
for s in 100 125 150 175 200; do
  ids+=($(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$s sbatch --parsable \
    --nice=10 -J ouro-dev-$NAME-$s -t 03:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets 4096 --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 \
    --out $D/$NAME-step-$s/gate))
done
echo "$(date '+%F %T') dev ${ids[*]}"
while squeue -h -j $(IFS=,; echo "${ids[*]}") 2>/dev/null | grep -q .; do sleep 300; done
best=$(python3 - "$D" "$NAME" <<'PY'
import json, sys, glob
acc = {}
for s in (100, 125, 150, 175, 200):
    rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/{sys.argv[2]}-step-{s}/gate/eval-*.jsonl") for l in open(f)]
    if rows:
        acc[s] = sum(r["correct"] for r in rows) / len(rows)
print(max(acc, key=acc.get)); print(acc, file=sys.stderr)
PY
)
echo "$(date '+%F %T') best dev step $best"
for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$best sbatch --parsable \
    --nice=10 -J ouro-test-$NAME-$best-$1 -t 06:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 --memory 230 \
    --out $T/$NAME-$best/$1/gate
done
echo "$(date '+%F %T') test submitted"
