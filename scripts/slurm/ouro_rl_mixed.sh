#!/bin/bash
# R-11: mixed-budget softgate RL on Ouro-1.4B (user 2026-12-30). Same as the 4096 softgate run (mixed-2048 questions,
# tau 0.25, q 0.2857, 200 steps, 8 questions x 8 traces per GPU, 4 GPUs, from the original model), but every question
# gets one of the budgets 2048 / 4096 / 8192 (cycled), stated in the prompt. Motivation (R-4): the 4096-trained
# softgate leads at 4096 (+6.9 over original + gate) but the lead shrinks at 8192 (+2.3) and turns negative at 16k (-2.8).
# Dev (256 x 4, gate) at steps 100-200 and all three budgets; best step = highest mean dev accuracy over the budgets;
# then the full test at 2048 / 4096 / 8192 with the gate. ~110 (training) + ~12 (dev) + ~12 (test) GPU hours.
# Run on the login node with nohup: it submits training (resubmitting from the newest save), then dev, then the test.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-mixed/softgate; D=$P/ouro/rl-mixed/dev; T=$P/ouro/rl-mixed/test
BUDGETS="2048 4096 8192"
cd /home/rc-cao1/caomingyu/llm-merge-loop
mkdir -p $R $D $T
TRAIN=(--mode softgate --tau 0.25 --questions results/ouro-dapo/mixed-2048.json --train-budgets $BUDGETS --steps 200
       --save-every 25 --questions-per-gpu 8 --group 8 --memory 150 --minutes 690 --out $R)
submit() {
  OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-mixed \
    --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" "$@"
}
latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
if [ ! -f $R/step-200/model.safetensors ]; then
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then job=$(submit --start $R/step-$latest --first-step $latest)
  else job=$(submit); fi
  echo "$(date '+%F %T') training $job (from ${latest:-scratch})"
fi
tries=0
while [ ! -f $R/step-200/model.safetensors ]; do
  sleep 300
  squeue -h -j $job 2>/dev/null | grep -q . && continue
  [ -f $R/step-200/model.safetensors ] && break
  latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
  [ $tries -ge 6 ] && { echo "$(date '+%F %T') giving up at step ${latest:-none}"; exit 1; }
  tries=$((tries + 1))
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then job=$(submit --start $R/step-$latest --first-step $latest)
  else job=$(submit); fi
  echo "$(date '+%F %T') resubmitted from ${latest:-scratch} as $job"
done
ids=()
for s in 100 125 150 175 200; do for b in $BUDGETS; do
  [ -n "$(ls $D/step-$s/b$b/gate/eval-*.jsonl 2>/dev/null)" ] && continue
  ids+=($(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$s sbatch --parsable \
    -J ouro-dev-mixed-$s-b$b -t 04:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets $b --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 \
    --out $D/step-$s/b$b/gate))
done; done
echo "$(date '+%F %T') dev ${ids[*]}"
[ ${#ids[@]} -gt 0 ] && while squeue -h -j $(IFS=,; echo "${ids[*]}") 2>/dev/null | grep -q .; do sleep 300; done
best=$(python3 - "$D" $BUDGETS <<'PY'
import json, sys, glob
d, budgets = sys.argv[1], sys.argv[2:]
acc = {}
for s in (100, 125, 150, 175, 200):
    per = []
    for b in budgets:
        rows = [json.loads(l) for f in glob.glob(f"{d}/step-{s}/b{b}/gate/eval-*.jsonl") for l in open(f)]
        if rows:
            per.append(sum(r["correct"] for r in rows) / len(rows))
    if len(per) == len(budgets):
        acc[s] = sum(per) / len(per)
print(max(acc, key=acc.get)); print(acc, file=sys.stderr)
PY
)
echo "$(date '+%F %T') best dev step $best"
for b in $BUDGETS; do for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$best sbatch --parsable \
    -J ouro-test-mixed-$best-b$b-$1 -t 08:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets $b --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 --memory 230 \
    --out $T/step-$best/b$b/$1/gate
done; done
echo "$(date '+%F %T') test submitted"
