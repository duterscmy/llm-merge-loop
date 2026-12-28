#!/bin/bash
# E6: length-penalty RL baseline. Same as the fixed-2 RL at budget 4096 (mixed-2048 questions, 200 steps, 4 GPUs),
# reward = correct * (1 - 0.2 * tokens / 2048) (conservative alpha). Dev (256 x 4, gate q = 0.2857) at steps
# 100-200; the best dev step goes to the full test with and without the gate. ~20 + 2 (dev) + 3 (test) GPU hours.
# Run on the login node with nohup: it submits training, then dev, then the test.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-4096/lenpen; D=$P/ouro/rl-4096/dev; T=$P/ouro/rl-4096/test
cd /home/rc-cao1/caomingyu/llm-merge-loop
TRAIN=(--mode 2 --questions results/ouro-dapo/mixed-2048.json --budget 4096 --length-penalty 0.2 --steps 200
       --save-every 25 --questions-per-gpu 8 --group 8 --memory 150 --minutes 690 --out $R)
job=$(OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-lenpen \
  --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}")
echo "$(date '+%F %T') training $job"
tries=0
while true; do  # resubmit from the newest save if the job ends early (as the 16k watcher)
  sleep 300
  squeue -h -j $job 2>/dev/null | grep -q . && continue
  [ -f $R/step-200/model.safetensors ] && break
  latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
  [ $tries -ge 4 ] && { echo "$(date '+%F %T') giving up at step ${latest:-none}"; exit 1; }
  tries=$((tries + 1))
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then
    job=$(OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-lenpen \
      --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" \
      --start $R/step-$latest --first-step $latest)
  else
    job=$(OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-lenpen \
      --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}")
  fi
  echo "$(date '+%F %T') resubmitted from ${latest:-scratch} as $job"
done
ids=()
for s in 100 125 150 175 200; do
  ids+=($(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$s sbatch --parsable \
    -J ouro-dev-lenpen-$s -t 03:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets 4096 --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 \
    --out $D/lenpen-step-$s/gate))
done
echo "$(date '+%F %T') dev ${ids[*]}"
while squeue -h -j $(IFS=,; echo "${ids[*]}") 2>/dev/null | grep -q .; do sleep 300; done
best=$(python3 - "$D" <<'PY'
import json, sys, glob
acc = {}
for s in (100, 125, 150, 175, 200):
    rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/lenpen-step-{s}/gate/eval-*.jsonl") for l in open(f)]
    if rows:
        acc[s] = sum(r["correct"] for r in rows) / len(rows)
print(max(acc, key=acc.get), file=sys.stdout); print(acc, file=sys.stderr)
PY
)
echo "$(date '+%F %T') best dev step $best"
for g in gate 2; do for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$best sbatch --parsable \
    -J ouro-test-lenpen-$best-$1-$g -t 06:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $g --quantile 0.2857 \
    --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 --memory 230 \
    --out $T/lenpen-$best/$1/$g
done; done
echo "$(date '+%F %T') test submitted"
