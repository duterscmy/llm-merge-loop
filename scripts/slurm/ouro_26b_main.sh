#!/bin/bash
# R-8: Ouro-2.6B-Thinking main results at budget 4096 (user 2026-12-30: main results only, no findings; prepare now,
# submit when the cluster has room). Same recipe as 1.4B: original + gate, fixed-2 RL + gate, softgate (tau 0.25),
# full test set (AIME/AMC x16, MATH-500/OlympiadBench x2), paired bootstrap. Everything on RDS under $O.
#
# Stages, run in order (each submits jobs and returns; the next stage needs the previous outputs):
#   select   8 vLLM jobs: fixed 2 loops, 8 samples per DAPO train question, cut 2048 tokens (as 1.4B, ~18 GPU h)
#   pick     CPU: keep questions with mixed results -> results/ouro-dapo-26b/mixed-2048.json
#   calib    1 job: gate quantiles on 24 dev questions; write the quantile for 0.358 extra loops per token
#            (the 1.4B calibration rule, which gave 0.2857) to $O/gate-q.txt by hand from the log
#   check    1 job: the RL log-probability / greedy-gate checks on 2.6B, and a 3-step speed run per mode
#   train    2 trainings (4 GPUs each): fixed 2 loops and softgate, 200 steps, saves every 25 (~40 GPU h each)
#   dev      dev set (256 x 4, gate) at steps 100-200 of both runs; pick the best step per run by dev accuracy
#   test     full test of the original model + gate and of both best steps with the gate
# Memory settings (--memory, --batch-tokens) are halved from 1.4B (2x layers -> 2x keys and values per token);
# confirm them with the check stage before train.
#   ouro_26b_main.sh STAGE
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; O=$P/ouro/26b; M=$P/models/Ouro-2.6B-Thinking
cd /home/rc-cao1/caomingyu/llm-merge-loop
Q=$(cat $O/gate-q.txt 2>/dev/null)
need_q() { [ -n "$Q" ] || { echo "write the calibrated quantile to $O/gate-q.txt first (stage calib)"; exit 1; }; }
mkdir -p $O

case $1 in
select)
  n=$(python3 -c "import json; print(len(json.load(open('results/ouro-dapo/train.json'))))"); step=$(( (n + 7) / 8 ))
  for i in 0 1 2 3 4 5 6 7; do
    OURO_MODEL=$M OURO_MODULE=experiments.ouro_vllm sbatch --parsable -J ouro-26b-sel-$i -t 04:00:00 \
      scripts/slurm/zenith_ouro.sbatch sample --questions results/ouro-dapo/train.json --part $((i * step)) $(((i + 1) * step)) \
      --depth 2 --longest 2048 --cuts 1024 2048 --samples 8 --seed 0 --out $O/dapo-select/part-$i
  done ;;
pick)
  apptainer exec -B /rds --pwd "$PWD" $P/containers/verl-0.7.1-rocm7.0.2-vllm0.20.2.sif python -m experiments.ouro_dapo_data select \
    --questions results/ouro-dapo/train.json --runs $O/dapo-select/part-* --cut 2048 --out results/ouro-dapo-26b ;;
calib)
  OURO_ENV=hf OURO_MODEL=$M OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable -J ouro-26b-calib -t 03:00:00 \
    scripts/slurm/zenith_ouro.sbatch gates --questions results/ouro-dapo/dev.json --budgets 4096 --plain-prompt \
    --check-questions 24 --memory 230 ;;
check)
  need_q
  OURO_ENV=hf OURO_MODEL=$M OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-26b-check -t 02:00:00 \
    scripts/slurm/zenith_ouro.sbatch check --questions results/ouro-dapo/dev.json --budget 4096 --quantile $Q --tau 0.25 \
    --check-questions 8 --memory 75
  for mode in 2 softgate; do
    OURO_ENV=hf OURO_MODEL=$M OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-26b-speed-$mode --gres=gpu:4 -c 64 \
      --mem=1125G -t 02:00:00 scripts/slurm/zenith_ouro.sbatch train --mode $mode --quantile $Q --tau 0.25 \
      --questions results/ouro-dapo-26b/mixed-2048.json --budget 4096 --steps 3 --save-every 1000 --questions-per-gpu 8 \
      --group 8 --memory 75 --batch-tokens 20000 --out $O/speed/$mode
  done ;;
train)
  need_q
  for mode in 2 softgate; do name=$([ $mode = 2 ] && echo fixed2 || echo softgate)
    OURO_ENV=hf OURO_MODEL=$M OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-26b-rl-$name --gres=gpu:4 -c 64 \
      --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train --mode $mode --quantile $Q --tau 0.25 \
      --questions results/ouro-dapo-26b/mixed-2048.json --budget 4096 --steps 200 --save-every 25 --questions-per-gpu 8 \
      --group 8 --memory 75 --batch-tokens 20000 --minutes 690 --out $O/rl/$name
  done
  echo "a run that stops early: resubmit with --start $O/rl/<name>/step-<last> --first-step <last>" ;;
dev)
  need_q
  for name in fixed2 softgate; do for s in 100 125 150 175 200; do
    OURO_ENV=hf OURO_MODEL=$O/rl/$name/step-$s OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
      -J ouro-26b-dev-$name-$s -t 05:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile $Q --budgets 4096 \
      --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 --out $O/dev/$name-step-$s/gate
  done; done ;;
test-base)  # original model + gate (no training needed)
  need_q
  for spec in "competition 0 50 16" "competition 50 0 16" "broad 0 541 2" "broad 541 0 2"; do set -- $spec
    OURO_ENV=hf OURO_MODEL=$M OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
      -J ouro-26b-test-base-$1-$2 -t 10:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile $Q \
      --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --part $2 $3 --samples $4 \
      --memory 230 --out $O/test/base/$1/gate
  done ;;
test-trained)  # best dev steps written by ouro_26b_train.sh to $O/rl/NAME/best.txt
  need_q
  for name in fixed2 softgate; do s=$(head -1 $O/rl/$name/best.txt); path=$O/rl/$name/step-$s
    for spec in "competition 0 50 16" "competition 50 0 16" "broad 0 541 2" "broad 541 0 2"; do set -- $spec
      OURO_ENV=hf OURO_MODEL=$path OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
        -J ouro-26b-test-$name-$s-$1-$2 -t 10:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile $Q \
        --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --part $2 $3 --samples $4 \
        --memory 230 --out $O/test/$name-$s/$1/gate
    done
  done ;;
test)
  need_q
  best() { python3 - "$O/dev" "$1" <<'PY'
import glob, json, sys
acc = {}
for s in (100, 125, 150, 175, 200):
    rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/{sys.argv[2]}-step-{s}/gate/eval-*.jsonl") for l in open(f)]
    if rows:
        acc[s] = sum(r["correct"] for r in rows) / len(rows)
print(max(acc, key=acc.get)); print(acc, file=sys.stderr)
PY
  }
  models=("base $M")
  for name in fixed2 softgate; do models+=("$name-$(best $name) $O/rl/$name/step-$(best $name)"); done
  for entry in "${models[@]}"; do set -- $entry; tag=$1; path=$2
    for spec in "competition 0 50 16" "competition 50 0 16" "broad 0 541 2" "broad 541 0 2"; do set -- $spec
      OURO_ENV=hf OURO_MODEL=$path OURO_GPUS=1 OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
        -J ouro-26b-test-$tag-$1-$2 -t 10:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile $Q \
        --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --part $2 $3 --samples $4 \
        --memory 230 --out $O/test/$tag/$1/gate
    done
  done ;;
*) sed -n 2,22p "$0"; exit 1 ;;
esac
