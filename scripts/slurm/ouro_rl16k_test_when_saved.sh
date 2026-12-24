#!/bin/bash
# Submit the full 16k test (5 parts) for each listed step of a run once its checkpoint is saved.
#   test_when_saved.sh RUN TAG STEP [STEP ...]   e.g. test_when_saved.sh softgate sgwarm 150 200
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-16k; T=$P/ouro/test-16k
RUN=$1; TAG=$2; shift 2
cd /home/rc-cao1/caomingyu/llm-merge-loop
for step in "$@"; do
  until [ -f $R/$RUN/step-$step/model.safetensors ]; do sleep 300; done; sleep 120
  for spec in "competition 0 50 16" "competition 50 100 16" "broad 0 361 2" "broad 361 722 2" "broad 722 1081 2"; do set -- $spec
    id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/$RUN/step-$step sbatch --parsable \
      -J ouro-t16k-$TAG$step-$1-$2 -t 10:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
      --budgets 16384 --answer-depth 4 --questions results/ouro-controller/data/$1.json --part $2 $3 --samples $4 --memory 230 \
      --out $T/$TAG$step/$1/gate)
    echo "$(date '+%F %T') $TAG$step $1-$2 as $id"
  done
done
