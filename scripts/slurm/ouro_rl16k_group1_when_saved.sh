#!/bin/bash
# Evaluate the "group 1" test questions (original model + exit gate never finished within budget 16384; 280 questions,
# 924 traces, same samples as the full test via the "index" field) for each listed step once it is saved.
#   group1_when_saved.sh RUN TAG STEP [STEP ...]
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-16k; T=$P/ouro/test-16k-group1
RUN=$1; TAG=$2; shift 2
cd /home/rc-cao1/caomingyu/llm-merge-loop
for step in "$@"; do
  until [ -f $R/$RUN/step-$step/model.safetensors ]; do sleep 300; done; sleep 120
  for spec in "competition 0 26 16" "broad 0 127 2" "broad 127 254 2"; do set -- $spec
    id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/$RUN/step-$step sbatch --parsable \
      -J ouro-g1-$TAG$step-$1-$2 -t 10:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
      --budgets 16384 --answer-depth 4 --questions results/ouro-16k/group1-$1.json --part $2 $3 --samples $4 --memory 230 \
      --out $T/$TAG$step/$1/gate)
    echo "$(date '+%F %T') $TAG$step $1-$2 as $id"
  done
done
