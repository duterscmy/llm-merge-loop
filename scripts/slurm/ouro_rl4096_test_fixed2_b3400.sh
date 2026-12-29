#!/bin/bash
# Full 4096 test of fixed2-b3400 step 200 with the gate at q=0.2857 (user 2026-12-25: 4096 tests at 0.2857 only).
cd /home/rc-cao1/caomingyu/llm-merge-loop
until [ -f /rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096/fixed2-b3400/step-200/model.safetensors ]; do sleep 300; done; sleep 120
for q in 0.2857; do for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096/fixed2-b3400/step-200 sbatch --parsable \
    -J ouro-test-fixed2-b3400-$1-q$q -t 06:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile $q --budgets 4096 \
    --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 --memory 230 --out /rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096/test/fixed2-b3400-200-q$q/$1/gate
done; done
