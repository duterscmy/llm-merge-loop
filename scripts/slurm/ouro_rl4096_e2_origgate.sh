#!/bin/bash
# E2 ablation: softgate step 175 with the original model's exit gate put back (experiments/ouro_swap_gate.py builds
# $P/ouro/rl-4096/softgate/step-175-origgate), full 4096 test at q 0.2857, same settings as the main test. ~3 GPU hours.
# The other half of E2 (softgate at fixed depth 2) is R-3's q = 0 point.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; T=$P/ouro/rl-4096/test
cd /home/rc-cao1/caomingyu/llm-merge-loop
for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$P/ouro/rl-4096/softgate/step-175-origgate \
    sbatch --parsable --nice=5 -J ouro-e2-origgate-$1 -t 06:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate \
    --quantile 0.2857 --budgets 4096 --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 \
    --memory 230 --out $T/softgate-175-origgate/$1/gate
done
