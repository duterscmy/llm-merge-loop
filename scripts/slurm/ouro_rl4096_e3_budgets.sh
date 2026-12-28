#!/bin/bash
# E3: models trained at budget 4096 evaluated on the full test at budgets 2048 and 8192 (prompt states the budget,
# as in all real runs), exit gate q = 0.2857: original, fixed-2 RL step 200, softgate step 175. ~18 GPU hours.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; T=$P/ouro/rl-4096/test-budgets
cd /home/rc-cao1/caomingyu/llm-merge-loop
declare -A MODEL=([base]=$P/models/Ouro-1.4B-Thinking [fixed2-200]=$P/ouro/rl-4096/fixed2/step-200
                  [softgate-175]=$P/ouro/rl-4096/softgate/step-175)
for b in 2048 8192; do for m in base fixed2-200 softgate-175; do for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=${MODEL[$m]} sbatch --parsable \
    -J ouro-e3-$m-b$b-$1 -t $([ $b = 8192 ] && echo 12:00:00 || echo 06:00:00) scripts/slurm/zenith_ouro.sbatch eval \
    --group gate --quantile 0.2857 --budgets $b --answer-depth 4 --questions results/ouro-controller/data/$1.json \
    --samples $2 --memory 230 --out $T/b$b/$m/$1/gate
done; done; done
