#!/bin/bash
# Threshold curve on the full 4096 test (paper figure; thresholds were chosen on dev, this only shows robustness):
# original, fixed-2 RL step 200 and softgate step 175 at q in {0.1, 0.4, 0.5}, softgate also at 0.2, and softgate at
# fixed depth 2 (the q = 0 end; the other two models have it already). 0.2857 and 0.2 exist for the rest.
# 11 settings x 2 jobs, ~33 GPU hours. Outputs next to the existing ones in $P/ouro/rl-4096/test/<model>-q<q>/.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; T=$P/ouro/rl-4096/test
cd /home/rc-cao1/caomingyu/llm-merge-loop
declare -A MODEL=([base]=$P/models/Ouro-1.4B-Thinking [fixed2-200]=$P/ouro/rl-4096/fixed2/step-200
                  [softgate-175]=$P/ouro/rl-4096/softgate/step-175)
run() {  # name group quantile out
  for spec in "competition 16" "broad 2"; do set -- "$@" $spec
    OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=${MODEL[$1]} sbatch --parsable \
      -J ouro-qcurve-$4-$5 -t 06:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $2 --quantile $3 --budgets 4096 \
      --answer-depth 4 --questions results/ouro-controller/data/$5.json --samples $6 --memory 230 --out $T/$4/$5/$2
    set -- "${@:1:4}"
  done
}
for m in base fixed2-200 softgate-175; do for q in 0.1 0.4 0.5; do run $m gate $q $m-q$q; done; done
run softgate-175 gate 0.2 softgate-175-q0.2
run softgate-175 2 0.2857 softgate-175
