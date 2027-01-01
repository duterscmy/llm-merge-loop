#!/bin/bash
# Reference for R-11: dev set (256 x 4, gate q 0.2857) of the single-budget 4096 softgate at steps 100-200, evaluated
# at budgets 2048 and 8192 (4096 already exists in rl-4096/dev), same command as the R-11 dev evals.
# Output $P/ouro/rl-4096/dev-b{2048,8192}/softgate-step-S/gate (step-0 = original model).
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-4096/softgate
cd /home/rc-cao1/caomingyu/llm-merge-loop
for b in 2048 8192; do for s in 100 125 150 175 200; do
  out=$P/ouro/rl-4096/dev-b$b/softgate-step-$s/gate
  [ -n "$(ls $out/eval-*.jsonl 2>/dev/null)" ] && continue
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$s sbatch --parsable \
    -J ouro-dev-sg4096-$s-b$b -t 04:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets $b --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 --out $out
done; done
