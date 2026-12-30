#!/bin/bash
# Finding 1 without a budget (user 2026-12-30): the original model with the exit gate (q 0.2857) and with random
# deepening at the same mean depth (rand, 3 loops with probability 0.38: the gate gives 2.38-2.40 loops per token on
# the 4096 and 16k tests), both with no budget in the prompt and stopped only at 16,384 reasoning tokens, answer at
# 4 loops. Compared with the motivation traces of fixed 2 and 4 loops at the same 16,384-token cut (fixed 4: 65.3 at
# 16k vs 66.1 at 32k). Two benchmarks only (user 2026-12-30: findings need not use the full test set):
# AIME24+25 (competition questions 0-59, 4 samples each, 240 traces) and MATH-500 (broad questions 0-499, 2 samples
# each, 1,000 traces). --part keeps the question index of the full file, so the samples match a full run.
#   ouro_unbounded_f1.sh [gate|rand ...]
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; O=$P/ouro/unbounded
cd /home/rc-cao1/caomingyu/llm-merge-loop
# (MATH-500 dropped by the user 2026-12-30: F1 uses AIME24+25 only; the broad specs are kept for reference.)
# MATH-500 in 5 parts of 100 questions: static batches of 17 rows (230 GB of KV at 16k) run until their longest trace
# ends, and about 3% of MATH-500 traces reach 16k, so one job for all 1,000 traces needs about 22 h (> 12 h limit).
#   ouro_unbounded_f1.sh [gate|rand ...]   SPECS="broad 0 100 2|..." overrides the parts
groups=${*:-gate rand}  # rand = F1-c (cancelled and restored by the user 2026-12-30)
SPECS=${SPECS:-"competition 0 30 4|competition 30 60 4"}
IFS='|' read -ra specs <<< "$SPECS"
for g in $groups; do for spec in "${specs[@]}"; do
  set -- $spec
  extra="--quantile 0.2857"; [ $g = rand ] && extra="--share 0.38 --deep 3"
  id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
    -J ouro-ub-$g-$1-$2 -t 10:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $g $extra --plain-prompt \
    --budgets 65536 --max-tokens 16384 --answer-depth 4 --questions results/ouro-controller/data/$1.json \
    --part $2 $3 --samples $4 --memory 230 --save-depths --out $O/$g/$1)
  echo "$(date '+%F %T') $g $1-$2 as $id"
done; done
