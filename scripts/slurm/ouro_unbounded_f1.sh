#!/bin/bash
# Finding 1 without a budget (user 2026-12-30): the original model with the exit gate (q 0.2857) and with random
# deepening at the same mean depth (rand, 3 loops with probability 0.38: the gate gives 2.38-2.40 loops per token on
# the 4096 and 16k tests), both with no budget in the prompt and stopped only at 16,384 reasoning tokens, answer at
# 4 loops. Compared with the motivation traces of fixed 2 and 4 loops at the same 16,384-token cut (fixed 4: 65.3 at
# 16k vs 66.1 at 32k). Samples: 4 per competition question, 1 per broad question (1,481 traces per group).
#   ouro_unbounded_f1.sh [gate|rand ...]
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; O=$P/ouro/unbounded
cd /home/rc-cao1/caomingyu/llm-merge-loop
groups=${*:-gate rand}  # rand = F1-c (cancelled and restored by the user 2026-12-30)
for g in $groups; do for spec in "competition 0 50 4" "competition 50 0 4" "broad 0 361 1" "broad 361 722 1" "broad 722 0 1"; do
  set -- $spec
  extra="--quantile 0.2857"; [ $g = rand ] && extra="--share 0.38 --deep 3"
  id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable \
    -J ouro-ub-$g-$1-$2 -t 12:00:00 scripts/slurm/zenith_ouro.sbatch eval --group $g $extra --plain-prompt \
    --budgets 65536 --max-tokens 16384 --answer-depth 4 --questions results/ouro-controller/data/$1.json \
    --part $2 $3 --samples $4 --memory 230 --save-depths --out $O/$g/$1)
  echo "$(date '+%F %T') $g $1-$2 as $id"
done; done
