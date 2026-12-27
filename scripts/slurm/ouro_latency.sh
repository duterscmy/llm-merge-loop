#!/bin/bash
# Batch-1 timing of exit-gate decoding with KV completion (experiments/ouro_latency.py), original model, q = 0.2857.
# 1) record depth sequences: 40 test questions at budget 4096 (also used to check the random-order estimate of W) and
#    5 questions whose budget-16384 trace reaches the budget (~7.2k tokens); same noise keys as the full test runs;
# 2) replay windows of 256 tokens after 1,200 (short) and 6,600 (long) tokens: gate, gate without the readout, fixed
#    2/3/4, 3 repeats each. Estimated ~0.95 GPU hours in all (submit only after the user agreed).
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; O=$P/ouro/latency
cd /home/rc-cao1/caomingyu/llm-merge-loop
a=$(env OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable -J ouro-lat-depths-short -t 01:00:00 \
  scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 --budgets 4096 --answer-depth 4 \
  --questions results/ouro-paper/latency-questions-short.json --samples 1 --save-depths --out $O/short)
b=$(env OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller sbatch --parsable -J ouro-lat-depths-long -t 01:00:00 \
  scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 --budgets 16384 --answer-depth 4 \
  --questions results/ouro-paper/latency-questions-long.json --samples 1 --save-depths --out $O/long)
c=$(env OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_latency sbatch --parsable -J ouro-lat-time-short -t 01:00:00 \
  --dependency=afterok:$a scripts/slurm/zenith_ouro.sbatch --traces $O/short/depths-gate-4096-0.jsonl \
  --start 1200 --window 256 --count 5 --min-length 1456 --out results/ouro-paper/latency-timing-short.json)
d=$(env OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_latency sbatch --parsable -J ouro-lat-time-long -t 01:00:00 \
  --dependency=afterok:$b scripts/slurm/zenith_ouro.sbatch --traces $O/long/depths-gate-16384-0.jsonl \
  --start 6600 --window 256 --count 2 --min-length 6856 --out results/ouro-paper/latency-timing-long.json)
echo "depths $a $b, timing $c $d"
