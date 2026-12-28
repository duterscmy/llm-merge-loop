#!/bin/bash
# Jobs moved from Zenith to Arrhenius (2026-12-28). Prints one line per job: group, GPUs, est. hours (MI355X), after,
# command. Scheduler-agnostic: wrap each command in your own batch script. Run from the repo root.
#   MODELS: folder with the downloaded checkpoints  base/ (ByteDance/Ouro-1.4B-Thinking), fixed2-200/, softgate-175/,
#           fixed2-b3400-200/ (private HF repos pushed by hf_push_models.py)
#   OUT:    output root;  KV: GB of GPU memory for keys and values (Zenith used 230 of 288 GB for eval and 150 for
#           training; use ~60-70% of what is left after the weights, e.g. 50-60 on a 96 GB GPU)
# Environment: transformers 4.54.1, tokenizers 0.21.4 (the model's own code fails on newer transformers), torch with
# sdpa, math-verify / sympy as in the Zenith container. HF dynamic-depth decoding only (no vLLM needed).
: ${MODELS:?} ${OUT:?}; KV=${KV:-55}; KVT=${KVT:-40}
E="python -u -m experiments.ouro_depth_controller eval --answer-depth 4 --memory $KV"
Q=results/ouro-controller/data
line() { printf '%s\t%s\t%s\t%s\t%s\n' "$@"; }
test_pair() {  # group hours model gate quantile budget outname
  local grp=$1 hours=$2 model=$3 gate=$4 q=$5 budget=$6 name=$7 split n
  for spec in "competition 16" "broad 2"; do read split n <<< "$spec"
    line $grp 1 $hours - "$E --model $MODELS/$model --group $gate --quantile $q --budgets $budget --questions $Q/$split.json --samples $n --out $OUT/$name/$split/$gate"
  done
}
# A0: calibration. Re-run one setting that exists on Zenith, check accuracy agrees within the CI (other GPU numerics).
line A0 1 1.5 - "$E --model $MODELS/softgate-175 --group gate --quantile 0.2857 --budgets 4096 --questions $Q/broad.json --samples 2 --out $OUT/test/softgate-175-calib/broad/gate"
# E1: budget-matched fixed-2 RL
test_pair E1 1.5 fixed2-b3400-200 gate 0.2857 4096 test/fixed2-b3400-200-q0.2857
# E1b: threshold curve
for m in base fixed2-200 softgate-175; do for q in 0.1 0.4 0.5; do test_pair E1b 1.5 $m gate $q 4096 test/$m-q$q; done; done
test_pair E1b 1.5 softgate-175 gate 0.2 4096 test/softgate-175-q0.2
test_pair E1b 1.5 softgate-175 2 0.2857 4096 test/softgate-175
# E3: budget sweep
for b in 2048 8192; do h=$([ $b = 8192 ] && echo 2.5 || echo 0.5); for m in base fixed2-200 softgate-175; do
  test_pair E3 $h $m gate 0.2857 $b test-budgets/b$b/$m; done; done
# LAT: depth sequences, then batch-1 timing (all variants on the same GPU; report the GPU type)
line LAT1 1 0.2 - "$E --model $MODELS/base --group gate --quantile 0.2857 --budgets 4096 --questions results/ouro-paper/latency-questions-short.json --samples 1 --save-depths --out $OUT/latency/short"
line LAT1 1 0.3 - "$E --model $MODELS/base --group gate --quantile 0.2857 --budgets 16384 --questions results/ouro-paper/latency-questions-long.json --samples 1 --save-depths --out $OUT/latency/long"
line LAT2 1 0.3 LAT1 "python -u -m experiments.ouro_latency --model $MODELS/base --traces $OUT/latency/short/depths-gate-4096-0.jsonl --start 1200 --window 256 --count 5 --min-length 1456 --out $OUT/latency/timing-short.json"
line LAT2 1 0.2 LAT1 "python -u -m experiments.ouro_latency --model $MODELS/base --traces $OUT/latency/long/depths-gate-16384-0.jsonl --start 6600 --window 256 --count 2 --min-length 6856 --out $OUT/latency/timing-long.json"
# E6: length-penalty RL (4 GPUs; resumable with --start $OUT/lenpen/step-N --first-step N), dev at steps 100-200,
# then the best dev step on the full test with and without the gate
line E6-train 4 5 - "python -u -m torch.distributed.run --standalone --nproc-per-node 4 -m experiments.ouro_depth_rl train --model $MODELS/base --mode 2 --questions results/ouro-dapo/mixed-2048.json --budget 4096 --length-penalty 0.2 --steps 200 --save-every 25 --questions-per-gpu 8 --group 8 --memory $KVT --minutes 690 --out $OUT/lenpen"
for s in 100 125 150 175 200; do
  line E6-dev 1 0.4 E6-train "$E --model $OUT/lenpen/step-$s --group gate --quantile 0.2857 --budgets 4096 --questions results/ouro-dapo/dev.json --samples 4 --out $OUT/dev/lenpen-step-$s/gate"
done
line E6-pick 0 0 E6-dev "python -c \"import json,glob;a={s:sum(json.loads(l)['correct'] for f in glob.glob('$OUT/dev/lenpen-step-%d/gate/eval-*.jsonl'%s) for l in open(f))/1024 for s in (100,125,150,175,200)};print(max(a,key=a.get),a)\" > $OUT/lenpen/best.txt"
for g in gate 2; do for spec in "competition 16" "broad 2"; do read split n <<< "$spec"
  line E6-test 1 1.5 E6-pick "$E --model $OUT/lenpen/step-\$(cut -d' ' -f1 $OUT/lenpen/best.txt) --group $g --quantile 0.2857 --budgets 4096 --questions $Q/$split.json --samples $n --out $OUT/test/lenpen-best/$split/$g"
done; done
