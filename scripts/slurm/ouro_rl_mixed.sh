#!/bin/bash
# R-11: mixed-budget softgate RL on Ouro-1.4B (user 2026-12-30). Same as the 4096 softgate run (mixed-2048 questions,
# tau 0.25, q 0.2857, 200 steps, 8 questions x 8 traces per GPU, 4 GPUs, from the original model), but every question
# gets one of the budgets 2048 / 4096 / 8192 (cycled), stated in the prompt. Motivation (R-4): the 4096-trained
# softgate leads at 4096 (+6.9 over original + gate) but the lead shrinks at 8192 (+2.3) and turns negative at 16k (-2.8).
# Dev (256 x 4, gate) at steps 100-200 and all three budgets; best step = highest mean dev accuracy over the budgets;
# then the full test at 2048 / 4096 / 8192 with the gate. ~110 (training) + ~12 (dev) + ~12 (test) GPU hours.
# Run on the login node with nohup: it submits training (resubmitting from the newest save, with one standby job queued
# while a leg runs, scripts/slurm/ouro_rl_mixed_standby.sbatch), dev evals as soon as each save from step 100 exists,
# then the test once training and dev are done. Restart-safe (adopts queued jobs; dev submissions are marked).
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; R=$P/ouro/rl-mixed/softgate; D=$P/ouro/rl-mixed/dev; T=$P/ouro/rl-mixed/test
BUDGETS="2048 4096 8192"
STEPS=${MIX_STEPS:-200}  # 01-02: user extended to 300 (MIX_STEPS=300); dev every 25 steps from 100; uniform rule: early stop after 200 once
# the two newest mean-dev results both fail to beat the earlier best; best over 100-STEPS; test skips a tested step
export MIX_STEPS=$STEPS
cd /home/rc-cao1/caomingyu/llm-merge-loop
mkdir -p $R $D $T
TRAIN=(--mode softgate --tau 0.25 --questions results/ouro-dapo/mixed-2048.json --train-budgets $BUDGETS --steps $STEPS
       --save-every 25 --questions-per-gpu 8 --group 8 --memory 150 --minutes 690 --out $R)
submit() {
  OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-mixed \
    --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/zenith_ouro.sbatch train "${TRAIN[@]}" "$@"
}
standby() {  # a queued copy that resumes from the newest save if it starts after the running leg ended (else exits)
  OURO_ENV=hf OURO_GPUS=4 OURO_MODULE=experiments.ouro_depth_rl sbatch --parsable -J ouro-rl-mixed-sb "$@" \
    --gres=gpu:4 -c 64 --mem=1125G -t 12:00:00 scripts/slurm/ouro_rl_mixed_standby.sbatch "${TRAIN[@]}"
}
devids=()
dev() {  # dev eval (256 x 4, gate) of every save from step 100 on at all budgets, as soon as its weights exist
  for s in $(seq 100 25 $STEPS); do for b in $BUDGETS; do
    [ -f $R/step-$s/model.safetensors ] || continue
    [ -e $D/step-$s/b$b/submitted ] && continue
    [ -n "$(ls $D/step-$s/b$b/gate/eval-*.jsonl 2>/dev/null)" ] && continue
    mkdir -p $D/step-$s/b$b
    id=$(OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$s sbatch --parsable \
      -J ouro-dev-mixed-$s-b$b -t 04:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
      --budgets $b --answer-depth 4 --questions results/ouro-dapo/dev.json --samples 4 --memory 230 \
      --out $D/step-$s/b$b/gate) && echo $id > $D/step-$s/b$b/submitted && devids+=($id)
    echo "$(date '+%F %T') dev step $s budget $b: $id"
  done; done
}
devacc() {  # mean dev accuracy over the budgets per step; "best" prints the best step, "stop" the early-stop verdict
  python3 - "$D" "$1" $BUDGETS <<'PY'
import json, sys, glob
d, mode, budgets = sys.argv[1], sys.argv[2], sys.argv[3:]
acc = {}
for s in range(100, 301, 25):
    per = []
    for b in budgets:
        rows = [json.loads(l) for f in glob.glob(f"{d}/step-{s}/b{b}/gate/eval-*.jsonl") for l in open(f)]
        if len(rows) == 1024:
            per.append(sum(r["correct"] for r in rows) / len(rows))
    if len(per) == len(budgets):
        acc[s] = sum(per) / len(per)
if mode == "best":
    print(max(acc, key=acc.get)); print(acc, file=sys.stderr)
else:  # uniform rule: early stop once the two newest steps after 200 both fail to beat the best before them
    st = sorted(acc); late = [x for x in st if x > 200]
    stop = len(late) >= 2 and max(acc[late[-1]], acc[late[-2]]) <= max(acc[x] for x in st if x < late[-2])
    print("stop" if stop else "go")
PY
}
running() { squeue -h -j "$1" -o %T 2>/dev/null | grep -qE "RUNNING|COMPLETING"; }
queued() { squeue -h -j "$1" 2>/dev/null | grep -q .; }
# Restart-safe: adopt a training job that is already queued or running
job=$(until out=$(squeue -h -u $USER -n ouro-rl-mixed -o %i); do sleep 30; done; echo "$out" | head -1)  # retry: slurm is slow
sb=$(until out=$(squeue -h -u $USER -n ouro-rl-mixed-sb -o %i); do sleep 30; done; echo "$out" | head -1)
latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
if [ -z "$job" ] && [ ! -f $R/step-$STEPS/model.safetensors ] && [ ! -e $R/early-stopped ]; then
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then job=$(submit --start $R/step-$latest --first-step $latest)
  else job=$(submit); fi
  echo "$(date '+%F %T') training $job (from ${latest:-scratch})"
else echo "$(date '+%F %T') adopted training $job, standby ${sb:-none}"; fi
tries=0
while [ ! -f $R/step-$STEPS/model.safetensors ] && [ ! -e $R/early-stopped ]; do
  sleep 120
  dev
  if [ "$(devacc stop)" = stop ]; then
    scancel $job $sb 2>/dev/null; sb=; touch $R/early-stopped
    echo "$(date '+%F %T') early stop (two newest dev means below the earlier best); training $job cancelled"; break
  fi
  # keep one standby queued while the current leg runs (rate-limited: a standby that started too early exited)
  if running "$job" && { [ -z "$sb" ] || ! queued "$sb"; }; then
    sb=$(standby --begin=now+10minutes); echo "$(date '+%F %T') standby $sb queued"
  fi
  queued "$job" && continue
  [ -f $R/step-$STEPS/model.safetensors ] && break
  # the leg ended: a standby that is running took over; one still pending becomes the next leg's queue slot
  if [ -n "$sb" ] && queued "$sb"; then
    sleep 60
    if running "$sb" || queued "$sb"; then job=$sb; sb=; echo "$(date '+%F %T') standby $job is the next leg"; continue; fi
  fi
  latest=$(ls -d $R/step-* 2>/dev/null | sed 's/.*step-//' | sort -n | tail -1)
  [ $tries -ge 6 ] && { echo "$(date '+%F %T') giving up at step ${latest:-none}"; exit 1; }
  tries=$((tries + 1))
  if [ -n "$latest" ] && [ -f $R/step-$latest/optimizer.pt ]; then job=$(submit --start $R/step-$latest --first-step $latest)
  else job=$(submit); fi
  echo "$(date '+%F %T') resubmitted from ${latest:-scratch} as $job"
done
[ -n "$sb" ] && scancel $sb 2>/dev/null
dev
ids=($(cat $D/step-*/b*/submitted 2>/dev/null))
echo "$(date '+%F %T') training done; waiting for dev ${ids[*]}"
[ ${#ids[@]} -gt 0 ] && while squeue -h -j $(IFS=,; echo "${ids[*]}") 2>/dev/null | grep -q .; do sleep 300; done
best=$(devacc best)
echo "$(date '+%F %T') best dev step $best"
[ -d $T/step-$best ] && { echo "$(date '+%F %T') step $best already tested"; exit 0; }
for b in $BUDGETS; do for spec in "competition 16" "broad 2"; do set -- $spec
  OURO_GPUS=1 OURO_ENV=hf OURO_MODULE=experiments.ouro_depth_controller OURO_MODEL=$R/step-$best sbatch --parsable \
    -J ouro-test-mixed-$best-b$b-$1 -t 08:00:00 scripts/slurm/zenith_ouro.sbatch eval --group gate --quantile 0.2857 \
    --budgets $b --answer-depth 4 --questions results/ouro-controller/data/$1.json --samples $2 --memory 230 \
    --out $T/step-$best/b$b/$1/gate
done; done
echo "$(date '+%F %T') test submitted"
