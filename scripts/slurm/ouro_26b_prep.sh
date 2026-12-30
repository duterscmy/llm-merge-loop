#!/bin/bash
# R-8 preparation chain (user 2026-12-30: submit the stages that do not depend on the training recipe; training waits
# for R-11). Submits select + calib, then: pick (CPU) once select is done; writes the calibrated quantile (0.358 extra
# loops per token, the 1.4B rule) to $O/gate-q.txt once calib is done; then the check stage. Run with nohup.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; O=$P/ouro/26b; L=$P/logs
cd /home/rc-cao1/caomingyu/llm-merge-loop
mkdir -p $O
sel=$(bash scripts/slurm/ouro_26b_main.sh select | paste -sd,)
cal=$(bash scripts/slurm/ouro_26b_main.sh calib)
for j in ${sel//,/ } $cal; do scontrol update jobid=$j nice=15; done  # behind the 16k step-75 test and R-4
echo "$(date '+%F %T') select $sel calib $cal"
while squeue -h -j $sel,$cal 2>/dev/null | grep -q .; do
  if [ ! -f $O/gate-q.txt ] && ! squeue -h -j $cal 2>/dev/null | grep -q .; then
    q=$(grep -h "0.358 extra loops per token at quantile" $L/*-$cal.out 2>/dev/null | awk '{print $NF}' | tail -1)
    [ -n "$q" ] && printf "%.4f\n" $q > $O/gate-q.txt && echo "$(date '+%F %T') gate q $(cat $O/gate-q.txt)"
  fi
  sleep 300
done
if [ ! -f $O/gate-q.txt ]; then
  q=$(grep -h "0.358 extra loops per token at quantile" $L/*-$cal.out 2>/dev/null | awk '{print $NF}' | tail -1)
  [ -n "$q" ] && printf "%.4f\n" $q > $O/gate-q.txt && echo "$(date '+%F %T') gate q $(cat $O/gate-q.txt)"
fi
for i in 0 1 2 3 4 5 6 7; do
  [ -n "$(ls $O/dapo-select/part-$i 2>/dev/null)" ] || { echo "$(date '+%F %T') select part $i missing; stop"; exit 1; }
done
bash scripts/slurm/ouro_26b_main.sh pick && echo "$(date '+%F %T') pick done: $(ls results/ouro-dapo-26b)"
[ -f $O/gate-q.txt ] || { echo "$(date '+%F %T') no gate q; stop before check"; exit 1; }
echo "$(date '+%F %T') check $(bash scripts/slurm/ouro_26b_main.sh check | paste -sd,)"
