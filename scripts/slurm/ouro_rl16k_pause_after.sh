#!/bin/bash
# Stop run RUN once step STEP is saved with its optimizer (so it can resume): STOP file for the watcher, then scancel.
R=/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-16k; RUN=$1; STEP=$2
until [ -f $R/$RUN/step-$STEP/optimizer.pt ]; do sleep 120; done; sleep 180
touch $R/$RUN/STOP
for j in $(squeue -u $USER -h -n ouro-rl16k-$RUN -o %i); do scancel $j; echo "$(date '+%F %T') cancelled $j after step $STEP"; done
