#!/bin/bash
# Watch airr-mi355x (p130); once it has >= MIN_NODES idle/mixed nodes, move every Ouro job still PENDING on mi355x
# (p129) there: hold them (so none starts meanwhile), re-run the submission scripts listed in $W/registry.txt with a
# stand-in sbatch that submits only those job names (to p130 / airr-mi355x) and answers the id of the existing job for
# the rest (keeps afterok chains), then cancel the held originals. The E6 watcher is restarted on p130 if its training
# has not started. Run on the login node with nohup; one switch, then it exits.
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; W=$P/ouro/switch; MIN_NODES=${MIN_NODES:-2}
cd /home/rc-cao1/caomingyu/llm-merge-loop
mkdir -p $W/bin
REAL=$(command -v sbatch)
while true; do
  n=$(sinfo -h -p airr-mi355x -t idle,mixed -o %D | awk '{s+=$1} END{print s+0}')
  [ "$n" -ge "$MIN_NODES" ] && break
  sleep 600
done
echo "$(date '+%F %T') airr-mi355x has $n usable nodes; switching"
squeue -u $USER -h -p mi355x -t PENDING -o "%i %j" | grep " ouro-" > $W/moving.txt
cut -d' ' -f2 $W/moving.txt | sort -u > $W/names.txt
[ -s $W/moving.txt ] || { echo "nothing pending on mi355x"; exit 0; }
scontrol hold $(cut -d' ' -f1 $W/moving.txt | tr '\n' ' ')
cat > $W/bin/sbatch <<SB
#!/bin/bash
name=""; prev=""
for a in "\$@"; do [ "\$prev" = "-J" ] && name=\$a; prev=\$a; done
if grep -qx -- "\$name" $W/names.txt; then
  env -u SBATCH_ACCOUNT -u SBATCH_PARTITION $REAL -A airr-p130-zenith-gpu -p airr-mi355x "\$@"
else
  sacct -n -X -P --name="\$name" -S now-14days --format=JobID | grep -v '\.' | tail -1
fi
SB
chmod +x $W/bin/sbatch
while read -r line; do
  [ -z "$line" ] && continue
  echo "$(date '+%F %T') re-running: $line"
  PATH=$W/bin:$PATH bash -c "$line"
done < $W/registry.txt
# E6: restart its watcher on p130 if the training job is still pending
if grep -q " ouro-rl-lenpen$" $W/moving.txt; then
  pkill -f ouro_rl4096_e6_lenpen.sh
  nohup env SBATCH_ACCOUNT=airr-p130-zenith-gpu SBATCH_PARTITION=airr-mi355x bash scripts/slurm/ouro_rl4096_e6_lenpen.sh \
    >> $P/ouro/rl-4096/lenpen/watch.log 2>&1 &
  echo "$(date '+%F %T') E6 watcher restarted on p130"
fi
scancel $(cut -d' ' -f1 $W/moving.txt | tr '\n' ' ')
echo "$(date '+%F %T') moved $(wc -l < $W/moving.txt) jobs; now:"
squeue -u $USER -h -o "%P %T" | sort | uniq -c
