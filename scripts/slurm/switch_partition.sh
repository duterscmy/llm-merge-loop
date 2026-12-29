#!/bin/bash
# Move every Ouro job still PENDING on partition FROM to TO (with account ACCT), once TO has >= MIN_NODES nodes whose
# state is exactly idle or mixed (maint/down/drain flags excluded) on two checks 10 minutes apart. MIN_NODES=0 moves at
# once. Jobs are held first (none starts meanwhile), the submission scripts in $W/registry.txt are re-run with a
# stand-in sbatch that submits only those job names (to TO) and answers the id of the existing job for the rest (keeps
# afterok chains), then the held originals are cancelled. The E6 watcher is restarted on TO if its training was moved.
#   switch_partition.sh FROM TO ACCT            e.g. switch_partition.sh mi355x airr-mi355x airr-p130-zenith-gpu
FROM=$1; TO=$2; ACCT=$3
P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1; W=$P/ouro/switch; MIN_NODES=${MIN_NODES:-2}
cd /home/rc-cao1/caomingyu/llm-merge-loop
mkdir -p $W/bin
REAL=/usr/local/software/slurm/current-rhel9/bin/sbatch
usable() { sinfo -h -p $TO -N -o "%N %T" | sort -u | awk '$2=="idle" || $2=="mixed"' | wc -l; }
if [ "$MIN_NODES" -gt 0 ]; then
  while true; do
    if [ "$(usable)" -ge "$MIN_NODES" ]; then sleep 600; [ "$(usable)" -ge "$MIN_NODES" ] && break; fi
    sleep 600
  done
fi
echo "$(date '+%F %T') $TO has $(usable) idle/mixed nodes; moving pending jobs from $FROM"
squeue -u $USER -h -p $FROM -t PENDING -o "%i %j" | grep " ouro-" > $W/moving.txt
[ -s $W/moving.txt ] || { echo "nothing pending on $FROM"; exit 0; }
cut -d' ' -f2 $W/moving.txt | sort -u > $W/names.txt
scontrol hold $(cut -d' ' -f1 $W/moving.txt | tr '\n' ' ')
cat > $W/bin/sbatch <<SB
#!/bin/bash
name=""; prev=""
for a in "\$@"; do [ "\$prev" = "-J" ] && name=\$a; prev=\$a; done
if grep -qx -- "\$name" $W/names.txt; then
  env -u SBATCH_ACCOUNT -u SBATCH_PARTITION $REAL -A $ACCT -p $TO "\$@"
else
  squeue -u $USER -h -n "\$name" -o %i | head -1 | grep . || sacct -n -X -P --name="\$name" -S now-14days --format=JobID | grep -v '\.' | tail -1
fi
SB
chmod +x $W/bin/sbatch
while read -r line; do
  [ -z "$line" ] && continue
  echo "$(date '+%F %T') re-running: $line"
  PATH=$W/bin:$PATH bash -c "$line"
done < $W/registry.txt
if grep -q " ouro-rl-lenpen$" $W/moving.txt; then
  pkill -f ouro_rl4096_e6_lenpen.sh
  nohup env SBATCH_ACCOUNT=$ACCT SBATCH_PARTITION=$TO bash scripts/slurm/ouro_rl4096_e6_lenpen.sh \
    >> $P/ouro/rl-4096/lenpen/watch.log 2>&1 &
  echo "$(date '+%F %T') E6 watcher restarted on $TO"
fi
scancel $(cut -d' ' -f1 $W/moving.txt | tr '\n' ' ')
echo "$(date '+%F %T') moved $(wc -l < $W/moving.txt) jobs; now:"
squeue -u $USER -h -o "%P %T" | sort | uniq -c
