#!/usr/bin/env bash
# Follow-ups to scripts/llama2_check.sh on Llama-2-7B 32 -> 29, all on C4 with 2,000 steps:
#   1. distil the greedy layer-dropped model (merged and gated loop) to compare with CoMe,
#   2. sweep the merged-layer learning rate on CoMe (merged and gated loop),
#   3. repeat merged vs gated loop three times with shuffled training blocks at the learning
#      rate the sweep prefers for the merged model (by dev PPL).
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root:$root/third_party/CoMe${PYTHONPATH:+:$PYTHONPATH}"
base="$root/models/Llama-2-7b-hf"
work="$root/checkpoints/llama2-check"; results="$root/results/llama2-check"; packed="$results/packed"
failed=0

distill() {  # distill <label> <model> <info> <variant> [trainer flags...]
    local label="$1" model="$2" info="$3" variant="$4"; shift 4
    local run="$work/distill/$label"
    [[ -s "$results/$label-ppl.json" ]] && return 0
    torchrun --standalone --nproc-per-node=1 -m experiments.distill_come_loop_long \
        --teacher-model "$base" --student-model "$model" --merge-info "$info" \
        --run-dir "$run" --train-blocks-file "$packed/c4.pt" --dev-blocks-file "$packed/dev.pt" \
        --max-steps 2000 --sequence-length 256 --validation-blocks 64 \
        --warmup-steps 100 --learning-rate 5e-5 --endpoint-weight 0.1 --log-every 50 \
        --eval-every-steps 200 --patience 3 --min-relative-improvement 0.001 \
        --max-runtime-seconds 6300 --skip-export --resume never "$@" \
        && cp "$run/run_summary.json" "$results/$label-summary.json" \
        && python -m experiments.eval_come_loop_ppl --base-model "$base" --merged-model "$model" \
            --merge-info "$info" --datasets wiki2 --variants "$variant" \
            --trainer-state "$run/state/best.pt" --output "$results/$label-ppl.json" \
        || { echo "DISTILL FAILED: $label"; failed=1; }
    rm -rf "$run/state"
}
gates_of() { python -c 'import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]["val"]["best_loop"]["gates"]
print(" ".join(str(g) for pair in v for g in pair))' "$results/search.json" "$1"; }

echo "##### 1: greedy layer dropping"
drop="$work/drop"
if [[ ! -s "$drop/merge_info.json" ]]; then
    python - "$base" "$results/search.json" "$drop" <<'PY' || { echo "CONSTRUCT FAILED"; failed=1; }
import json, sys
from pathlib import Path
from transformers import AutoTokenizer
from experiments.search_merge_loop import construct, load
base_path, search, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
entry = search["first@greedy-prev"]
base = load(base_path)
mapping, _ = construct(base, [tuple(p) for p in entry["pairs"]], entry["mode"])
base.save_pretrained(out / "model", safe_serialization=True, max_shard_size="5GB")
AutoTokenizer.from_pretrained(base_path).save_pretrained(out / "model")
(out / "merge_info.json").write_text(json.dumps({"merge_info": [mapping]}) + "\n")
PY
fi
# shellcheck disable=SC2046
if [[ -s "$drop/merge_info.json" ]]; then
    distill drop.merge "$drop/model" "$drop/merge_info.json" merged --no-loop
    distill drop.gate "$drop/model" "$drop/merge_info.json" merge_aware --loop-gate-init $(gates_of first@greedy-prev)
fi

echo "##### 2: learning-rate sweep on CoMe"
come="$work/come"; come_model="$(ls -d "$come"/*/)"; come_model="${come_model%/}"; come_info="$(ls "$come"/*_info.json)"
come_gates="$(gates_of come)"
for lr in 5e-6 1e-5 2e-5; do
    distill "come.merge.lr$lr" "$come_model" "$come_info" merged --no-loop --learning-rate "$lr"
    # shellcheck disable=SC2086
    distill "come.gate.lr$lr" "$come_model" "$come_info" merge_aware --loop-gate-init $come_gates --learning-rate "$lr"
done

echo "##### 3: repeats with shuffled blocks"
best_lr="$(python - "$results" <<'PY'
import json, sys
from pathlib import Path
results = Path(sys.argv[1])
dev = {"5e-5": json.loads((results / "come.merge-summary.json").read_text())["best"]["ppl"]}
for lr in ("5e-6", "1e-5", "2e-5"):
    path = results / f"come.merge.lr{lr}-summary.json"
    if path.exists():
        dev[lr] = json.loads(path.read_text())["best"]["ppl"]
print(min(dev, key=dev.get))
PY
)" || best_lr=5e-5
echo "BEST_LR=$best_lr"
for seed in 1 2 3; do
    distill "come.merge.lr$best_lr.seed$seed" "$come_model" "$come_info" merged --no-loop \
        --learning-rate "$best_lr" --shuffle-seed "$seed"
    # shellcheck disable=SC2086
    distill "come.gate.lr$best_lr.seed$seed" "$come_model" "$come_info" merge_aware \
        --loop-gate-init $come_gates --learning-rate "$best_lr" --shuffle-seed "$seed"
done
python -m experiments.report_search --results "$results" || failed=1
echo "##### done failed=$failed"
exit "$failed"
