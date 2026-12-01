#!/usr/bin/env bash
# Does the Qwen3 finding (dropping a layer beats the CoMe merge; a gated loop adds nothing over
# the merged model once the learning rate is right) also hold on Llama-2-7B at 32 -> 29?
#   1. pack C4 with the Llama tokenizer, 2. CoMe 32 -> 29 (paper setting), 3. greedy-loss layer
#   selection, 4. training-free search over CoMe and keep-one-layer merges with gates,
#   5. distil CoMe and the best keep-one-layer model: merged, merged + trainable gate, gated loop
#   (plus the plain loop for CoMe), merged-layer learning rate 5e-5. WikiText-2 PPL only.
# Usage: llama2_check.sh [smoke]
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root:$root/third_party/CoMe${PYTHONPATH:+:$PYTHONPATH}"
base="$root/models/Llama-2-7b-hf"
[[ -f "$base/.download-complete" ]] || { echo "Llama-2 weights are not fully downloaded"; exit 1; }
tag=llama2-check; steps=2000; eval_every=200; limit=(); nsamples=256
[[ "${1:-}" == smoke ]] && { tag=llama2-check-smoke; steps=20; eval_every=10; limit=(--max-samples 2 --refine-top 1); nsamples=8; }
work="$root/checkpoints/$tag"; results="$root/results/$tag"; packed="$results/packed"
mkdir -p "$work" "$results"
failed=0

echo "##### stage 1: data and CoMe"
[[ -s "$packed/c4.pt" ]] || python -m experiments.prepare_qwen3_recovery --model "$base" \
    --output "$packed" --steps "$((steps < 100 ? 100 : steps))" || { echo "PREPARE FAILED"; exit 1; }
come="$work/come"
if ! ls "$come"/*_info.json >/dev/null 2>&1; then
    mkdir -p "$come"
    (cd "$root/third_party/CoMe" && python -u main.py --method concat_merge --model-name "$base" \
        --target-layers 29 --save-path "$come" --calibration-dataset wiki2 --skip-method bi \
        --nsamples "$nsamples" --merge-item 2 --wo-repeat --psu 1 --min-max 0.0 --seed 10) \
        || { echo "COME FAILED"; exit 1; }
fi

echo "##### stage 2: layer selection and training-free search"
[[ -s "$results/pairs-all.json" ]] || python -m experiments.select_pairs --model "$base" \
    --output "$results/pairs-all.json" || { echo "SELECT FAILED"; exit 1; }
# Only the greedy-loss pairs are searched, to keep the GPU time down.
python - "$results" <<'PY'
import json, sys
from pathlib import Path
results = Path(sys.argv[1])
data = json.loads((results / "pairs-all.json").read_text())
data["sets"] = {k: v for k, v in data["sets"].items() if k.startswith("greedy")}
(results / "pairs.json").write_text(json.dumps(data, indent=2) + "\n")
PY
python -m experiments.search_merge_loop --base-model "$base" --candidates "come=$come" \
    --construct first second --pair-sets-file "$results/pairs.json" \
    --output-dir "$results" --save-dir "$work" "${limit[@]}" || { echo "SEARCH FAILED"; failed=1; }

echo "##### stage 3: distillation"
distill() {  # distill <label> <model> <info> <variant> [trainer flags...]
    local label="$1" model="$2" info="$3" variant="$4"; shift 4
    local run="$work/distill/$label"
    [[ -s "$results/$label-ppl.json" ]] && return 0
    torchrun --standalone --nproc-per-node=1 -m experiments.distill_come_loop_long \
        --teacher-model "$base" --student-model "$model" --merge-info "$info" \
        --run-dir "$run" --train-blocks-file "$packed/c4.pt" --dev-blocks-file "$packed/dev.pt" \
        --max-steps "$steps" --sequence-length 256 --validation-blocks 64 \
        --warmup-steps $((steps / 20)) --learning-rate 5e-5 --endpoint-weight 0.1 --log-every 50 \
        --eval-every-steps "$eval_every" --patience 3 --min-relative-improvement 0.001 \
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
come_model="$(ls -d "$come"/*/)"; come_model="${come_model%/}"; come_info="$(ls "$come"/*_info.json)"
# Best keep-one-layer candidate on validation, rebuilt by the search under best-constructed
# only when it beats CoMe; otherwise there is nothing further to distil.
best_name="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$results/best.json")"
# shellcheck disable=SC2046
{
distill come.merge "$come_model" "$come_info" merged --no-loop
distill come.merge-gate "$come_model" "$come_info" merged --no-loop --loop-gate-init 1
distill come.loop "$come_model" "$come_info" merge_aware
distill come.gate "$come_model" "$come_info" merge_aware --loop-gate-init $(gates_of come)
if [[ "$best_name" != come ]]; then
    model="$work/best-constructed/model"; info="$work/best-constructed/merge_info.json"
    distill best.merge "$model" "$info" merged --no-loop
    distill best.merge-gate "$model" "$info" merged --no-loop --loop-gate-init 1
    distill best.gate "$model" "$info" merge_aware --loop-gate-init $(gates_of "$best_name")
fi
}
python -m experiments.report_search --results "$results" || failed=1
echo "##### done failed=$failed"
exit "$failed"
