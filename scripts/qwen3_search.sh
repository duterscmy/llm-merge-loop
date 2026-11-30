#!/usr/bin/env bash
# Unattended search for a merge + loop configuration with the smallest PPL loss:
#   1. build CoMe merge variants (36 -> 33), 2. training-free search over merges and
#   per-pass gates on WikiText-2 validation, 3. distil the baseline CoMe merge and the
#   best candidate with gate / step-embedding / LoRA, 4. write results/<tag>/REPORT.md.
# Every stage tolerates failures of individual items.
# Usage: qwen3_search.sh [smoke|selectors [N]|controls <tag>|lr <tag>|long <tag>]. "selectors" skips the CoMe
# variants and instead searches merges built on layer pairs chosen by BI / XMerge / greedy-loss
# selectors, removing N layers (default 3; N != 3 gets its own tag). "controls <tag>" reuses a
# finished search and only adds the missing distillation runs.
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root:$root/third_party/CoMe${PYTHONPATH:+:$PYTHONPATH}"
base="$root/models/Qwen3-8B-Base"
packed="$root/results/qwen3-come-pilot/packed"
baseline_dir="$root/checkpoints/qwen3-come-33"
if [[ "${1:-}" == smoke ]]; then
    tag=qwen3-search-smoke; steps=20; eval_every=10; limit=(--max-samples 2 --refine-top 1); variants=(); nsamples=8
elif [[ "${1:-}" == selectors ]]; then
    remove="${2:-3}"; tag=qwen3-search-selectors; [[ "$remove" == 3 ]] || tag="$tag-r$remove"
    steps=2000; eval_every=200; limit=(); variants=(); nsamples=256
    # Deeper cuts have more merged layers to tune, so search fewer constructions.
    [[ "$remove" == 3 ]] || limit=(--construct first second --refine-top 4)
elif [[ "${1:-}" == controls || "${1:-}" == lr || "${1:-}" == long ]]; then
    tag="$2"; steps=2000; eval_every=200; limit=(); variants=(); nsamples=256
else
    tag=qwen3-search; steps=2000; eval_every=200; limit=(); nsamples=256
    variants=("bi-c4|concat_merge|--calibration-dataset c4 --skip-method bi"
              "sleb-wiki|concat_merge|--calibration-dataset wiki2 --skip-method sleb"
              "bi-wiki-minmax0.7|concat_merge|--calibration-dataset wiki2 --skip-method bi --min-max 0.7"
              "bi-wiki-psu2|concat_merge|--calibration-dataset wiki2 --skip-method bi --psu 2"
              "posterior-bi-wiki|concat_merge_P|--calibration-dataset wiki2 --skip-method bi --granularity 20")
fi
work="$root/checkpoints/$tag"
results="$root/results/$tag"
mkdir -p "$work" "$results"
failed=0

echo "##### stage 1: CoMe merge variants"
candidates=("come-bi-wiki=$baseline_dir")
if [[ "${1:-}" == selectors ]]; then
    candidates=()
    python -m experiments.select_pairs --model "$base" --output "$results/pairs.json" --remove "$remove" \
        && limit+=(--pair-sets-file "$results/pairs.json") || { echo "SELECT FAILED"; failed=1; }
fi
for spec in "${variants[@]}"; do
    IFS='|' read -r name method flags <<< "$spec"
    dir="$work/come-$name"
    if ! ls "$dir"/*_info.json >/dev/null 2>&1; then
        mkdir -p "$dir"
        # shellcheck disable=SC2086
        (cd "$root/third_party/CoMe" && timeout 3h python -u main.py --method "$method" --model-name "$base" \
            --target-layers 33 --save-path "$dir" --nsamples "$nsamples" --merge-item 2 --wo-repeat \
            --seed 10 $flags) || { echo "VARIANT FAILED: $name"; failed=1; continue; }
    fi
    candidates+=("come-$name=$dir")
done

echo "##### stage 2: training-free search"
[[ "${1:-}" == controls || "${1:-}" == lr || "${1:-}" == long ]] || python -m experiments.search_merge_loop --base-model "$base" --candidates "${candidates[@]}" \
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
        --warmup-steps $((steps / 20)) --learning-rate 5e-6 --endpoint-weight 0.1 --log-every 50 \
        --eval-every-steps "$eval_every" --patience 3 --min-relative-improvement 0.001 \
        --max-runtime-seconds 6300 --skip-export --resume never "$@" \
        && cp "$run/run_summary.json" "$results/$label-summary.json" \
        && python -m experiments.eval_come_loop_ppl --base-model "$base" --merged-model "$model" \
            --merge-info "$info" --datasets wiki2 --variants "$variant" \
            --trainer-state "$run/state/best.pt" --output "$results/$label-ppl.json" \
        || { echo "DISTILL FAILED: $label"; failed=1; }
    rm -rf "$run/state"  # trainer states are large; the PPL and curves are kept in results
}
distill_all() {  # distill_all <prefix> <model> <info> <best gates...>
    local prefix="$1" model="$2" info="$3"; shift 3
    distill "$prefix.merge" "$model" "$info" merged --no-loop
    # No-loop controls with the same kind of extra trainables as the gated loops. Rank 128 on
    # one pass matches the parameter count of rank 64 on two passes.
    distill "$prefix.merge-gate" "$model" "$info" merged --no-loop --loop-gate-init 1
    distill "$prefix.merge-lora128" "$model" "$info" merged --no-loop --loop-gate-init 1 \
        --loop-lora-rank 128 --loop-lora-init zero
    distill "$prefix.loop" "$model" "$info" merge_aware
    distill "$prefix.gate10" "$model" "$info" merge_aware --loop-gate-init 1 0
    distill "$prefix.gate" "$model" "$info" merge_aware --loop-gate-init "$@"
    distill "$prefix.gate-step" "$model" "$info" merge_aware --loop-gate-init "$@" --loop-step-embedding
    distill "$prefix.gate-lora64" "$model" "$info" merge_aware --loop-gate-init "$@" \
        --loop-lora-rank 64 --loop-lora-init zero
}
read_json() { python -c 'import json,sys; v=json.load(open(sys.argv[1]))
for k in sys.argv[2:]: v=v[k]
print(" ".join(map(str,v)) if isinstance(v,list) else v)' "$@"; }
baseline_gates=$(python -c 'import json,sys; v=json.load(open(sys.argv[1]))["come-bi-wiki"]["val"]["best_loop"]["gates"]
print(" ".join(str(g) for pair in v for g in pair))' "$results/search.json") || baseline_gates="0.4 0.4"
if [[ "${1:-}" == long ]]; then
    # 5x the token budget at the learning rate the sweep preferred: does looping pay off
    # once the merged layers have time to adapt?
    packed="$root/results/qwen3-search/packed-10k"; steps=10000; eval_every=500
    [[ -s "$packed/c4.pt" ]] || python -m experiments.prepare_qwen3_recovery --model "$base" \
        --output "$packed" --steps "$steps" || { echo "PREPARE FAILED"; exit 1; }
    model="$(read_json "$results/best.json" model)"; info="$(read_json "$results/best.json" info)"
    gates="$(read_json "$results/best.json" gates)"; lr=5e-5
    distill "best.merge.long" "$model" "$info" merged --no-loop --learning-rate "$lr"
    # shellcheck disable=SC2086
    distill "best.gate.long" "$model" "$info" merge_aware --loop-gate-init $gates --learning-rate "$lr"
    distill "best.merge-lora128.long" "$model" "$info" merged --no-loop --loop-gate-init 1 \
        --loop-lora-rank 128 --loop-lora-init zero --learning-rate "$lr"
    # shellcheck disable=SC2086
    distill "best.gate-lora64.long" "$model" "$info" merge_aware --loop-gate-init $gates \
        --loop-lora-rank 64 --loop-lora-init zero --learning-rate "$lr"
    python -m experiments.report_search --results "$results" || failed=1
    echo "##### done failed=$failed"; exit "$failed"
fi
if [[ "${1:-}" == lr ]]; then
    # Learning-rate sweep on the best candidate: is the LoRA gain just a larger step size?
    model="$(read_json "$results/best.json" model)"; info="$(read_json "$results/best.json" info)"
    gates="$(read_json "$results/best.json" gates)"
    for lr in 2e-5 5e-5 1e-4; do
        distill "best.merge.lr$lr" "$model" "$info" merged --no-loop --learning-rate "$lr"
        # shellcheck disable=SC2086
        distill "best.gate.lr$lr" "$model" "$info" merge_aware --loop-gate-init $gates --learning-rate "$lr"
    done
    distill "best.merge-lora128.lr1e-4" "$model" "$info" merged --no-loop --loop-gate-init 1 \
        --loop-lora-rank 128 --loop-lora-init zero --learning-rate 1e-4
    # shellcheck disable=SC2086
    distill "best.gate-lora64.lr1e-4" "$model" "$info" merge_aware --loop-gate-init $gates \
        --loop-lora-rank 64 --loop-lora-init zero --learning-rate 1e-4
    python -m experiments.report_search --results "$results" || failed=1
    echo "##### done failed=$failed"; exit "$failed"
fi
# shellcheck disable=SC2086
[[ "${1:-}" == selectors || ! -s "$results/baseline.loop-ppl.json" && "${1:-}" == controls ]] || distill_all baseline "$(ls -d "$baseline_dir"/*/)" "$(ls "$baseline_dir"/*_info.json)" $baseline_gates
if [[ -s "$results/best.json" && "$(read_json "$results/best.json" name)" != come-bi-wiki ]]; then
    # shellcheck disable=SC2046
    distill_all best "$(read_json "$results/best.json" model)" "$(read_json "$results/best.json" info)" \
        $(read_json "$results/best.json" gates)
fi

echo "##### stage 4: report and cleanup"
python -m experiments.report_search --results "$results" || { echo "REPORT FAILED"; failed=1; }
keep="$(read_json "$results/best.json" model 2>/dev/null)"
for dir in "$work"/come-*; do
    [[ -d "$dir" && "$keep" != "$dir"/* ]] && rm -rf "$dir"
done
echo "##### done failed=$failed"
# The smoke run gates the full run through a Slurm dependency.
exit "$failed"
