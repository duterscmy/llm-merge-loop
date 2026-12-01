#!/usr/bin/env bash
# One-factor-at-a-time recovery experiments on greedy layer dropping (merged, no loop, merged-layer
# learning rate 5e-5, C4), at 36 -> 33 (r3) and 36 -> 27 (r9). Reference: results/qwen3-data r?.c4.
#   scope  : which layers are trained (neighbours of the kept layers, or every layer)
#   length : training sequence length 1024 instead of 256, at equal tokens and at equal steps
# Reports WikiText-2 PPL and the six commonsense tasks. Finished items are skipped.
# Usage: qwen3_recover.sh <scope|length>
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root/evaluate:$root${PYTHONPATH:+:$PYTHONPATH}"
base="$root/models/Qwen3-8B-Base"
work="$root/checkpoints/qwen3-recover"; results="$root/results/qwen3-recover"
mkdir -p "$work" "$results"
failed=0
tasks=(arc_easy arc_challenge hellaswag openbookqa piqa winogrande)

run() {  # run <label> <depth> <packed dir> <sequence length> <steps> <eval every> [trainer flags...]
    local label="$1" depth="$2" packed="$3" length="$4" steps="$5" every="$6"; shift 6
    local dir="$root/checkpoints/qwen3-search-selectors"; [[ "$depth" == r3 ]] || dir="$dir-$depth"
    local model="$dir/best-constructed/model" info="$dir/best-constructed/merge_info.json"
    local out="$work/$label"
    [[ -s "$results/$label-tasks.json" ]] && return 0
    if [[ ! -s "$results/$label-ppl.json" || ! -s "$out/state/best.pt" ]]; then
        rm -rf "$out"
        torchrun --standalone --nproc-per-node=1 -m experiments.distill_come_loop_long \
            --teacher-model "$base" --student-model "$model" --merge-info "$info" --no-loop \
            --run-dir "$out" --train-blocks-file "$packed/c4.pt" --dev-blocks-file "$packed/dev.pt" \
            --max-steps "$steps" --sequence-length "$length" --validation-blocks 64 \
            --warmup-steps $((steps / 20)) --learning-rate 5e-5 --endpoint-weight 0.1 --log-every 50 \
            --eval-every-steps "$every" --patience 3 --min-relative-improvement 0.001 \
            --max-runtime-seconds 9000 --skip-export --resume never "$@" \
            && cp "$out/run_summary.json" "$results/$label-summary.json" \
            && rm -f "$out/state/last.pt" \
            && python -m experiments.eval_come_loop_ppl --base-model "$base" --merged-model "$model" \
                --merge-info "$info" --datasets wiki2 --variants merged \
                --trainer-state "$out/state/best.pt" --output "$results/$label-ppl.json" \
            || { echo "DISTILL FAILED: $label"; failed=1; rm -rf "$out/state"; return 0; }
    fi
    python -m experiments.eval_come_loop_tasks --base-model "$base" --variant merged \
        --merged-model "$model" --merge-info "$info" --tasks "${tasks[@]}" --num-fewshot 0 \
        --batch-size 32 --trainer-state "$out/state/best.pt" \
        --output "$results/$label-tasks.json" > "$work/$label-tasks.log" 2>&1 \
        || { echo "EVAL FAILED: $label"; tail -20 "$work/$label-tasks.log"; failed=1; }
    rm -rf "$out/state"   # states of all-layer runs are tens of GB
}

p256="$root/results/qwen3-come-pilot/packed"
case "${1:?Use scope or length}" in
scope)
    for depth in r3 r9; do
        run "$depth.scope-neighbors" "$depth" "$p256" 256 2000 200 --train-scope neighbors
        # Every-layer runs write large checkpoints, so evaluate less often.
        run "$depth.scope-all" "$depth" "$p256" 256 2000 500 --train-scope all
        run "$depth.scope-all-lr1e-5" "$depth" "$p256" 256 2000 500 --train-scope all --learning-rate 1e-5
    done ;;
length)
    p1024="$results/packed-1024"
    [[ -s "$p1024/c4.pt" ]] || python -m experiments.prepare_qwen3_recovery --model "$base" \
        --output "$p1024" --steps 2000 --length 1024 || { echo "PREPARE FAILED"; exit 1; }
    for depth in r3 r9; do
        run "$depth.len1024-500steps" "$depth" "$p1024" 1024 500 50      # same tokens as 256 x 2000
        run "$depth.len1024-2000steps" "$depth" "$p1024" 1024 2000 200   # same steps, 4x tokens
    done ;;
*) echo "Unknown experiment $1"; exit 1 ;;
esac

python - "$results" <<'PY' || failed=1
import json, sys
from pathlib import Path
results = Path(sys.argv[1])
tasks = ["arc_easy", "arc_challenge", "hellaswag", "openbookqa", "piqa", "winogrande"]
lines = ["| 配置 | Wiki2 PPL | " + " | ".join(tasks) + " | 平均 | 最优步 | 停因 |", "|---|" + "---:|" * (len(tasks) + 3) + "---|"]
for path in sorted(results.glob("*-tasks.json")):
    label = path.name[:-len("-tasks.json")]
    h = json.loads(path.read_text())["harness"]["results"]
    ppl = next(iter(json.loads((results / f"{label}-ppl.json").read_text())["variants"].values()))["wiki2_ppl"]
    summary = json.loads((results / f"{label}-summary.json").read_text())
    s = [100 * (h[t]["acc"] if t == "winogrande" else h[t].get("acc_norm", h[t]["acc"])) for t in tasks]
    lines.append(f"| {label} | {ppl:.2f} | " + " | ".join(f"{x:.2f}" for x in s)
                 + f" | {sum(s)/len(s):.2f} | {summary['best']['step']} | {summary['stop_reason']} |")
(results / "REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "##### done failed=$failed"
exit "$failed"
