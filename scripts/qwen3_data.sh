#!/usr/bin/env bash
# Which distillation data recovers a greedy layer-dropped model best: C4, C4 with one block in
# five replaced by Nemotron Wiki-Rewrite ("mixed"), or Wiki-Rewrite only? Merged (no loop),
# merged-layer learning rate 5e-5, at 36 -> 33 and 36 -> 27. Reports WikiText-2 PPL and the six
# commonsense tasks, since Wiki-Rewrite shares its domain with the PPL test set.
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root/evaluate:$root${PYTHONPATH:+:$PYTHONPATH}"
base="$root/models/Qwen3-8B-Base"
packed="$root/results/qwen3-come-pilot/packed"
work="$root/checkpoints/qwen3-data"; results="$root/results/qwen3-data"
mkdir -p "$work" "$results"
failed=0
tasks=(arc_easy arc_challenge hellaswag openbookqa piqa winogrande)
evaluate() {  # evaluate <label> <model> <info> [flags...]
    local label="$1" model="$2" info="$3"; shift 3
    [[ -s "$results/$label-tasks.json" ]] && return 0
    python -m experiments.eval_come_loop_tasks --base-model "$base" --variant merged \
        --merged-model "$model" --merge-info "$info" --tasks "${tasks[@]}" --num-fewshot 0 \
        --batch-size 32 --output "$results/$label-tasks.json" "$@" > "$work/$label-tasks.log" 2>&1 \
        || { echo "EVAL FAILED: $label"; tail -20 "$work/$label-tasks.log"; failed=1; }
}
for depth in r3 r9; do
    dir="$root/checkpoints/qwen3-search-selectors"; [[ "$depth" == r3 ]] || dir="$dir-$depth"
    model="$dir/best-constructed/model"; info="$dir/best-constructed/merge_info.json"
    evaluate "$depth.undistilled" "$model" "$info"
    [[ -s "$results/$depth.undistilled-ppl.json" ]] || python -m experiments.eval_come_loop_ppl \
        --base-model "$base" --merged-model "$model" --merge-info "$info" --datasets wiki2 \
        --variants merged --output "$results/$depth.undistilled-ppl.json" || failed=1
    for data in c4 mixed wiki; do
        label="$depth.$data"; run="$work/$label"
        if [[ ! -s "$results/$label-ppl.json" ]]; then
            rm -rf "$run"
            torchrun --standalone --nproc-per-node=1 -m experiments.distill_come_loop_long \
                --teacher-model "$base" --student-model "$model" --merge-info "$info" --no-loop \
                --run-dir "$run" --train-blocks-file "$packed/$data.pt" --dev-blocks-file "$packed/dev.pt" \
                --max-steps 2000 --sequence-length 256 --validation-blocks 64 --warmup-steps 100 \
                --learning-rate 5e-5 --endpoint-weight 0.1 --log-every 50 --eval-every-steps 200 \
                --patience 3 --min-relative-improvement 0.001 --max-runtime-seconds 6300 \
                --skip-export --resume never \
                && cp "$run/run_summary.json" "$results/$label-summary.json" \
                && rm -f "$run/state/last.pt" \
                && python -m experiments.eval_come_loop_ppl --base-model "$base" --merged-model "$model" \
                    --merge-info "$info" --datasets wiki2 --variants merged \
                    --trainer-state "$run/state/best.pt" --output "$results/$label-ppl.json" \
                || { echo "DISTILL FAILED: $label"; failed=1; continue; }
        fi
        [[ -s "$run/state/best.pt" ]] && evaluate "$label" "$model" "$info" --trainer-state "$run/state/best.pt"
        [[ -s "$results/$label-tasks.json" ]] && rm -rf "$run/state"
    done
done
python - "$results" <<'PY' || failed=1
import json, sys
from pathlib import Path
results = Path(sys.argv[1])
tasks = ["arc_easy", "arc_challenge", "hellaswag", "openbookqa", "piqa", "winogrande"]
lines = ["| 配置 | Wiki2 PPL | " + " | ".join(tasks) + " | 平均 |", "|---|" + "---:|" * (len(tasks) + 2)]
for depth in ("r3", "r9"):
    for data in ("undistilled", "c4", "mixed", "wiki"):
        label = f"{depth}.{data}"
        try:
            ppl = next(iter(json.loads((results / f"{label}-ppl.json").read_text())["variants"].values()))["wiki2_ppl"]
            h = json.loads((results / f"{label}-tasks.json").read_text())["harness"]["results"]
        except FileNotFoundError:
            lines.append(f"| {label} | missing |"); continue
        s = [100 * (h[t]["acc"] if t == "winogrande" else h[t].get("acc_norm", h[t]["acc"])) for t in tasks]
        lines.append(f"| {label} | {ppl:.2f} | " + " | ".join(f"{x:.2f}" for x in s) + f" | {sum(s)/len(s):.2f} |")
(results / "REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "##### done failed=$failed"
exit "$failed"
