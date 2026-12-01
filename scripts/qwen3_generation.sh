#!/usr/bin/env bash
# GSM8K (8-shot) and HumanEval (pass@1), greedy decoding, for Dense and greedy layer dropping
# 36 -> 33: undistilled, distilled on C4, distilled on Wiki-Rewrite (merged-layer lr 5e-5).
# "loop" adds the gated-loop models and the CoMe merge (states from scripts/qwen3_commonsense.sh).
# Usage: qwen3_generation.sh [smoke|loop|loop-smoke]
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
base="$root/models/Qwen3-8B-Base"
packed="$root/results/qwen3-come-pilot/packed"
model="$root/checkpoints/qwen3-search-selectors/best-constructed/model"
info="$root/checkpoints/qwen3-search-selectors/best-constructed/merge_info.json"
c4_state="$root/checkpoints/qwen3-commonsense/first.merge.distilled/state/best.pt"
work="$root/checkpoints/qwen3-generation"; results="$root/results/qwen3-generation"; limit=()
[[ "${1:-}" == *smoke ]] && { results="$results-smoke"; limit=(--limit 8 --check-cache); }
mkdir -p "$work" "$results"
failed=0

wiki_state="$work/r3.wiki/state/best.pt"
if [[ ! -s "$wiki_state" ]]; then   # same settings as results/qwen3-data r3.wiki
    rm -rf "$work/r3.wiki"
    torchrun --standalone --nproc-per-node=1 -m experiments.distill_come_loop_long \
        --teacher-model "$base" --student-model "$model" --merge-info "$info" --no-loop \
        --run-dir "$work/r3.wiki" --train-blocks-file "$packed/wiki.pt" --dev-blocks-file "$packed/dev.pt" \
        --max-steps 2000 --sequence-length 256 --validation-blocks 64 --warmup-steps 100 \
        --learning-rate 5e-5 --endpoint-weight 0.1 --log-every 50 --eval-every-steps 200 \
        --patience 3 --min-relative-improvement 0.001 --max-runtime-seconds 6300 \
        --skip-export --resume never && rm -f "$work/r3.wiki/state/last.pt" \
        || { echo "DISTILL FAILED"; failed=1; }
fi
evaluate() {  # evaluate <label> [flags...]
    local label="$1"; shift
    [[ -s "$results/$label.json" ]] && return 0
    python -m experiments.eval_generation --base-model "$base" "${limit[@]}" \
        --output "$results/$label.json" "$@" || { echo "EVAL FAILED: $label"; failed=1; }
}
if [[ "${1:-}" == loop* ]]; then
    cs="$root/checkpoints/qwen3-commonsense"
    come_model="$(ls -d "$root"/checkpoints/qwen3-come-33/*/)"; come_model="${come_model%/}"
    come_info="$(ls "$root"/checkpoints/qwen3-come-33/*_info.json)"
    first=(--merged-model "$model" --merge-info "$info"); come=(--merged-model "$come_model" --merge-info "$come_info")
    evaluate r3.gate "${first[@]}" --variant merge_aware --loop-gates 0.7 0.3 0.7 0.3 0.6 0.4
    evaluate r3.gate.distilled "${first[@]}" --variant merge_aware --trainer-state "$cs/first.gate.distilled/state/best.pt"
    evaluate come.merge "${come[@]}"
    evaluate come.gate "${come[@]}" --variant merge_aware --loop-gates 0.3 0.3 0.3 0.3 0.5 0.3
    evaluate come.merge.distilled "${come[@]}" --trainer-state "$cs/come.merge.distilled/state/best.pt"
    evaluate come.gate.distilled "${come[@]}" --variant merge_aware --trainer-state "$cs/come.gate.distilled/state/best.pt"
else
evaluate dense
evaluate r3.undistilled --merged-model "$model" --merge-info "$info"
evaluate r3.c4 --merged-model "$model" --merge-info "$info" --trainer-state "$c4_state"
[[ -s "$wiki_state" ]] && evaluate r3.wiki --merged-model "$model" --merge-info "$info" --trainer-state "$wiki_state"
fi

python - "$results" <<'PY'
import json, sys
from pathlib import Path
results = Path(sys.argv[1])
lines = ["| 配置 | GSM8K 准确率 | HumanEval pass@1 |", "|---|---:|---:|"]
order = ["dense", "r3.undistilled", "r3.gate", "r3.c4", "r3.gate.distilled", "r3.wiki",
         "come.merge", "come.gate", "come.merge.distilled", "come.gate.distilled"]
for label in order:
    path = results / f"{label}.json"
    if path.exists():
        r = json.loads(path.read_text())
        if "cache_check" in r:
            print(label, "cache check", r["cache_check"])
        lines.append(f"| {label} | {100 * r['gsm8k']['accuracy']:.2f} ({r['gsm8k']['samples']}) | "
                     f"{100 * r['humaneval']['pass@1']:.2f} ({r['humaneval']['samples']}) |")
(results / "REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "##### done failed=$failed"
exit "$failed"
