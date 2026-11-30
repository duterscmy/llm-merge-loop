#!/usr/bin/env bash
# Six zero-shot commonsense tasks (plus WikiText-2 PPL for the distilled models) for the core
# 36 -> 33 configurations: Dense, and for both the CoMe merge and greedy layer dropping
# ("first"): merged, gated loop, distilled merged, distilled gated loop.
# Distillation uses the tuned merged-layer learning rate (5e-5) and keeps best.pt for the
# task evaluation. Finished items are skipped, so the script can be resubmitted.
# Usage: qwen3_commonsense.sh [smoke]
set -o pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation"' || exit 1
export HF_HOME="${HF_HOME:-$root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
export PYTHONPATH="$root/evaluate:$root${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sacrebleu, sqlitedict, omegaconf' 2>/dev/null \
    || python -m pip install -q sacrebleu sqlitedict omegaconf || exit 1

base="$root/models/Qwen3-8B-Base"
packed="$root/results/qwen3-come-pilot/packed"
tag=qwen3-commonsense; steps=2000; eval_every=200; limit=(); ppl_limit=()
if [[ "${1:-}" == smoke ]]; then
    tag=qwen3-commonsense-smoke; steps=20; eval_every=10; limit=(--limit 20 --bootstrap-iters 10)
    ppl_limit=(--max-samples 2)
fi
work="$root/checkpoints/$tag"
results="$root/results/$tag"
mkdir -p "$work" "$results"
failed=0
tasks=(arc_easy arc_challenge hellaswag openbookqa piqa winogrande)

come_model="$(ls -d "$root"/checkpoints/qwen3-come-33/*/)"; come_model="${come_model%/}"
come_info="$(ls "$root"/checkpoints/qwen3-come-33/*_info.json)"
come_gates="0.3 0.3 0.3 0.3 0.5 0.3"   # validation-selected, results/qwen3-search/search.json
first_model="$root/checkpoints/qwen3-search-selectors/best-constructed/model"
first_info="$root/checkpoints/qwen3-search-selectors/best-constructed/merge_info.json"
first_gates="0.7 0.3 0.7 0.3 0.6 0.4"  # results/qwen3-search-selectors/best.json

distill() {  # distill <label> <model> <info> <variant> [trainer flags...]
    local label="$1" model="$2" info="$3" variant="$4"; shift 4
    local run="$work/$label"
    [[ -s "$results/$label-ppl.json" && -s "$run/state/best.pt" ]] && return 0
    rm -rf "$run"
    torchrun --standalone --nproc-per-node=1 -m experiments.distill_come_loop_long \
        --teacher-model "$base" --student-model "$model" --merge-info "$info" \
        --run-dir "$run" --train-blocks-file "$packed/c4.pt" --dev-blocks-file "$packed/dev.pt" \
        --max-steps "$steps" --sequence-length 256 --validation-blocks 64 \
        --warmup-steps $((steps / 20)) --learning-rate 5e-5 --endpoint-weight 0.1 --log-every 50 \
        --eval-every-steps "$eval_every" --patience 3 --min-relative-improvement 0.001 \
        --max-runtime-seconds 6300 --skip-export --resume never "$@" \
        && cp "$run/run_summary.json" "$results/$label-summary.json" \
        && rm -f "$run/state/last.pt" \
        && python -m experiments.eval_come_loop_ppl --base-model "$base" --merged-model "$model" \
            --merge-info "$info" --datasets wiki2 --variants "$variant" "${ppl_limit[@]}" \
            --trainer-state "$run/state/best.pt" --output "$results/$label-ppl.json" \
        || { echo "DISTILL FAILED: $label"; failed=1; }
}
evaluate() {  # evaluate <label> <variant> [eval flags...]
    local label="$1" variant="$2"; shift 2
    [[ -s "$results/$label-tasks.json" ]] && return 0
    python -m experiments.eval_come_loop_tasks --base-model "$base" --variant "$variant" \
        --tasks "${tasks[@]}" --num-fewshot 0 --batch-size 32 "${limit[@]}" \
        --output "$results/$label-tasks.json" "$@" > "$work/$label-tasks.log" 2>&1 \
        || { echo "EVAL FAILED: $label"; tail -20 "$work/$label-tasks.log"; failed=1; }
}

echo "##### distillation"
# shellcheck disable=SC2086
{
distill come.merge.distilled "$come_model" "$come_info" merged --no-loop
distill come.gate.distilled "$come_model" "$come_info" merge_aware --loop-gate-init $come_gates
distill first.merge.distilled "$first_model" "$first_info" merged --no-loop
distill first.gate.distilled "$first_model" "$first_info" merge_aware --loop-gate-init $first_gates
}

echo "##### commonsense tasks"
evaluate dense base
for name in come first; do
    model_var="${name}_model"; info_var="${name}_info"; gates_var="${name}_gates"
    common=(--merged-model "${!model_var}" --merge-info "${!info_var}")
    evaluate "$name.merge" merged "${common[@]}"
    # shellcheck disable=SC2086
    evaluate "$name.gate" merge_aware "${common[@]}" --loop-gates ${!gates_var}
    evaluate "$name.merge.distilled" merged "${common[@]}" \
        --trainer-state "$work/$name.merge.distilled/state/best.pt"
    evaluate "$name.gate.distilled" merge_aware "${common[@]}" \
        --trainer-state "$work/$name.gate.distilled/state/best.pt"
done

echo "##### report"
python - "$results" <<'PY' || failed=1
import json, sys
from pathlib import Path
results = Path(sys.argv[1])
tasks = ["arc_easy", "arc_challenge", "hellaswag", "openbookqa", "piqa", "winogrande"]
rows = [("dense", "Dense（36 层）")]
for key, name in (("come", "CoMe"), ("first", "贪心丢层")):
    rows += [(f"{key}.merge", f"{name}，只合并"), (f"{key}.gate", f"{name}，门控 loop"),
             (f"{key}.merge.distilled", f"{name}，蒸馏后只合并"),
             (f"{key}.gate.distilled", f"{name}，蒸馏后门控 loop")]
lines = ["| 配置 | " + " | ".join(tasks) + " | 平均 | 蒸馏后 Wiki2 PPL |", "|---|" + "---:|" * (len(tasks) + 2)]
for label, name in rows:
    path = results / f"{label}-tasks.json"
    if not path.exists():
        lines.append(f"| {name} | " + "— | " * (len(tasks) + 2)); continue
    harness = json.loads(path.read_text())["harness"]["results"]
    # Length-normalised accuracy where the task reports it, plain accuracy for WinoGrande.
    scores = [100 * harness[t].get("acc_norm", harness[t]["acc"]) if t != "winogrande"
              else 100 * harness[t]["acc"] for t in tasks]
    ppl_path = results / f"{label}-ppl.json"
    ppl = "—"
    if ppl_path.exists():
        ppl = f"{next(iter(json.loads(ppl_path.read_text())['variants'].values()))['wiki2_ppl']:.2f}"
    lines.append(f"| {name} | " + " | ".join(f"{s:.2f}" for s in scores)
                 + f" | {sum(scores) / len(scores):.2f} | {ppl} |")
(results / "REPORT.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY
echo "##### done failed=$failed"
exit "$failed"
