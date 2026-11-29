#!/usr/bin/env python
"""Summarise the merge + loop search and its distillation runs as Markdown."""

import argparse
import json
from pathlib import Path


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    search = json.loads((args.results / "search.json").read_text())
    best = json.loads((args.results / "best.json").read_text()) if (args.results / "best.json").exists() else {}
    dense = search.get("dense", {}).get("test", {}).get("merged")
    lines = [f"# Qwen3-8B-Base merge + loop search ({args.results.name})", "",
             f"Dense WikiText-2 test PPL: {fmt(dense)}. Gates are (pass 1, pass 2) per merged layer; "
             "configurations are picked on WikiText-2 validation and reported on test.", "",
             "## Training-free", "",
             "| Candidate | Merged layers | Merge | Loop (1,1) | Best single-pass scale | Best gated loop | Gates | Val gated loop |",
             "|---|---|---:|---:|---:|---:|---|---:|"]
    done = {n: v for n, v in search.items() if "test" in v and "best_loop" in v.get("val", {})}
    for name in sorted(done, key=lambda n: done[n]["val"]["best_loop"]["ppl"]):
        v = done[name]
        pairs = " ".join(f"{p[0]}+{p[1]}" for p in v["mapping"] if isinstance(p, list))
        gates = " ".join(f"({a:g},{b:g})" for a, b in v["val"]["best_loop"]["gates"])
        lines.append(f"| {name} | {pairs} | {fmt(v['test']['merged'])} | {fmt(v['test']['loop_1_1'])} | "
                     f"{fmt(v['test']['best_control'])} | {fmt(v['test']['best_loop'])} | {gates} | "
                     f"{fmt(v['val']['best_loop']['ppl'])} |")
    failed = [n for n, v in search.items() if "error" in v]
    if failed:
        lines += ["", "Failed candidates: " + ", ".join(f"{n} ({search[n]['error']})" for n in failed)]
    lines += ["", f"Best candidate by validation gated-loop PPL: {best.get('name', 'n/a')}.", "",
              "## After distillation (C4, 2,000 steps × 256 tokens unless stopped early)", "",
              "| Run | Test PPL | Best dev PPL | Step of best | Stop reason | Extra parameters |",
              "|---|---:|---:|---:|---|---:|"]
    for path in sorted(args.results.glob("*-ppl.json")):
        label = path.name[:-len("-ppl.json")]
        variants = json.loads(path.read_text())["variants"]
        entry = next(iter(variants.values()))
        summary_path = args.results / f"{label}-summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        lines.append(f"| {label} | {fmt(entry.get('wiki2_ppl'))} | {fmt(summary.get('best', {}).get('ppl'))} | "
                     f"{summary.get('best', {}).get('step', '—')} | {summary.get('stop_reason', '—')} | "
                     f"{entry.get('parameters', 0):,} total |")
    lines += ["", "`baseline.*` uses the original CoMe merge (BI, WikiText-2 calibration); `best.*` uses the "
              "best candidate above. `merge` = no loop, `merge-gate` / `merge-lora128` = no loop but with a trainable gate (plus rank-128 LoRA) on the single pass, `loop` = plain loop, `gate10` = gates initialised "
              "at (1,0), `gate` = gates initialised at the validation-selected values, `gate-step` adds "
              "step embeddings, `gate-lora64` adds zero-initialised rank-64 per-pass LoRA.", ""]
    (args.results / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
