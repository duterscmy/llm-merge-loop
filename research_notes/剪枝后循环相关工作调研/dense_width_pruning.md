# Pruning dense pretrained LLMs (structured width pruning, plus unstructured / N:M) as stage 1 of "prune, then loop"

Provenance legend used below:
- **[paper]**: number read from the paper's own text or tables (arXiv HTML/abs fetched this session).
- **[model card/blog]**: vendor model card or blog.
- **[snippet]**: only a search-result summary was seen; the full text was not read. Verify before citing.
- **[recalled]**: from background knowledge, not re-verified this session. These are kept out of Cited Findings and listed under Gaps.

Research date: 2026-12-09. Tool budget was limited, so several named methods (ZipLM, Bonsai, SlimGPT, DISP-LLM, OSSCAR, LoRAPrune, RIA, DSnoT, ALPS, BESA, Pruner-Zero, SparseLLM, SPP) were not individually fetched. See the Gaps sections.

---

## Q1. Main structured (width) pruning methods: what they prune, criterion, recovery budget, results

### Takeaway
Two regimes exist.
- **Retraining-free / light-recovery methods** (SliceGPT, LLM-Pruner+LoRA, FLAP, Wanda-sp, MoDeGPT, LLM Surgeon) lose a lot at 25–30% removal on 7–8B models. The best training-free method, MoDeGPT, keeps about 88% of the dense zero-shot average at 30% (LLaMA-2-7B).
- **Distillation-heavy methods** (Minitron family, Sheared-LLaMA) use 50–400B recovery tokens and come close to the teacher at 40–50% removal. On some generation tasks they beat it (MN-Minitron-8B on HumanEval and GSM8K).

For prune-then-loop, the Minitron recipe is the strongest published baseline. It uses activation-based importance; prunes hidden dim, MLP dim and heads; and recovers with logit-KD on about 100B tokens.

### Cited Findings

**Minitron (NVIDIA): Nemotron-4 15B → 8B/4B**
- Compresses a pretrained 15B to 8B and 4B by pruning depth, width, attention and MLP, then retrains with knowledge distillation. Claims:
  - "up to 40x fewer training tokens per model" than training from scratch;
  - <3% of the original training data;
  - 1.8x compute saving for the whole 15B/8B/4B family;
  - up to 16% MMLU improvement over training from scratch.
  - [paper, abstract] — [Compact Language Models via Pruning and Knowledge Distillation, arXiv 2407.14679](https://arxiv.org/abs/2407.14679)

**Llama-3.1-Minitron-4B-Width [paper]** — [LLM Pruning and Distillation in Practice: The Minitron Approach, arXiv 2408.11796](https://arxiv.org/html/2408.11796v4)
- Prunes hidden 4096→3072 and MLP 14336→9216. Keeps attention heads and all 32 layers. Result: 4.5B total / 3.7B non-embedding parameters.
- Importance is "purely activation-based", using forward passes only, a 1024-sample calibration set, and scores computed from MHA, MLP and LayerNorm activations.
- Recovery:
  - about 100B-token "teacher correction" fine-tune of the 8B teacher, because the original data was unavailable;
  - then 94B tokens of logit distillation.

**Mistral-NeMo-Minitron-8B (from Mistral NeMo 12B) [paper]** — [arXiv 2408.11796](https://arxiv.org/html/2408.11796v4)
- Prunes hidden 5120→4096 and MLP 14336→11520. Keeps heads and all 40 layers. Result: 8.4B total / 7.3B non-embedding parameters.
- Recovery: 380B distillation tokens.
- Results, MN-Minitron-8B vs 12B-Base teacher:

| Benchmark | MN-Minitron-8B | 12B-Base teacher |
|---|---|---|
| MMLU | 69.5 | 69.0 |
| GSM8K | 58.5 | 56.4 |
| HumanEval | 36.2 | 23.8 |
| MBPP | 43.8 | 42.6 |
| Winogrande | 80.4 | 82.2 |
| HellaSwag | 83.0 | 85.2 |

- The paper says the student "outperforms the teacher on two benchmarks, GSM8k and HumanEval".
- Minor inconsistency inside the paper: the text cites a teacher GSM8K of 55.7 (the 12B-FT value).

**Sheared-LLaMA (Xia, Gao, Zeng, Chen) [paper abstract + repo README]** — [arXiv 2310.06694](https://arxiv.org/abs/2310.06694); [princeton-nlp/LLM-Shearing README](https://github.com/princeton-nlp/LLM-Shearing)
- "Targeted structured pruning" of LLaMA2-7B to 1.3B and 2.7B. It removes layers, heads, intermediate dims and hidden dims to hit a target shape, using learned masks.
- Claims to outperform Pythia, INCITE, OpenLLaMA and TinyLlama at similar size, at about 3% of from-scratch compute.
- Token budget, derived from the README settings (my arithmetic, not stated as a token count):
  - pruning: 3200 steps × 32 × 4096 ≈ 0.42B tokens;
  - continued pretraining: 48000 steps × 256 × 4096 ≈ 50B tokens.

**MoDeGPT (ICLR 2025 Oral) [paper]** — [arXiv 2408.09632](https://arxiv.org/html/2408.09632v5)
- Modular decomposition (Nyström, CR decomposition, SVD) that shrinks the intermediate dims inside each module. Width-type. Needs no recovery fine-tuning and no backprop.
- LLaMA-2-7B WikiText-2 PPL (dense 5.12):

| Method | 20% | 30% |
|---|---|---|
| ShortGPT | 14.31 | 33.21 |
| SLEB | 7.64 | 11.23 |
| SliceGPT | 7.68 | 10.47 |
| LLM-Pruner | 9.29 | 13.56 |
| LLM Surgeon | 6.18 | 7.83 |
| MoDeGPT | 6.16 | 7.51 |

- LLaMA-2-7B zero-shot average over 5 tasks (dense 69.00):

| Method | 30% | 40% |
|---|---|---|
| ShortGPT | 53.25 | 47.07 |
| SliceGPT | 53.73 | 40.84 |
| LLM Surgeon | 59.03 | 50.86 |
| MoDeGPT | 60.78 | 51.88 |
| MoDeGPT-Alpaca calibration | 62.02 | 57.58 |

- LLaMA-3 8B at 25% (dense average 72.75): ShortGPT-Alpaca 43.24, SliceGPT-Alpaca 46.17, MoDeGPT-Alpaca 63.96.
- Throughput: "up to 46%" (abstract) vs "58% at 50% compression" (Sec. 4.4). The two figures conflict within the paper.

**Pruning criteria head-to-head under a strong recovery pipeline: ReCal (Tencent et al., arXiv 2610.11332, Oct 2026) [paper]** — [ReCal](https://arxiv.org/html/2610.11332)
- Setup:
  - Prunes only gated-FFN channels, uniform per layer, about 25% of parameters.
  - Qwen3-8B FFN 12288→9472, also 7680 and 5760. Qwen3-4B-Instruct-2507 FFN 9728→7552, also 6144 and 4608.
  - Recovery: SFT on teacher samples (2 epochs, lr 1e-5) followed by 200 steps of on-policy distillation.
- AIME 2024–26 average after recovery:

| Criterion | Qwen3-8B (dense 61.4) | Qwen3-4B (dense 54.4) |
|---|---|---|
| Minitron-activation | 14.0 | 4.8 |
| LLM-Pruner | 12.4 | 6.1 |
| FLAP | 29.0 | 21.5 |
| Wanda-sp | 41.7 | 32.4 |
| Wanda-sp + ReCal | 48.5 | 37.2 |

- So at a modest SFT/OPD budget, Wanda-style structured scores were much better than Minitron activation scores on long reasoning.
- ReCal hurt IFBench in all 8 settings.
- Depth pruning and layer reuse were not evaluated.

**Llama-3.2 width-pruning dichotomy (single author, arXiv 2512.22671) [paper]** — [arXiv 2512.22671](https://arxiv.org/html/2512.22671)
- Prunes GLU-MLP intermediate neurons by Peak-to-Peak Magnitude. No recovery.
- Llama-3.2-3B:
  - MMLU 0.561→0.433 when the MLP expansion ratio falls from 2.67x to 2.4x (about 10% MLP pruning);
  - GSM8K 0.268→0.142 over the same step.
- IFEval rises (1B +46%, 3B +39%).
- So knowledge and math are fragile under width pruning, while instruction following is robust. The effect does not replicate on the Instruct model.

### Inferences
- For looping, the cleanest stage-1 candidate is Minitron-style width pruning: it keeps all layers and shrinks hidden/MLP. Looping can then restore depth/FLOPs.
- Caveat 1: Minitron's activation criterion was the weakest of the criteria compared in ReCal under light recovery. Criterion choice matters a lot when the recovery budget is small; Wanda-sp/FLAP-style scores did better.
- Caveat 2: width pruning of hidden dim changes the residual-stream basis in every layer. Any later weight sharing across layers must use the same pruned hidden indices, which Minitron enforces globally anyway.
- Training-free width methods at 25–30% leave a 10–25-point zero-shot gap on 7–8B models. Only distillation at the 50–400B-token scale closes it.

### Gaps
Not fetched this session. Descriptions below are **[recalled]**; verify before use.
- **LLM-Pruner**: dependency-graph structural groups, first-order Taylor importance, LoRA recovery on about 50k Alpaca samples. Id believed to be arXiv 2305.11627.
- **SliceGPT**: PCA rotation, then deleting rows/columns of the embedding dimension. Id believed to be 2401.15024.
- **FLAP**: fluctuation-based importance, adaptive structure, bias compensation, retraining-free. Id believed to be 2312.11983.
- **Wanda-sp**: structured variant of Wanda, introduced as a baseline in FLAP.
- ZipLM, Bonsai (forward-pass-only, perturbative), SlimGPT (OBS-based structured), DISP-LLM (dimension-independent hidden dims per layer), OSSCAR (combinatorial optimization), LoRAPrune (LoRA-gradient importance): exact tables and recovery budgets not retrieved.
- No consolidated 2025–2026 table found that covers all of these at a common 7–8B / 25–50% setting with matched recovery.

---

## Q2. Width vs depth pruning at equal parameter count (before and after distillation; generation vs MC)

### Takeaway
At equal parameters and equal distillation (94B tokens), NVIDIA found width better than depth on every reported benchmark. The gap is by far largest on generative math: GSM8K 41.2 width vs 16.8 depth. Depth gives much higher inference speedup (2.7x vs 1.7–1.8x).

Other 2026 evidence points the same way (Qwen3-32B→3.4B search chose width-only, keeping all 64 layers), with one dissent (a master's thesis on Qwen3-8B without heavy recovery).

### Cited Findings
- **Llama-3.1-Minitron-4B, Depth vs Width** (both 4.5B parameters, same 94B-token KD; teacher Llama-3.1-8B in parentheses) [paper] — [arXiv 2408.11796](https://arxiv.org/html/2408.11796v4):

| Benchmark | 4B-Depth | 4B-Width | Teacher |
|---|---|---|---|
| MMLU | 58.7 | 60.5 | 65.3 |
| GSM8K | 16.8 | 41.2 | 48.6 |
| Winogrande | 72.1 | 73.5 | 77.3 |
| ARC-C | 52.6 | 55.6 | 57.9 |
| HellaSwag | 73.2 | 76.1 | 81.8 |
| TruthfulQA | 38.2 | 42.9 | 45.0 |
| MBPP | 30.7 | 32.4 | 42.3 |

  - HumanEval is not reported for the 4B variants.
  - Depth variant: 16 contiguous layers removed (example given: layers 16–31), chosen by Winogrande.
  - "width pruning results in a lower initial loss and consistently outperforms the depth-pruned model".
  - The paper notes the GSM8K gap "reduces with instruct tuning".
  - Throughput (TensorRT-LLM FP8): depth 2.7x, width 1.8x (1.7x in Sec. 6).
- **Qwen3-32B → 3.4B dense, Minitron-style search over 5 candidates** [paper, partial read] — [Pruning and Distilling MoE into Dense LMs, arXiv 2605.28207](https://arxiv.org/html/2605.28207)
  - Best candidate by pre-distillation PPL was "3.44B, width-only, all 64 layers preserved". Comparative numbers are in its Table 17 / Appendix N, which were not read.
  - Distillation budgets in that paper: about 0.3B tokens for scoring, about 4B tokens for extended runs.
- **Qwen3-8B width vs depth (DLR master's thesis)** [snippet] — [Munde, Structured Pruning of LLMs: Depth and Width](https://elib.dlr.de/228756/1/Aniket_Munde_Masters_Thesis.pdf)
  - Width pruning caused perplexity spikes and output drift, while depth pruning degraded more gently and gave more throughput.
  - Recovery setup not read.
- **GroundLM 2026 workshop** [snippet] — [ACL Anthology 2026.groundlm-1.27](https://aclanthology.org/2026.groundlm-1.27.pdf)
  - 30% width pruning gave limited throughput gains but cut peak VRAM by about 20% (Qwen3-4B-Instruct) and 19.6% (Qwen3-8B).
- **Long reasoning under depth pruning** [secondary: as cited inside arXiv 2512.22671] — [arXiv 2512.22671](https://arxiv.org/html/2512.22671)
  - Removing even a few layers can cause fine-tuning-irrecoverable collapse in long-chain reasoning (work attributed to Wang et al.).
  - Kim et al. are cited as arguing depth can match or beat width.
- **Test-time scaling** [snippet] — [Revisiting the Effectiveness of LLM Pruning for Test-Time Scaling, arXiv 2604.25098](https://arxiv.org/pdf/2604.25098)
  - Structured layer removal (ShortGPT) substantially hurts reasoning with test-time scaling, while light unstructured pruning (10–20%) does not.

### Inferences
- The generation-vs-MC asymmetry matters most for this project.
  - Depth pruning costs relatively little on MC/PPL (about 2–3 points) but a lot on GSM8K: 24 points even after 94B-token KD.
  - Our earlier finding (layer drop + loop ≈ plain layer drop) may partly reflect that the information lost by depth pruning is not something looping can restore.
  - Width pruning keeps all layers' distinct computations at lower rank, so looping would add depth/FLOPs on top of an already-complete layer stack.
- Width pruning's weakness is speed (1.7–1.8x vs 2.7x). Looping a width-pruned model spends FLOPs again, so it should be framed as a parameter/memory saving, not a latency saving.

### Gaps
- No paper found that reports width vs depth at equal parameters with LoRA-scale recovery (millions of tokens) on Qwen3-8B including GSM8K/HumanEval.
- HumanEval for the Llama-3.1-Minitron-4B depth vs width variants is not reported.
- The width/depth comparison numbers in arXiv 2605.28207 (Appendix N) were not read.

---

## Q3. Do width-pruning papers add layer reuse / recurrence, or compare against looped models? Compute-matched pruning?

### Takeaway
None of the mainstream width-pruning papers (Minitron, Sheared-LLaMA, MoDeGPT, ReCal, SliceGPT/LLM-Pruner family) adds recurrence or compares against looped models.

The closest works are:
- 2026 prune-then-loop papers in vision (VLM, diffusion), which prune layers (depth), not width;
- layer-sharing compression papers (Relaxed Recursive Transformers, DeltaLLM) that start from pretrained LLMs.

No work found does width pruning followed by looping, so this appears to be open.

### Cited Findings
- **Retrofitting Recurrent VLMs from Pretrained Backbones** (Iyengar, Geiger, Kühne; arXiv 2610.22075, Oct 2026) [paper abstract] — [arXiv 2610.22075](https://arxiv.org/abs/2610.22075)
  - Method: prune layers of TinyLLaVA-1.4B's LM, loop a subset of the remaining layers, and add a linear adapter per loop step that fuses the block output with earlier representations.
  - Recovery: 3 stages, with distillation from the original model in stages 1 and 3.
  - Beats an unpruned baseline trained on the same recovery data while storing 23.3% fewer LM parameters.
  - Ablations credit the inter-recurrence adapter and a larger recurrent block.
  - Secondary summary [snippet] — [AGI Hunt summary](https://agihunt.info/en/papers/2610.22075):
    - 6 layers removed and the block looped 6x gives 58.13 vs 55.80 (same-data full model) vs 52.41 (pruned, no loop);
    - at a matched traversal of 56 layers, a larger block wins. Not verified from the paper.
- **TinyLoop** (arXiv 2612.10823) [snippet] — [arXiv 2612.10823](https://arxiv.org/pdf/2612.10823)
  - Structured depth pruning plus selective weight-shared reuse of retained blocks in DiT/JiT diffusion transformers.
  - Lower FID than depth-pruned baselines at matched parameter budgets, with about half the original parameters.
- **LoopPrune** (arXiv 2611.22757) [snippet] — [arXiv 2611.22757](https://arxiv.org/pdf/2611.22757)
  - Pruning already-looped diffusion transformers.
  - Channel importance must be aggregated over all recurrent positions, because single-loop importance misses a channel's role in other passes.
  - Directly relevant if we prune after looping, or prune shared weights.
- **Relaxed Recursive Transformers** (arXiv 2410.20672) [snippet] — [arXiv 2410.20672](https://arxiv.org/pdf/2410.20672)
  - Converts pretrained LLMs into recursive (CYCLE-shared) models.
  - Initializes shared layers by averaging the original weights; layer-wise LoRA relaxes the tying.
- **DeltaLLM** (arXiv 2501.18596) [snippet] — [arXiv 2501.18596](https://arxiv.org/html/2501.18596v2)
  - Replaces layers with shared base layers plus low-rank deltas, trained with KD on about 30–40M tokens.
  - 12% parameter reduction while keeping about 90% of performance (DeltaLLAMA, DeltaPHI).
  - Explicitly contrasts its token budget with Minitron's billions.

### Inferences
- Positioning: "width-prune → loop" is unexplored for LLMs.
  - The only positive prune-then-loop results are depth-prune + loop in VLM/DiT settings, and they need per-loop adapters (VLM) or selective reuse (TinyLoop).
  - The VLM result beats a same-data baseline, not the original model, which is consistent with our earlier finding of no gain over plain layer pruning on LLMs.
- A "compute-matched pruned model" (fewer parameters, same FLOPs) is exactly what width-prune + loop produces. For example, prune about 50% width, then loop 2x, giving about the same FLOPs as dense with half the stored parameters. I found no LLM paper that evaluates that configuration.

### Gaps
- No LLM paper found that compares a width-pruned model against a looped/shared-layer model at equal parameters or equal FLOPs.
- Exact numbers for TinyLoop, LoopPrune, Relaxed Recursive Transformers and DeltaLLM came from snippets, not tables.

---

## Q4. Typical results at ~25–50% parameter reduction for 7–8B models and the recovery budget needed

### Takeaway

| Regime | Recovery | Outcome at 25–40% reduction (7–8B) |
|---|---|---|
| No recovery | none | Best case (MoDeGPT) keeps about 88% of the zero-shot average at 30% and about 75–83% at 40%; SliceGPT / LLM-Pruner keep about 59–78% |
| Light recovery | LoRA / SFT, ≤ about 1B tokens | Partial recovery; on reasoning (AIME) still far below dense |
| Heavy recovery | KD, 50–400B tokens | ≥ teacher on some generation tasks at about 33% removal (12B→8B); about 2–7 points below teacher at about 45% (8B→4.5B) |

### Cited Findings
- No recovery, LLaMA-2-7B (dense average 69.00) [paper] — [MoDeGPT](https://arxiv.org/html/2408.09632v5):
  - at 30%: SliceGPT 53.73, LLM Surgeon 59.03, MoDeGPT 60.78;
  - at 40%: SliceGPT 40.84, MoDeGPT 51.88 (57.58 with Alpaca calibration).
- LLaMA-3-8B at 25%, no recovery: SliceGPT 46.17, MoDeGPT 63.96 vs dense 72.75 [paper] — [MoDeGPT](https://arxiv.org/html/2408.09632v5).
- Light recovery (SFT + 200-step OPD), Qwen3-8B, about 25% FFN-parameter removal: AIME 61.4 → 41.7 with Wanda-sp, 48.5 with Wanda-sp+ReCal [paper] — [ReCal](https://arxiv.org/html/2610.11332).
- Heavy recovery:
  - Llama-3.1-8B → 4.5B width pruning: 94B KD tokens plus about 100B teacher-correction tokens give MMLU 60.5 vs 65.3 and GSM8K 41.2 vs 48.6 [paper] — [arXiv 2408.11796](https://arxiv.org/html/2408.11796v4).
  - Mistral NeMo 12B → 8.4B: 380B KD tokens, and it matches or beats the teacher on MMLU, GSM8K, HumanEval and MBPP [paper] — same source.
- Sheared-LLaMA: 7B → 2.7B/1.3B with about 0.4B pruning tokens plus about 50B continued-pretraining tokens (derived from README settings) — [LLM-Shearing README](https://github.com/princeton-nlp/LLM-Shearing).
- Layer-sharing + low-rank delta recovery needs only about 37M KD tokens for 12% compression — [DeltaLLM, arXiv 2501.18596](https://arxiv.org/html/2501.18596v2) [snippet].
- Qwen3-32B → 3.4B dense, one-shot width pruning + KD: 5-task average 33.28 at 0.3B tokens and 51.84 at about 4B tokens. Iterative pruning: 40.20 at 0.3B [paper] — [arXiv 2605.28207](https://arxiv.org/html/2605.28207).

### Inferences
- Recovery budget is the dominant variable. Tokens to recover scale roughly with removal fraction:
  - 25%: thousands of SFT steps are not enough for reasoning;
  - 33–45%: about 100–400B KD tokens.
- A looping study should fix the recovery budget across the "prune-only" and "prune+loop" arms. Otherwise a loop gain may just reflect extra capacity being trained. Our previous experiments presumably used a small budget, the regime where any architecture change is hard to recover.

### Gaps
- LoRA-recovered numbers for LLM-Pruner / LoRAPrune / SlimGPT at 20–50% on LLaMA-3-8B or Qwen were not retrieved.
- No source found that gives a recovery-token vs retained-accuracy curve for width pruning at 7–8B.

---

## Q5. Results on Qwen3 / Qwen2.5

### Takeaway
Qwen evidence is recent (2025–2026) and mostly FFN-only width pruning plus distillation. Qwen3 reasoning (AIME) is very fragile to 25% FFN pruning even after SFT+OPD, and Qwen3-32B→3.4B search preferred width-only. Unstructured Qwen2.5-7B numbers exist (see Q6).

### Cited Findings
- Qwen3-8B (thinking) and Qwen3-4B-Instruct-2507, about 25% FFN pruning plus SFT+OPD: see the AIME table in Q1. Dense 61.4 / 54.4; best pruned 48.5 / 37.2 [paper] — [ReCal](https://arxiv.org/html/2610.11332).
- Qwen3-32B → 3.44B width-only (all 64 layers kept) + KD; the paper's MoE-teacher variant (Qwen3-30B-A3B) did better (58.10 vs 51.84 at about 4B tokens) [paper] — [arXiv 2605.28207](https://arxiv.org/html/2605.28207).
- EMNLP Industry 2025: one-shot structured pruning of Qwen3 followed by re-distillation; distillation beat SFT for post-pruning recovery [snippet] — [ACL Anthology 2025.emnlp-industry.119](https://aclanthology.org/2025.emnlp-industry.119.pdf).
- Qwen3-8B width vs depth (thesis) and VRAM effects: see Q2 [snippet].
- Qwen2.5-7B at 60% unstructured: Wanda PPL 13.75, accuracy 59.26%; RIA 12.63 / 59.84% [paper] — [SparseSwaps, arXiv 2512.10922](https://arxiv.org/html/2512.10922).

### Inferences
- On Qwen3-8B, FFN-only width pruning at 25% is already costly for long reasoning. A loop stage evaluated on GSM8K/AIME should expect a large initial gap to close.

### Gaps
- No Minitron-scale (≥50B-token) distilled width-pruned Qwen3-8B with public GSM8K/HumanEval numbers was found.
- SlimQwen ([arXiv 2605.08738](https://arxiv.org/pdf/2605.08738), MoE pre-training prune+distill) was not read.

---

## Q6 (added scope). Unstructured and semi-structured (N:M) pruning: methods, achievable sparsity, recovery, real speedups

### Takeaway
On 7–8B models, one-shot unstructured pruning (SparseGPT, Wanda, RIA) is near-lossless at 50% and moderate at 60%. It collapses at 70% unless layerwise allocation (OWL) is used, and even then PPL is roughly 3–5x dense.

Llama-3.x is more fragile than LLaMA-1/2: Wanda at 60% gives PPL 21.9 on Llama-3.1-8B.

2:4 is about as lossy as 60% unstructured in one shot. It becomes nearly lossless with learned masks (MaskLLM: PPL 6.72 vs 5.12 dense) or with 13B-token sparse KD (Sparse-Llama-3.1-8B-2:4: about 98% recovery).

Only 2:4 gives GPU speedups in mainstream stacks:
- about 1.1–1.3x alone;
- up to 65% over dense Marlin in Sparse-Marlin kernels.

Unstructured sparsity gives CPU speedups (DeepSparse) but is treated as dense by vLLM and TensorRT-LLM.

### Cited Findings
- **OWL** (Outlier Weighed Layerwise sparsity) [paper] — [arXiv 2310.05175](https://arxiv.org/html/2310.05175)
  - WikiText PPL at 70% unstructured:

| Method | LLaMA-7B (dense 5.68) | LLaMA-65B (dense 4.77) |
|---|---|---|
| Magnitude | 48419 | n/a |
| Wanda | 85.77 | 15.23 |
| OWL+Wanda | 24.55 | 8.61 |
| SparseGPT | 26.30 | 10.45 |
| OWL+SparseGPT | 19.49 | 8.28 |

  - LLaMA-2-7B, Wanda vs OWL+Wanda: 60% 11.63 vs 10.30; 70% 57.10 vs 29.07; 80% 3221.7 vs 523.3.
  - LLaMA-7B, Wanda vs OWL+Wanda: 50% 7.26 vs 7.22; 60% 10.70 vs 9.35.
  - N:M on LLaMA-7B (Wanda → OWL+Wanda): 4:8 8.57 → 8.55; 3:8 42.56 → 21.49.
  - CPU speedups (DeepSparse, LLaMA-2-7B-chat, Xeon 36 cores): 1.8x at 50%, 2.1x at 60%, 2.6x at 70%, 3.3x at 80%.
- **Llama-3.1-8B and other 7–9B models, 60% unstructured and 2:4, one-shot** [paper] — [SparseSwaps, arXiv 2512.10922](https://arxiv.org/html/2512.10922)
  - LLaMA-3.1-8B PPL:
    - 60%: Wanda 21.94, RIA 19.73, RIA+SparseSwaps 18.47;
    - 2:4: Wanda 24.82, RIA 23.96, SparseSwaps 20.17–20.90.
  - DSnoT adds about 0 at 60%.
  - LLaMA-3.1-8B, Wanda at 50%: PPL 10.13. Magnitude: 68.89 at 50%, 3486 at 60%.
  - Zero-shot accuracy at 60% (Llama-3.1-8B / Qwen2.5-7B): Wanda 48.18 / 59.26, RIA 49.56 / 59.84. Dense baselines not given on the page read.
- **MaskLLM** (NeurIPS 2024 Spotlight) [paper abstract] — [arXiv 2409.17481](https://arxiv.org/abs/2409.17481)
  - End-to-end learned 2:4 masks (Gumbel-softmax) with frozen weights on LLaMA-2, Nemotron-4 and GPT-3 (843M–15B).
  - WikiText PPL 6.72 vs dense 5.12, vs "≥10" for prior one-shot methods.
- **Sparse-Llama-3.1-8B-2of4** (Neural Magic / Red Hat, Nov 2024) [model card] — [HF model card](https://huggingface.co/RedHatAI/Sparse-Llama-3.1-8B-2of4)
  - All linear layers in the blocks are pruned to 2:4, then KD on 13B tokens.
  - Open LLM Leaderboard v1 average 62.16 vs dense 63.19 (98.37% recovery); Mosaic Gauntlet 53.85 vs 55.34 (97.3%).
  - The summary of per-task numbers (MMLU 60.6 vs 65.4; GSM8K) was garbled in the search snippet. Re-check the model card before quoting per-task values.
- **2:4 speed** [paper/blog]:
  - Sparse-Marlin (INT4 + 2:4) gives up to 65% over dense Marlin kernels and up to 3.2x end-to-end vs fp16 vLLM at batch 16 — [arXiv 2408.11743](https://arxiv.org/html/2408.11743v1).
  - Neural Magic: 2:4 alone gives up to 30% throughput and 20% lower latency in vLLM; only 1.1–1.2x of the 2.1–3.0x W4A16+2:4 latency gain comes from sparsity — [Neural Magic blog, mirror](https://gwern.net/doc/www/neuralmagic.com/0d229ec048dd50b0ffc07138ea5ea91e38cc62b8.html).
  - Patterns other than 2:4 are treated as dense by vLLM and TensorRT-LLM — [SlideSparse, arXiv 2603.05232](https://arxiv.org/html/2603.05232) [snippet]; [PyTorch blog](https://pytorch.org/blog/when-quantization-isnt-enough-why-24-sparsity-matters/) [snippet].
  - SparseForge: 1.40–1.44x throughput for 2:4 LLaMA-2-7B on H800 with TensorRT-LLM — [arXiv 2605.06402](https://arxiv.org/pdf/2605.06402) [snippet].
- **Newer 2025–2026 one-shot mask methods**, all [snippet]:
  - SparseSwaps: Gram-matrix swap refinement — [arXiv 2512.10922](https://arxiv.org/html/2512.10922);
  - SparseFW, Frank-Wolfe relaxation — [arXiv 2510.13713](https://arxiv.org/pdf/2510.13713v1);
  - PATCH: learned tiles that are either dense or 2:4 — [arXiv 2509.23410](https://www.arxiv.org/pdf/2509.23410);
  - GroupMask: a shared hypernetwork generates per-layer group masks over frozen weights — [arXiv 2609.33977](https://arxiv.org/pdf/2609.33977);
  - LEAP: learnable end-to-end adaptive pruning — [arXiv 2605.17289](https://arxiv.org/pdf/2605.17289);
  - SparseForge: Hessian-guided soft-mask annealing for 2:4 — [arXiv 2605.06402](https://arxiv.org/pdf/2605.06402).

### Inferences
- Unstructured pruning saves no GPU memory or latency unless the weights are stored in a sparse format, and LLM serving stacks don't support that for unstructured patterns. "Unstructured prune then loop" would therefore be a parameter-count story only, not a deployment win, unless 2:4 is used.
- Lossless regimes on Llama-3-class 8B: about 50% unstructured one-shot; 2:4 with learned masks or about 10B-token KD.

### Gaps
Not retrieved this session; descriptions are **[recalled]**:
- ALPS (ADMM-based), BESA (blockwise learned per-layer sparsity, mentioned in a snippet), Pruner-Zero (evolved pruning metrics), SparseLLM (global coordination via auxiliary variables), SPP (sparsity-preserving PEFT).
- No numbers found for sparse LoRA or SPP recovery.
- SparseGPT and Wanda base papers not fetched. Ids believed to be 2301.00774 and 2306.11695.
- No reliable 70% / 2:4 numbers for Qwen3 found.

---

## Q7 (added scope). Unstructured vs structured at equal parameter count; sparsity combined with layer sharing / per-pass masks

### Takeaway
At the same nominal parameter reduction and without recovery, unstructured pruning is far less lossy than structured.
- At 50% unstructured, Llama-3.1-8B PPL is about 10 with Wanda.
- At 30–40% structured, LLaMA-2-7B zero-shot averages fall to 41–62 (vs dense 69).

But structured pruning yields real speed and memory gains, and with heavy KD it closes most of the gap.

I found no LLM work combining unstructured/N:M sparsity with recurrence, or using different sparse masks per loop iteration over one dense shared weight. The nearest ideas are:
- shared base + low-rank per-layer deltas (DeltaLLM, Relaxed Recursive Transformers);
- per-layer masks from a shared hypernetwork (GroupMask);
- loop-position-aware channel importance for pruning shared weights (LoopPrune, DiT only).

### Cited Findings
- Structured (no recovery), LLaMA-2-7B: 30% zero-shot average 53.7–60.8 and 40% 40.8–57.6 vs dense 69.0. WikiText PPL at 30%: 7.5–33.2 vs dense 5.12 — [MoDeGPT](https://arxiv.org/html/2408.09632v5).
- Unstructured (no recovery): LLaMA-7B Wanda at 50% PPL 7.26 vs dense 5.68 — [OWL](https://arxiv.org/html/2310.05175); Llama-3.1-8B Wanda at 50% PPL 10.13 — [SparseSwaps](https://arxiv.org/html/2512.10922).
- 2023 survey statement: unstructured pruning "enjoys a lower accuracy drop than structured pruning" thanks to its flexibility [snippet] — [Efficient LLMs survey, arXiv 2312.03863](https://arxiv.org/pdf/2312.03863).
- Test-time scaling study: 10–20% unstructured pruning (Magnitude, Wanda) matched or exceeded unpruned reasoning, while ShortGPT layer removal degraded it substantially [snippet] — [arXiv 2604.25098](https://arxiv.org/pdf/2604.25098).
- Sharing plus per-layer variation:
  - DeltaLLM: shared layers plus low-rank deltas, KD on about 37M tokens — [arXiv 2501.18596](https://arxiv.org/html/2501.18596v2) [snippet];
  - Relaxed Recursive Transformers: shared, weight-averaged initialization plus per-depth LoRA — [arXiv 2410.20672](https://arxiv.org/pdf/2410.20672) [snippet];
  - GroupMask: one hypernetwork emits each layer's group mask over frozen weights — [arXiv 2609.33977](https://arxiv.org/pdf/2609.33977) [snippet];
  - LoopPrune: pruning looped DiTs must aggregate importance across all recurrent positions — [arXiv 2611.22757](https://arxiv.org/pdf/2611.22757) [snippet].

### Inferences
- "One dense shared block with a different sparse mask per pass" is unexplored for LLMs as far as this search found. It sits between Relaxed Recursive Transformers (per-pass low-rank deltas) and MaskLLM/GroupMask (learned masks over frozen weights).
  - Masks cost about 1 bit per weight per pass, or less if N:M.
  - A learned per-pass 2:4 mask would keep 2:4 GPU kernels usable.
  - Each pass then uses a different half of the shared block.
- At equal stored parameters, unstructured pruning keeps quality better than width pruning. As a stage 1 for looping, though, it gives no FLOP reduction to "spend" on loops, unless the comparison is compute-matched on stored parameters only.

### Gaps
- No paper found that directly compares structured vs unstructured at equal parameter count after equal-budget distillation on 7–8B models.
- No work found on sparse per-pass masks or sparse per-pass deltas for looped LLMs.
