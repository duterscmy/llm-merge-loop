# Trading parameters for looped compute: when does "narrower model + more loops" pay off?

Compiled 2026-12-09. Scope: the parameter-vs-compute trade-off and width, complementing [05-survey-dense-to-loop.md](../05-survey-dense-to-loop.md) (which already covers RRT, Concertina, DeltaLLM, UpLoop, LoopUS, Closing the Loop, There Is No Free Loop, GLM-5.4). Results already in that survey are not repeated here.

**How each source was read.** Labels used below:
- **[HTML-partial]**: arXiv HTML full text, read through a fetch tool that summarises the page. Only the first ~100k characters were covered, so appendix numbers may be missing.
- **[abstract]**: arXiv abstract page only.
- **[search-summary]**: secondary summary from a search engine; not verified against the paper.

Every number should be checked against the PDF before it is cited in a paper.

**Two comparison regimes.** Keep these apart; most of the apparent contradictions in the literature come from mixing them.
- **Iso-FLOP / fewer parameters (our case, the "A class").** Replace unique layers with loops: stored parameters go down and FLOPs stay the same. The comparison is against a non-looped model with the same FLOPs and more parameters.
- **Iso-parameter / more compute (the "B class").** Keep the parameters and add loops: FLOPs go up. The comparison is against the same model run without loops.

Looping almost always wins in the second regime. In the first it almost always loses a little on loss, and the open question is how much.

## Q1. Scaling-law evidence: what is one loop worth in parameters, and does looping help knowledge or only reasoning?

### Takeaway
At matched training FLOPs, a loop is worth well under one unique block.
- The best-fitted law gives r loops ≈ r^0.46 unique blocks: 4 loops ≈ 1.9 blocks and 8 loops ≈ 2.6 blocks.
- Laws that allow saturation find the gain bounded.
- So "fewer params + loops" loses validation loss to an iso-FLOP dense model. It beats an iso-parameter dense model.

Recurrence does not increase raw knowledge storage (~2 bits/param for both looped and non-looped models). Its benefits concentrate on reasoning, math and knowledge manipulation, with knowledge-heavy multiple-choice (MMLU) lagging. One exception: in the iso-parameter regime at small scale, extra loops also lift knowledge QA.

### Cited Findings

**Iso-depth scaling law** (Schwethelm, Rückert, Kaissis, arXiv 2604.21106 v3) [HTML-partial]
- Setup:
  - 116 pretraining runs of prelude-recur-coda models with r ∈ {1,2,4,8} at 20 effective layers, (prelude, coda) = (2,2).
  - Width d_model = 64s; FLOPs from 4.64e17 to 2.15e19.
  - Per-token FLOPs are held roughly flat while unique parameters shrink as r grows. This is exactly the "trade params for loops" regime. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- Law and fit:
  - L = E + A(N_once + r^φ N_rec)^−α + B·D^−β, with fitted φ = 0.46 (95% CI [0.41, 0.53], R² = 0.9972).
  - φ = 0 (loops worthless) fits at R² 0.9858; φ = 1 (loops = unique blocks) fits at 0.9552. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- What a loop is worth:
  - At r = 4 the shared block counts as ≈ 1.89 unique blocks (≈ 47% of full equivalence); at r = 8 as ≈ 2.6.
  - Headline example: a 410M looped model at r = 4 performs on par with a 580M non-looped model, but costs the training compute of a 1B non-looped model. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- Gap to the baseline:
  - The authors' summary: "replacing unique blocks with shared recurrences increases validation loss at matched training compute."
  - Compute-optimal loss trails the baseline by 0.03–0.06 nats at r = 2, 0.05–0.08 at r = 4 and 0.09–0.12 at r = 8.
  - A 47B-token extrapolation run at r = 4 still trails by 0.061 nats. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- What moves φ:
  - Truncated BPTT lowers φ to 0.38; hyperconnections raise it to 0.65.
  - So architecture tricks change how much a loop is worth. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- Downstream (Appendix H, by the fetch summary):
  - Parametric-knowledge tasks follow the validation-loss ordering, i.e. looped models are worse there.
  - Reading comprehension and compositional symbolic tasks close the gap.
  - Reasoning primitives and math word problems show no above-noise architectural signal at this (small) scale.
  - The authors say the link between φ and reasoning at scale is "empirically untested." — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)

**Loop Scaling Laws for looped MoE** (Yanbei Chen, Anirudh Goyal, Raghuraman Krishnamoorthi, arXiv 2609.40316) [HTML-partial]
- The effective-parameter mapping is bounded: N_eff(R,m) = N_act + κ1(m)·N_loop·(1 − e^(−(R−1)/κ2(m))), where m = N_act/N_total.
  - The asymptotic multiplier is 1 + κ1(m)·N_loop/N_act.
  - Higher sparsity raises the asymptote and delays saturation.
  - The fitted constants were not in the portion read. — [arXiv 2609.40316](https://arxiv.org/html/2609.40316v1)
- The authors note that a linear R→params mapping overestimates the gain, and a power law is "overly optimistic beyond the fitted range". This comes from the search summary of the abstract. — [arXiv 2609.40316](https://arxiv.org/abs/2609.40316)
- Abstract headline numbers:
  - Recurrence gives "~2x total-parameter efficiency on reasoning"; sparsity gives "~3x active-parameter efficiency".
  - At trillion-token scale, a looped MoE with law-derived recurrence "matches a ~2x larger non-looped MoE on the reasoning benchmarks" at matched training compute.
  - Concretely: ~3T tokens for 0.3B-active/1.3B-total LoopMoE vs ~6T tokens for a 0.6B-active/2.9B-total MoE, both at ~1.5e22 FLOPs. — [arXiv 2609.40316](https://arxiv.org/abs/2609.40316); [HTML](https://arxiv.org/html/2609.40316v1)
- Iso-parameter regime (0.3B LoopMoE, R = 1 → 5, inference compute 0.4× → 1.8× of the baseline):
  - Reasoning: GSM8K 10.5 → 41.2, BBH 18.6 → 31.8.
  - Knowledge: MMLU 29.2 → 42.2, TriviaQA 18.2 → 27.0, NaturalQuestions 5.7 → 9.9.
  - Every listed benchmark improved. — [arXiv 2609.40316](https://arxiv.org/html/2609.40316v1)
- Scales: 0.3B, 0.6B and 1.0B active; 100–500B tokens; R up to 8 in the fits. — [arXiv 2609.40316](https://arxiv.org/html/2609.40316v1)

**Truncate or Not?** (Xiong et al., incl. Ping Luo, Zhuoran Yang, Xihui Liu; arXiv 2610.26030) [abstract]
- About 600 runs; a unified law with effective parameters.
- When model size is free, "two fully trained loops" is the best looped configuration. It reaches lower validation loss than the compute-optimal non-looped model with "about 27% fewer non-embedding parameters and only 8% more training compute."
- Full BPTT through fewer loops beats truncated BPTT at equal compute.
- Per the search summary, each fully trained loop adds effective parameters with diminishing returns toward a finite ceiling. — [arXiv 2610.26030](https://arxiv.org/abs/2610.26030)

**SMELT** (Tsinghua / ByteDance Seed / M-A-P / TokenWave.AI; arXiv 2609.01343) [HTML-partial]
- Compute-matched looped MoE. It loops the middle 50% of layers twice, narrows the hidden dimension and adds experts.
- Each pair is matched on per-token FLOPs, total params and KV cache, at four scales (100M–1.6B active, up to 54B total).
- SMELT reaches lower loss than the baseline at every scale and sparsity.
  - Frontier compute saving: 6.8–10.0% at 1e20 FLOPs and 14.7–18.0% at 1e21 FLOPs.
  - Downstream: wins 96/96 pairs on DCLM Completion, 83/96 on DCLM Core, and 29 of 30 MMLU pairs.
- See Q2 for why this matters to us. — [arXiv 2609.01343](https://arxiv.org/html/2609.01343v1)

**How to Loop Your Transformer** (Ekbote, Pagnoni, Sachan, Bhosale, Lewis et al., Meta; arXiv 2610.40325) [abstract]
- Dense models up to 1B params, 155B tokens, 1.07e21 FLOPs, up to 32 loops.
- Looping the full transformer gives the best quality at a fixed parameter budget; looping a middle block gives better returns when training FLOPs are constrained.
- Gains "eventually saturate, reverse, or become unstable."
- Per-loop low-rank adapters help more as loops increase.
- No loops-to-params figure in the abstract. — [arXiv 2610.40325](https://arxiv.org/abs/2610.40325)

**Ouro** (arXiv 2510.25741) [HTML-partial]
- Knowledge capacity: "approximately 2 bits per parameter for both looped and non-looped models." Recurrence does not increase storage but "dramatically enhances knowledge manipulation" (fact composition, multi-hop). — [arXiv 2510.25741](https://arxiv.org/html/2510.25741v1)
- Ouro-1.4B (4 steps) vs Qwen3-4B base. Note the training budgets differ: Ouro uses 7.7T tokens.
  - Ouro higher: GSM8K 78.92 vs 72.86, MATH500 82.40 vs 59.60, BBH 71.02 vs 70.95.
  - Ouro lower: MMLU 67.35 vs 73.19, MMLU-Pro 48.62 vs 51.40, HumanEval 74.40 vs 77.40. — [arXiv 2510.25741](https://arxiv.org/html/2510.25741v1)
- Ouro-2.6B (4 steps) vs Qwen3-8B.
  - Ouro higher: MATH500 90.85 vs 62.30, BBH 80.46 vs 77.65, MMLU-Pro 55.73 vs 53.72.
  - Ouro lower: MMLU 74.60 vs 76.63, GSM8K 81.58 vs 83.09, HumanEval 78.70 vs 84.80. — [arXiv 2510.25741](https://arxiv.org/html/2510.25741v1)
- The abstract claims the 1.4B/2.6B models "match the results of up to 12B SOTA LLMs." — [arXiv 2510.25741](https://arxiv.org/abs/2510.25741)

**Saunshi et al., Reasoning with Latent Thoughts** (ICLR 2025, arXiv 2502.17416) [abstract]
- "A k-layer transformer looped L times nearly matches the performance of a kL-layer non-looped model" on synthetic reasoning tasks.
- "Many reasoning problems require a large depth but not necessarily many parameters."
- The paper reports a "dichotomy between reasoning and memorization."
- A secondary summary (arXiv 2609.19107) describes this as looping matching dense on reasoning but doing worse on memorization. — [arXiv 2502.17416](https://arxiv.org/abs/2502.17416); [search summary of 2609.19107](https://arxiv.org/pdf/2609.19107)

**Survey / meta-analysis** (preprints.org 202610.1404) [search-summary]
- Says depth scaling works up to the training depth but not beyond it at language-model scale. — [preprints.org](https://www.preprints.org/manuscript/202610.1404)

### Inferences
- **A rule of thumb for an iso-FLOP dense model.** In our regime (dense pretrain → fewer unique params, same FLOPs), the best-supported number is φ ≈ 0.46.
  - A layer run twice is worth ≈ 1.37 layers, not 2. Pruning 50% of a block and looping the rest ×2 should therefore act like a model with roughly 2/3 of the removed capacity restored, not all of it.
  - Hyperconnection-style tricks (φ ≈ 0.65) and per-loop LoRA push this up.
- **The headline wins are iso-parameter comparisons.** "Looped model matches 2× larger" (Loop MoE, Ouro) means extra loops on top of the same params, paid for with ~R× inference FLOPs.
- **Knowledge vs reasoning.** Knowledge/MC tasks (MMLU, TriviaQA-style) should be expected to track stored parameters.
  - Pruning width removes stored knowledge (~2 bits/param), and looping does not restore it.
  - Reasoning/math (GSM8K, MATH, BBH) is where looping can plausibly compensate.
  - This matches our observation: Commonsense barely drops, GSM8K drops 20 pts. The task that is hurt is also the one looping can help.
- **Conflicting knowledge results.** Loop MoE Table 2 shows knowledge QA rising with R at 0.3B active. The likely explanation is that extra compute improves retrieval/use of stored facts at tiny scale (MMLU 29 → 42 starts near chance). That is different from adding capacity. The report writer should present this as a real but scale-limited counterexample.
- **The 2-loop sweet spot.** Truncate-or-Not (two fully trained loops optimal) and SMELT (middle 50% ×2) both point to small R, which also keeps inference overhead low. Do not plan on R ≥ 4.

### Gaps
- No scaling-law study fits φ for models converted from a pretrained dense checkpoint. All the laws above are for from-scratch pretraining at ≤ ~2.4B active parameters. Whether φ is higher or lower after conversion is unknown.
- Fitted κ1/κ2/θ constants of the Loop MoE law, and the per-loop gain in Truncate-or-Not, were not in the parts read.
- The Parcae work (Prairie et al.), described by a search engine as "the first scaling laws for looped architectures," was not located or verified.
- I did not read Huginn (2502.05171), Mixture-of-Recursions, LOOM (2610.01153) or Hyperloop (2604.21254) in this pass. Their loop-vs-param equivalences are not covered here.

## Q2. Width vs depth: does looping compensate better for reduced width or for reduced depth?

### Takeaway
Direct evidence is thin, but it consistently says that looping substitutes for **depth**, not **width**.
- Compute-optimal looped models are **wider** than their non-looped counterparts.
- The one positive "narrower + loop" result (SMELT) restores total parameters through extra MoE experts.

For a model whose width has been pruned, the literature suggests looping alone will not recover lost capacity. Pairing a width cut with loops is only supported if the parameters are given back somewhere, e.g. experts or per-loop adapters.

### Cited Findings
- **Iso-depth law.** "Compute-optimal looped models favour wider widths than the baseline, despite having fewer unique parameters." The r = 4 extrapolation gap is partly a "width sub-optimality penalty." — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- **φ and width.** A higher φ (e.g. with hyperconnections, 0.65) moves the optimum toward narrower models. A lower φ (truncated BPTT, 0.38) moves it toward wider models.
  - So whether narrow-and-looped is viable depends on how much each loop is worth. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- **Parameter counts at fixed width** (search summary of the same paper): looped models have roughly 61%, 41% and 31% of the parameters of a same-width non-looped model at r = 2, 4, 8. — [arXiv 2604.21106 via search](https://arxiv.org/html/2604.21106)
- **SMELT.**
  - Design: narrow the hidden dimension, loop the middle 50% of layers ×2, increase the expert count to restore total params, and adjust heads/GQA to match KV cache.
  - Result: it beats the FLOPs/params/KV-matched baseline at all scales (100M–1.6B active).
  - This is the only positive "narrower + loops" result found, and it holds total params constant. — [arXiv 2609.01343](https://arxiv.org/html/2609.01343v1)
- **Loop MoE, memory vs compute.**
  - Under fixed compute, tight memory favours recurrence with fewer experts (e.g. 1.0B active, E = 8, R = 2 at 3 GB).
  - Looser memory favours sparsity with less recurrence (1.6B active, E = 16, R = 1 at 10 GB).
  - So looping is the right lever only when memory (stored params) is the binding constraint. — [arXiv 2609.40316](https://arxiv.org/html/2609.40316v1)
- **Saunshi et al.** The thesis is that reasoning needs "large depth but not necessarily many parameters." This frames looping as a depth substitute. — [arXiv 2502.17416](https://arxiv.org/abs/2502.17416)
- **From Growing to Looping** (arXiv 2602.16490) [search-summary]
  - Looped models improve reasoning under fixed parameter budgets and stay competitive under fixed inference budgets.
  - Depth-grown models reach similar or better reasoning with less training compute. — [arXiv 2602.16490](https://arxiv.org/html/2602.16490v1)
- **Recurrent Transformer** (arXiv 2604.21215) [search-summary]
  - Argues recurrence can trade depth for width: shallower recurrent models beat deeper parameter-matched baselines on C4, with lower KV cache and decode latency.
  - Different architecture (not weight-tied block looping), so not directly applicable. — [arXiv 2604.21215](https://arxiv.org/html/2604.21215)

### Inferences
- **Mechanism.** Looping re-applies the same d-dimensional maps, which adds sequential depth. It cannot enlarge the residual-stream dimension, the number of attention heads, or the FFN key-value memory (where facts are stored). Width pruning removes exactly those things.
- **What to expect.** Prune width (hidden dim, FFN width, experts) and then loop:
  - Knowledge/MC losses should be largely unrecoverable by loops.
  - Multi-step reasoning losses may be partly recoverable.
  - The "depth-pruned + loop" combination has better theoretical and empirical support than "width-pruned + loop".
- **The SMELT recipe for an MoE base.** If the base is MoE, the evidence-backed version of our plan is the reverse of naive expert pruning: narrow the hidden dim, keep or increase experts, loop the middle layers ×2. Cutting experts *and* looping goes against the Loop MoE finding that higher recurrence favours *more* experts under fixed memory.

### Gaps
- No paper was found that holds FLOPs fixed and directly compares "narrow + loops" vs "wide + fewer layers" for dense models; SMELT is MoE.
- No study isolates width pruning (as opposed to layer removal) followed by recurrence on a pretrained LLM.

## Q3. Pruned or distilled small models with recurrence added (test-time depth scaling of compressed models)

### Takeaway
There is one direct positive data point: **depth**-pruning plus a recurrent block in a 1.4B VLM, recovered with distillation. It got 23.3% fewer LM parameters and beat the unpruned baseline, mainly on reasoning.

Gains generally stop at the trained loop count; test-time extrapolation beyond it degrades (Ouro, survey). Layer pruning itself is known to damage sequential test-time scaling on reasoning while leaving knowledge tasks intact. That makes reasoning/generation the right place to measure loop recovery.

### Cited Findings
- **Retrofitting Recurrent VLMs from Pretrained Backbones** (Iyengar, Geiger, Kühne; arXiv 2610.22075) [abstract]
  - Base: TinyLLaVA-1.4B. Prunes layers (depth) from the LM backbone, then loops over a subset of the remaining layers.
  - A linear adapter merges the block output with the representations from earlier layers at each step.
  - Three-stage recovery: language-only pretraining → projector alignment → visual instruction tuning. Stages 1 and 3 distil from the unpruned model.
  - Result: "23.3% fewer language parameters" and "outperforms the unpruned baseline trained with the same recovery data." Gains are on "reasoning-oriented benchmarks"; basic visual understanding is on par.
  - The token budget is not stated in the abstract. A search summary adds that the fixed-recurrence model only works at its training depth, with no test-time scaling (not verified). — [arXiv 2610.22075](https://arxiv.org/abs/2610.22075)
- **When Fewer Layers Break More Chains** (arXiv 2510.22228) [search-summary]
  - Layer pruning of Qwen3-8B and s1.1-7B: even minimal layer removal can break sequential test-time scaling on reasoning, while knowledge tasks stay stable.
  - Pruned models fall into "repetitive looping deduction"; small fine-tuning does not fully recover. — [arXiv 2510.22228](https://arxiv.org/pdf/2510.22228)
- **Retrofitted Recurrence** (arXiv 2511.07384) [search-summary]: removing layers during conversion requires a "healing" phase to recover basic language modelling before task tuning. — [arXiv 2511.07384](https://arxiv.org/pdf/2511.07384)
- **Ouro beyond the trained loop count** (trained at T = 4) [HTML-partial]
  - Base: Ouro-1.4B MMLU 67.45 (T = 4) → 64.49 (T = 8).
  - Thinking: Ouro-1.4B-Thinking AIME24 65.00 → 38.67; Ouro-2.6B-Thinking OlympiadBench 76.44 → 39.26 at T = 8. — [arXiv 2510.25741](https://arxiv.org/html/2510.25741v1)
- **What Makes Recurrence Effective in Looped LMs?** (arXiv 2609.36636) [search-summary]: test-time depth gains are real but strongly task- and configuration-dependent, with diminishing returns. — [arXiv 2609.36636](https://arxiv.org/pdf/2609.36636)
- **Truncate or Not**: "two fully trained loops" is optimal when size is free, with 27% fewer non-embedding params than the compute-optimal dense model. This is the closest scaling-law analogue to "compress by ~25% and loop ×2", though from scratch. — [arXiv 2610.26030](https://arxiv.org/abs/2610.26030)

### Inferences
- **The compression target is plausible.** "~25% fewer params + loop + distillation beats an unpruned baseline on reasoning" now has two independent supports:
  - 2610.22075 (retrofitted, depth-pruned, VLM);
  - 2610.26030 (from-scratch law: 27% fewer params with two loops).
  Both rely on substantial recovery training and full-parameter updates, consistent with our survey's finding that light budgets fail.
- **No test-time loop extrapolation.** Do not sell "run more loops at test time"; train at the deployed loop count.
- **Evaluate on generation.** Pruning visibly damages generation/CoT (2510.22228), while MC scores hide it. The recovery from loops should be measured on GSM8K/MATH-type generation.

### Gaps
- No paper was found on **width**-pruned (Minitron-style hidden/FFN/head pruning) or **expert-pruned** LLMs with recurrence added afterwards.
- No paper was found on distilled small LLMs (e.g. Minitron, Llama-3.2-1B distilled) with recurrence retrofitted at inference only.
- 2610.22075's token budget and benchmark tables were not read.

## Q4. Inference cost realities: latency, throughput and KV cache of looping vs an equal-parameter or equal-FLOP non-looped model

### Takeaway
"Fewer params, same FLOPs" is only a deployment win in memory-bound regimes: small-batch decoding, edge devices, weight-memory-limited serving. There, weight bytes dominate, so fewer unique weights mean less HBM traffic per token.

But the default costs are real:
- A naive loop runs sequentially, so per-token latency grows ~linearly with loops.
- Each loop typically keeps its own KV cache, so KV memory grows ×R (Ouro found sharing prefill KV across steps cost >10 GSM8K points).

Mitigations exist (Parallel Loop Transformer, KV-sharing such as BeNice!) but each costs some quality or needs training. Compared with a non-looped model at equal *FLOPs*, a looped model saves only weight memory; compute, sequential depth and (unshared) KV cache are the same or worse.

### Cited Findings
- **Parallel Loop Transformer** (ByteDance Seed, arXiv 2510.24824) [search-summary]
  - In a vanilla looped transformer, per-token compute, wall-clock latency and KV cache all scale O(L) with loops.
  - PLT's cross-loop parallelism brings latency to ≈ one pass. KV sharing with the first loop reduces the cache to O(nd) "at the cost of a small accuracy drop". The full PLT uses sliding-window attention in non-first loops, giving O(nd + (L−1)wd).
  - Claim: "almost no extra latency or memory cost compared to a standard transformer." — [arXiv 2510.24824](https://arxiv.org/abs/2510.24824v1)
- **How to Loop Your Transformer** (Meta, 2610.40325) [abstract]
  - Looped transformers have a "decoding slowdown proportional to the number of loops."
  - The original PLT "does not consistently keep the quality gains of ordinary looping." The authors propose preserving and separately normalising the current-token embedding to fix this. — [arXiv 2610.40325](https://arxiv.org/abs/2610.40325)
- **NeurIPS 2026 next-latent-alignment paper** [search-summary]: PLTs show degraded absolute and per-loop performance relative to looped transformers; a small loop-boundary MLP recovers part of the gap. — [NeurIPS 2026](https://neurips.cc/virtual/2026/170062)
- **Ouro KV cache** [HTML-partial]: naively each recurrent step needs its own KV cache (4× memory for 4 steps); reusing caches across steps during prefill degraded GSM8K by more than 10 points. The decoding-phase KV discussion was cut off in the portion read. — [arXiv 2510.25741](https://arxiv.org/html/2510.25741v1)
- **BeNice!** (Prairie, Ryan, Berg-Kirkpatrick, Fu; arXiv 2610.31633) [abstract]
  - Each recurrence generates independent KV caches, "causing memory to grow linearly."
  - Post-training method: broadcast the final recurrence's KV into the first recurrence; stochastic depth in pretraining induces contractive dynamics.
  - Matches unshared validation perplexity.
  - In simulated low-memory long-context serving: up to +31.4% cache hit rate, +23.6% throughput and −83.6% p90 TTFT. — [arXiv 2610.31633](https://arxiv.org/abs/2610.31633)
- **FlashLoop** (arXiv 2609.29812) and **InfuseLoop** (arXiv 2611.22426) appeared in search as further inference-efficiency methods (lazy updates; parallel looped transformers). Not read. — [FlashLoop](https://arxiv.org/pdf/2609.29812); [InfuseLoop](https://arxiv.org/pdf/2611.22426)
- **SMELT** matches KV cache explicitly (via head size and GQA ratio, within 4%) because KV "determines the longest context a deployment can serve." In other words, the narrower looped model was not allowed a KV advantage or disadvantage. — [arXiv 2609.01343](https://arxiv.org/html/2609.01343v1)
- **Loop MoE** reports only relative inference compute: 0.4× (R = 1) to 1.8× (R = 5) of the non-looped baseline. Latency is left to future work. — [arXiv 2609.40316](https://arxiv.org/html/2609.40316v1)
- **Iso-depth law**: φ also predicts inference cost. Low φ pushes the compute optimum to wider models with higher per-token inference FLOPs; high φ pushes it to narrower, cheaper-to-serve models. — [arXiv 2604.21106](https://arxiv.org/html/2604.21106v3)
- **Already in our survey**: There Is No Free Loop measured ≈ 1.25× per-token latency and ≈ 0.8× throughput for ~1.25–1.29× FLOPs looping (iso-parameter). — [arXiv 2610.42030](https://arxiv.org/abs/2610.42030)

### Inferences
- **Our "prune then loop to the original FLOPs" model versus the original dense model:**
  - Same FLOPs and same sequential depth, so roughly the same compute-bound latency.
  - Fewer weight bytes, so faster memory-bound decode at small batch and less HBM for weights.
  - KV cache is the same as the original if each loop keeps its own cache, i.e. no KV saving even though params dropped.
  - A KV saving requires KV-sharing (BeNice!, PLT-style), which needs training and has a quality cost.
- **Pricing:** at large-batch serving (compute-bound) the looped-pruned model gives essentially no throughput gain over the original. Benefits show up in single-stream or edge decoding and in fitting a model onto smaller memory.
- **Versus a smaller non-looped model with the same params:** the looped model costs ~R× FLOPs and latency. It must clearly beat that smaller dense model on quality to justify itself; the No Free Loop result says it often does not at 4B+ under light training.

### Gaps
- No paper found with measured wall-clock latency/throughput of a looped model against an **iso-FLOP**, larger-parameter dense model across batch sizes (memory-bound vs compute-bound crossover). Most papers compare against the iso-parameter model or report FLOPs only.
- The PLT and FlashLoop numeric speed-ups were not verified from paper text.
- Ouro's decoding-phase KV-sharing result was not read.
