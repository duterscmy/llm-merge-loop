# MoE Structured Pruning / Compression and MoE + Recurrence: Has "prune an MoE, then loop it" been done?

Research date: 2026-12-09. 15 tool calls (searches and fetches).

**Reading-depth legend** (applies to every entry):
- **[FT]**: full-text HTML fetched and summarized. Long pages were often cut at about 100k characters, so later sections and appendices may be missing.
- **[ABS]**: arXiv abstract page fetched.
- **[SNIP]**: search-result snippet or search-engine summary only. Not verified against the paper.
- **[BG]**: background knowledge from training data. Not fetched this session. The arXiv ids are ones I'm confident about, but the details should be checked before citing.

Several 2026 arXiv ids below (26xx.xxxxx) appeared only in search results. They resolved as real pages where fetched, but [SNIP]-only items were not opened.

---

## Q1. MoE expert pruning / merging / intra-expert compression: methods, how much can be removed, at what cost, with how much recovery; pruning vs merging

### Takeaway
One-shot, training-free expert pruning can remove about 25% of routed experts with small losses, and REAP still works at 50% on generative and coding tasks. For Qwen3-30B-A3B at 50%, REAP's code average drops from 0.558 to 0.541. Multiple-choice (MC) accuracy suffers much more, falling from 0.721 to 0.503. REAP (ICLR 2026) argues that pruning beats merging for generation because merging takes away the router's input-dependent control. Merging and SVD/subspace methods still do relatively well on MC and zero-shot benchmarks. With heavy recovery training (SlimQwen, 120B–400B tokens), a pruned MoE beats the same architecture trained from scratch, and no single one-shot expert-compression method stays best once recovery training is done.

### Cited Findings

**REAP (Cerebras), the current reference point [FT]**
- *REAP the Experts: Why Pruning Prevails for One-Shot MoE compression*, by Lasby, Lazarevich, Sinnadurai, Lie, Ioannou and Thangarasa. arXiv 2510.13999, Oct 2025; v2 Mar 2026; ICLR 2026. Code is at CerebrasResearch/reap, and Cerebras published REAP-pruned checkpoints on Hugging Face. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2); [GitHub](https://github.com/CerebrasResearch/reap); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10006871); [Cerebras blog](https://www.cerebras.ai/blog/reap)
- **Criterion:** each expert's saliency is its router gate value times the L2 norm of its output, averaged only over the tokens routed to it. The lowest-scoring experts in each layer are removed. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Models:** ERNIE-4.5-21B-A3B, Qwen3-30B-A3B, Mixtral-8x7B-Instruct, GLM-4.5-Air, Llama-4-Scout, Qwen3-Coder-480B-A35B and Kimi-K2-Instruct (W4A16). DeepSeek models appear only in related work. **Compression levels:** 25% and 50% of experts per layer. **Recovery training:** none; everything is one-shot. **Calibration:** 1,024 samples for models up to 110B, 12,228 for larger ones. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Qwen3-30B-A3B at 50% expert compression (128 to 64 routed experts per layer):**

  | Method | Code avg | WildBench | Math avg | MC avg |
  |---|---|---|---|---|
  | Original model | 0.558 | 0.811 | 0.887 | 0.721 |
  | REAP | 0.541 | 0.718 | 0.857 | 0.503 |
  | EAN | 0.530 | 0.702 | 0.864 | 0.493 |
  | Frequency | 0.452 | 0.677 | 0.865 | 0.483 |
  | M-SMoE | 0.397 | 0.725 | 0.831 | 0.451 |
  | HC-SMoE | 0.364 | 0.008 | 0.728 | 0.542 |

  M-SMoE edges REAP on WildBench, and HC-SMoE beats REAP on MC. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **GLM-4.5-Air at 50%:** code average is 0.580 for the original model, 0.515 for REAP, 0.419 for HC-SMoE and 0.284 for M-SMoE. MC average is 0.747 for the original, 0.554 for REAP and 0.564 for HC-SMoE. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Large models at 50%:** on Qwen3-Coder-480B, code average is 0.636 for the original, 0.619 for REAP and 0.010 for frequency pruning. On Kimi-K2 it is 0.631 for the original and 0.624 for REAP. At 25%, REAP on Kimi-K2 scores 0.640, slightly above the original. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Headline summary:** at 25% compression, the mean code-accuracy drop on smaller models is about 1.9% for REAP and more than 5% for merging. At 50% it is about 6.9% for REAP and more than 20% for merging. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Theory of why merging fails:** if two experts are merged under a summed gate, the router can only apply one fixed function where it previously chose a varying mix. The leftover error scales with Var[r(x)] (how much the router's mix varies across inputs) times the distance between the two experts. Pruning's error scales only with the removed expert's gate value. PCA shows merged models' outputs collapse toward the center, by up to about 100x in late layers of fine-grained MoEs. Merged models also produce more repetitive text. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Calibration domain matters a lot:** calibrating on C4 instead of code drove some code-compressed models to 0% accuracy. — [arXiv HTML v2](https://arxiv.org/html/2510.13999v2)
- **Follow-up, REAM** (Samsung SAIL Montreal): Router-weighted Expert Activation *Merging* builds on REAP but merges experts rather than removing them. — [arXiv 2604.04356](https://arxiv.org/pdf/2604.04356) [SNIP]

**Pruning plus heavy recovery training (closest to our "prune, then train" setting) [FT]**
- *SlimQwen: Exploring the Pruning and Distillation in Large MoE Model Pre-training* (Qwen Team, MBZUAI and KAUST; arXiv 2605.08738, May 2026). — [arXiv HTML](https://arxiv.org/html/2605.08738v1)
  - Compresses Qwen3-Next-80B-A3B (512 experts) to 23B-A2B, about 4x smaller, by pruning three things together:
    - **Depth:** drops the last 25% of layers (12 of 48). The authors find last-layer pruning best in both one-shot and continued-pretraining settings.
    - **Width:** hidden size from 2048 to 1536.
    - **Experts:** from 512 to 256, with 8 routed plus 1 shared active per token.
  - **Recovery budget:** 120B tokens for ablations and 400B for the expert-compression comparison. The progressive schedule uses 40B tokens in stage 1 and 360B in stage 2.
  - **Pruned init vs random init:** at 120B tokens with knowledge distillation (KD), the pruned initialization averages 73.45 versus 61.66 for random initialization. The teacher scores 82.68, so the pruned model recovers about 86.5%.
  - **Expert compression after recovery:** "no single one-shot method dominates after continued pretraining." Their "partial-preservation" merge helps: keep half the target experts intact and merge the rest into them.
  - **Sharing or looping:** none.

**2026 one-shot expert-pruning methods evaluated on Qwen3-30B-A3B [SNIP unless noted]**
- **MoRA** (arXiv 2610.00367): keeps 96 or 64 of Qwen3-30B-A3B's 128 routed experts (25% or 50% pruned). It learns router biases on C4 and keeps top-k unchanged. — [arXiv](https://arxiv.org/pdf/2610.00367)
- **OMP-MoE** (arXiv 2609.31631): treats experts as dictionary atoms for orthogonal matching pursuit and allocates the expert budget across layers by "water-filling." It reports Qwen3-30B-A3B keeping about 93.3% of baseline accuracy at 50% pruning. The snippet gives two different averages for that setting (0.597 and 0.643), so treat the number as unverified. — [arXiv](https://arxiv.org/html/2609.31631)
- **Dynamic expert pruning study** (arXiv 2609.25809): cuts Qwen3-30B-A3B from top-8 to top-3 active experts and keeps about 73.6% of the math and code reasoning score. Top-2 collapses to about 13.5%. Knowledge QA is much more robust. — [arXiv](https://arxiv.org/html/2609.25809)
- **Other 2026 methods** (titles and one-liners only): PRIME, unified pruning and merging with Qwen3-30B-A3B as main backbone ([arXiv 2610.13982](https://arxiv.org/pdf/2610.13982)); AIMER, calibration-free task-agnostic pruning ([arXiv 2603.18492](https://arxiv.org/pdf/2603.18492)); "How to Score Experts for One-Shot MoE Expert Pruning" ([arXiv 2606.15716](https://arxiv.org/pdf/2606.15716)); FlexMoE, one-for-all multi-budget pruning ([arXiv 2606.27866](https://arxiv.org/pdf/2606.27866)); "Half the Experts, All the Code", domain pruning on Qwen3.6-35B-A3B ([arXiv 2607.16721](https://arxiv.org/pdf/2607.16721)).
- **MoNE** (arXiv 2507.00390): replaces redundant experts with lightweight "novices" instead of deleting them. — [arXiv](https://arxiv.org/pdf/2507.00390) [SNIP]
- **MergeMoE** (arXiv 2510.14436): merges expert outputs, taking Qwen3-30B-A3B from about 30B to about 25B parameters. — [arXiv](https://arxiv.org/html/2510.14436v1) [SNIP]

**Merging, SVD and subspace methods [SNIP]**
- **Sub-MoE** (arXiv 2506.23266, AAAI): clusters experts, then runs a joint SVD that gives shared U matrices and merges the expert-specific V parts. Sub-MoE† adds activation-aware truncated SVD inside each expert. On Mixtral-8x7B it keeps 96% / 86% of zero-shot performance at 25% / 50% expert reduction. — [arXiv](https://arxiv.org/html/2506.23266v1); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/39464)
- **D²-MoE** (Gu et al., 2025; arXiv 2502.17298): extracts shared weights plus a truncation-aware, activation-weighted SVD of each expert's delta. — [arXiv](https://www.arxiv.org/pdf/2502.17298)
- **MoBE** (arXiv 2508.05257) states that SVD-based methods (D²-MoE, MoLAE) generally beat expert pruning but still lose substantial information. This is the opposite direction from REAP. MoBE measures mostly perplexity and zero-shot tasks, while REAP measures generation. — [arXiv](https://arxiv.org/html/2508.05257v1)
- **GS-MoE** (arXiv 2610.32009): training-free. Shares low-rank subspaces within groups of experts and uses Nyström-based neuron compression to shrink each expert's intermediate width. — [arXiv](https://arxiv.org/html/2610.32009)
- **Shared Low-rank Basis Factorization** for data-free MoE compression (arXiv 2610.09342). — [arXiv](https://arxiv.org/pdf/2610.09342)
- **MoE-I²** (Yang et al., EMNLP Findings 2024): inter-expert pruning followed by intra-expert low-rank decomposition. — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.612/)
- **"Towards Efficient MoE" / unified compression framework** (arXiv 2406.02500, TMLR 03/2025): Layer Drop and Block Drop remove whole MoE layers or transformer blocks. Reported on Mixtral-8x7B: 6.05x speedup, 77.1% less memory, more than 92% of performance kept. This is depth pruning of an MoE. — [arXiv](https://arxiv.org/pdf/2406.02500)

**Earlier methods [BG, not fetched this session; verify before citing]**
- **NAEE**, "Not All Experts are Equal" (Lu et al., ACL 2024; arXiv 2402.14800): post-training expert pruning on Mixtral 8x7B (8 to 6 or 4 experts per layer). It picks which experts to keep by enumerating combinations to minimize layer-output reconstruction error on calibration data, and adds dynamic expert skipping at inference. https://arxiv.org/abs/2402.14800
- **MC-SMoE** (Li et al., ICLR 2024; arXiv 2310.01334): groups experts using router logits, merges them weighted by usage frequency, then compresses the merged experts with low-rank plus sparse decomposition. It was evaluated mainly on task-fine-tuned Switch and Mixtral-style models; REAP's "M-SMoE" baseline is its merge step. https://arxiv.org/abs/2310.01334
- **HC-SMoE** (Chen et al., 2024; arXiv 2410.08589): retraining-free hierarchical clustering of experts by output similarity, then merging. Evaluated on Qwen1.5-MoE and Mixtral. https://arxiv.org/abs/2410.08589
- **MoE-Pruner** (Xie et al., 2024; arXiv 2410.12013): unstructured weight pruning inside experts, scored by weight times activation times router weight, followed by expert-wise knowledge-distillation recovery. https://arxiv.org/abs/2410.12013
- **EEP** (Liu et al., 2024; arXiv 2407.00945): gradient-free evolutionary search over expert pruning and merging. Evaluated on Mixtral. https://arxiv.org/abs/2407.00945
- **DEK:** I could not confirm the arXiv id or the details this session.

### Inferences
- **Safe expert-pruning ratio for our bases:**
  - **Qwen3-30B-A3B:** the evidence-backed "safe" one-shot ratio is about 25% of routed experts (128 to 96). At 50% (128 to 64), generation and code hold up with REAP, but MC and knowledge tasks lose 15–20 points, and REAP leaves them unrecovered.
  - **Mixtral (8 experts):** each removed expert is a large share of the layer, so it tolerates much less. NAEE's 8-to-6 setting is typical.
  - **Recovery:** with recovery training, much more aggressive multi-axis pruning becomes viable, but SlimQwen used 120B–400B tokens. That is a pretraining-scale budget, not a cheap recovery.
- **Pruning vs merging:** for a "prune, then loop" pipeline, pruning (REAP-style) is the better first stage if we care about generation. Merging and SVD methods leave nicer-looking perplexity and MC scores but damage routing diversity, which looping, re-routing the same experts on each pass, probably needs most. That last point is my inference, not tested anywhere.
- **Depth pruning of MoE already exists:** Layer Drop / Block Drop (2406.02500) and SlimQwen's last-layer drop. "Free layers, then reuse them by looping" is therefore a natural step that nobody in this set has taken.

### Gaps
- No verified OLMoE or DeepSeek-V2-Lite numbers for REAP. REAP does not evaluate DeepSeek. ConMoE ([2605.29350](https://arxiv.org/html/2605.29350v1)) covers OLMoE-1B-7B-0125 and Qwen3-30B-A3B, but I only saw a snippet.
- Exact NAEE, MC-SMoE, HC-SMoE, EEP and MoE-Pruner numbers were not re-fetched this session. DEK is unverified.
- Few papers report how much recovery fine-tuning undoes the MC/knowledge loss at 50% pruning; REAP is fully one-shot. SlimQwen is the main evidence point, at a very large token budget.

---

## Q2. MoE combined with recurrence, weight sharing or looping (MoEUT, MoR, SUT, looped MoE, cross-layer expert sharing, converting a pretrained MoE)

### Takeaway
Looped and shared-depth MoE became an active area in 2026. Examples include LoopMoE, Loop the Loopies, Foil ("How to Loop MoE"), LOOM, Expert Tying, MoRE, Meta Expert and Loop Scaling Laws. Almost all of them design the looped MoE before pretraining and train from scratch. They do not convert a trained MoE checkpoint. The only works found that apply recurrence or cross-layer sharing to an already-trained MoE are two:
- a training-free inference-time looping wrapper (2605.23872), which adds compute and removes nothing;
- ConMoE (2605.29350), post-hoc compression with limited cross-layer expert reuse but no re-execution of layers.

### Cited Findings

**Looped MoE trained from scratch, 2026 [ABS/FT]**
- **Loop the Loopies!** (Gao et al., IQuest Research; arXiv 2607.16051, Jul 2026) [FT, partial]. — [arXiv HTML v2](https://arxiv.org/html/2607.16051v2)
  - **Recipe:** start from a Qwen3-like 30B-A3B reference (48 layers, width 2048), halve the stored layers to 24 with 2 loop steps, and reinvest the memory savings into width and depth. The result is Loopie-20B-A2B (width 2304, 27 stored layers, 2 loops).
  - **Looping scheme:** "layer-loop," where each layer repeats before the next. Removing it substantially hurts scores.
  - **Training:** from scratch, with SmallInit and about 3.5T pretraining tokens. No pretrained checkpoint is converted and nothing is pruned.
  - **Results:**
    - Loopie-20B-A2B overtakes the compute-matched vanilla 30B-A3B after about 600B tokens.
    - Against Nemotron-3-Nano-30B-A3B (trained on 25T tokens): MMLU 81.28 vs 80.52, BBH 82.28 vs 68.76, IFEval 84.72 vs 77.05.
    - Against Qwen3-30B-A3B-Thinking: Qwen3 is higher on MMLU (85.83 vs 81.28). The fetch summary was inconsistent on the AIME comparisons, so don't quote those.
  - **Why it matters:** this is structurally the closest to "halve the layers, then loop" on a Qwen3-30B-A3B-shaped MoE, but the halving is architectural, not pruning of trained weights.
- **How to Loop MoE: Flatten the Experts, Untie the Attention ("Foil")** (Wang et al.; arXiv 2609.35751, Sep 2026) [ABS]. — [arXiv](https://arxiv.org/abs/2609.35751); code at github.com/SR-A-W/how-to-loop-moe
  - **Method:** keep expert parameters and per-token compute fixed. Halve the expert layers, double the experts per layer, double the passes, and give each pass its own attention while experts and routers stay shared.
  - **Results:** lower loss than the looped baseline at 20B tokens. At 100B tokens the most flattened variant is 0.012 nats better at equal parameters and compute, with downstream accuracy on par or better.
  - **Guidance:** routing confidence is a better health metric than load balance, and sparse looped MoEs should use more experts per layer and more passes.
  - **Relevance:** suggests that if we loop a pruned MoE, untying attention per pass (or LoRA-relaxing it) while sharing experts is the preferred design.
- **LOOM, "Looping Beyond Twice"** (He, Li, Chang, Meng, Yin, Liu; arXiv 2610.01153, Oct 2026) [ABS]. — [arXiv](https://arxiv.org/abs/2610.01153)
  - **Diagnosis:** two problems with looped MoE.
    - Hidden-state variance grows across loops.
    - Expert selection collapses, with routers picking the same experts on each loop.
  - **Fixes:** scaled residual updates, input-embedding re-injection at every loop, per-loop routers, and a "Looping Residual" that carries earlier outputs forward.
  - **Results:**
    - Models from 100M to 1.7B, stable at 9–12 loops.
    - 700M, near FLOP-matched: perplexity 18.36 to 16.54 at 5 loops.
    - 1.7B on 60B tokens, not FLOP-matched: perplexity 9.62 to 7.77 and zero-shot average 42.4% to 47.7% at 9 loops.
  - **Training origin:** not stated in the abstract.
- **Tying the Loop: Tied Expert Layers in MoE LMs** (Martin Jaggi; arXiv 2606.16825, Jun 2026) [ABS]. — [arXiv](https://arxiv.org/abs/2606.16825)
  - **Method:** "Expert Tying" shares expert parameters across consecutive layers. Routing and attention stay specific to each layer.
  - **Setting:** OLMoE-, Qwen3- and DeepSeek-style MoEs, in pretraining experiments.
  - **Result:** roughly 2x lower memory with "virtually no degradation."
  - **Relevance:** cross-layer expert sharing without re-execution. Not stated to be post-hoc.
- **MoRE: Mixture of Reused Experts** (arXiv 2609.18176) [SNIP]: adjacent layers share expert weights, while attention, routers and learned depth embeddings stay per layer (the embeddings condition each layer's input before routing). Trained from scratch. — [arXiv](https://arxiv.org/html/2609.18176v1)
- **Meta Expert: Cross-Layer Expert Sharing for Storage- and Retrieval-Efficient MoE** (arXiv 2610.27598) [SNIP]: one pool of experts shared across all layers, with variants using 2, 4 or 8 interleaved sub-pools. — [arXiv](https://arxiv.org/pdf/2610.27598)
- **Other looped-MoE titles** [SNIP]:
  - LoopMoE (arXiv 2606.04438): a 3B model with a 2-layer block run for 4 iterations, effective depth 12. — [arXiv](https://arxiv.org/html/2606.04438v1)
  - Scaling Laws for Looped Mixture of Experts (arXiv 2609.40316): joint scaling laws for recurrence and sparsity. — [arXiv](https://arxiv.org/pdf/2609.40316)
  - DuoMI: Dual Mutual Information Regularization for Expert Reuse in Looped Transformers (arXiv 2611.33952). — [arXiv](https://arxiv.org/pdf/2611.33952)

**Applying recurrence or sharing to a trained MoE checkpoint**
- **Training-Free Looped Transformers** (Chen, Li, Liang, Lao, Liu, UT Austin; arXiv 2605.23872, May 2026) [FT, partial]. — [arXiv HTML](https://arxiv.org/html/2605.23872v1)
  - **Method:** at inference, a frozen checkpoint loops a contiguous block of 4 mid-stack layers, using damped Runge–Kutta sub-steps.
  - **MoE handling:**
    - Re-routing on every pass ("block-mode") causes "routing thrash."
    - MoE models need "layer-mode," which computes the gate once and reuses the same expert mixture on every iteration.
  - **Gains are small:**
    - Qwen3-30B-A3B-Instruct, looping layers [22, 24]: CSQA +1.14, MMLU +0.79, GPQA-Main +0.22.
    - Qwen1.5-MoE-A2.7B: ARC-C +2.30.
    - DeepSeek-V2-Lite: ARC-C +0.85.
    - Gains on MLA-based MoEs (DeepSeek-V2-Lite, Moonlight) are "3–4x smaller."
  - **Pruning:** none. Layer deletion (ShortGPT) appears only as motivation.
  - **Relevance:** the only evidence found on looping our candidate MoE bases directly, and the only evidence on routing behaviour under re-execution.
- **ConMoE** (arXiv 2605.29350) [SNIP]: post-training MoE compression that keeps a subset of pretrained experts as "prototypes" and maps each original expert to one. Cross-layer reuse is allowed only within limited local ranges, because wide ranges cause depth mismatch and lose accuracy. Evaluated on Qwen3-30B-A3B and OLMoE-1B-7B-0125. — [arXiv HTML](https://arxiv.org/html/2605.29350v1); [arXiv PDF](https://arxiv.org/pdf/2605.29350)
- **Closing the Loop: Practical Training Recipes for Looped LMs** (arXiv 2610.00673) [SNIP]: converts a pretrained model into a looped one that reuses one decoder, but only on dense Qwen3-1.7B. — [arXiv](https://arxiv.org/pdf/2610.00673)
- **Teaching Pretrained LMs to Think Deeper with Retrofitted Recurrence** (arXiv 2511.07384) [SNIP title only]. — [arXiv](https://arxiv.org/pdf/2511.07384)
  - [BG, verify] My recollection: it builds a prelude / recurrent block / coda from a subset of a pretrained dense model's layers, dropping the others, then continues training with a recurrence curriculum. If so, it is a dense-model "remove layers, then loop" precedent.

**Foundational MoE + recurrence works [BG; ids confident, details unverified this session]**
- **SUT, Sparse Universal Transformer** (Tan, Shen, Chen, Courville, Gan; EMNLP 2023; arXiv 2310.07096): a Universal Transformer with sparse MoE attention and FFN plus stick-breaking dynamic halting. Trained from scratch. https://arxiv.org/abs/2310.07096
- **MoEUT, Mixture-of-Experts Universal Transformers** (Csordás, Irie, Schmidhuber, Potts, Manning; NeurIPS 2024; arXiv 2405.16039): a shared-layer Universal Transformer with σ-MoE FFNs and SwitchHead attention-experts, layer grouping and "peri-layernorm." It slightly beats parameter-matched dense transformers on language modelling. Trained from scratch. Looped-MoE papers cite it as showing that looped MoE can beat non-looped dense models ([2609.40316](https://arxiv.org/pdf/2609.40316) related work). https://arxiv.org/abs/2405.16039
- **MoR, Mixture-of-Recursions** (Bae et al.; NeurIPS 2025; arXiv 2507.10524): a shared recursion block with token-level routers that choose each token's recursion depth, plus recursion-wise KV caching. "Mixture" here means routing over depth, not FFN experts. Trained from scratch at 135M–1.7B. https://arxiv.org/abs/2507.10524
- **Relaxed Recursive Transformers** (Bae et al.; ICLR 2025; arXiv 2410.20672): converts pretrained dense LLMs (Gemma-1B, TinyLlama, Pythia) into recursive ones. Tied layers are initialized by stepwise selection or averaging of the original layers, depth-specific LoRA relaxes the tying, and the model is uptrained. Dense only, with no MoE. https://arxiv.org/abs/2410.20672

### Inferences
- **Design lessons for looping a pruned MoE**, consistent across independent groups:
  - Share experts and routers but untie or relax attention per pass (Foil; MoRE and Expert Tying keep attention per layer).
  - Re-routing across passes causes either collapse to the same experts (LOOM) or thrash (the training-free paper). Use per-loop routers, a frozen per-layer gate, or depth embeddings.
  - Layer-loop beats whole-stack loop for MoE (Loop the Loopies).
  - Re-inject the input or control residual variance for more than 2 loops (LOOM).
- **Cross-layer expert sharing needs locality:** both a post-hoc method (ConMoE: "wide scopes cause depth mismatch") and a from-scratch method (MoRE adds depth embeddings) report this. Looping a pruned MoE should therefore tie adjacent layers or include per-depth adapters.
- **MLA-based MoEs (DeepSeek-V2-Lite, Moonlight) gained 3–4x less** from training-free looping. This is weak evidence that DeepSeek-V2-Lite may be a harder base than Qwen3-30B-A3B or OLMoE.

### Gaps
- I did not read the full texts of Foil, LOOM, Expert Tying, LoopMoE, MoRE or Meta Expert. Whether any of them initializes from a pretrained MoE checkpoint is unconfirmed; the abstracts suggest from-scratch pretraining.
- I did not fetch the MoEUT, SUT or MoR texts this session; the details are from background knowledge.
- Whether ConMoE's prototype reassignment changes how many layers actually execute is unknown from the snippet. Probably not: it changes which weights are stored.

---

## Q3. Has anyone pruned experts or expert width and reinvested the freed budget into repeated layer execution or cross-layer shared experts? ("prune MoE then loop")

### Takeaway
I found no paper, as of 2026-12-09, that takes a trained MoE checkpoint, removes structure (experts, expert width or layers), and then re-executes shared layers or loops, with or without recovery training. The parts exist separately:
- One-shot expert pruning: REAP and 2026 follow-ups.
- Depth, width and expert pruning with continued pretraining: SlimQwen.
- Post-hoc cross-layer expert consolidation without looping: ConMoE.
- Training-free looping of frozen MoEs without pruning: 2605.23872.
- From-scratch looped MoEs that halve stored layers and reinvest the savings: Loop the Loopies, Foil.

The combination looks open, but the area is moving fast. Several closely related papers appeared between June and November 2026, so a fresh check before submission is essential.

### Cited Findings
How close each work is to "prune MoE, then loop", from closest to furthest:

| Work | Pretrained MoE input? | Removes structure? | Re-executes or shares layers? | Gap to our method |
|---|---|---|---|---|
| Loop the Loopies ([2607.16051](https://arxiv.org/html/2607.16051v2)) [FT] | No (from scratch) | Halves stored layers by design | Yes, 2 layer-loops | No pretrained weights or pruning; same "halve layers, reinvest" logic on a Qwen3-30B-A3B-shaped MoE |
| ConMoE ([2605.29350](https://arxiv.org/html/2605.29350v1)) [SNIP] | Yes (Qwen3-30B-A3B, OLMoE) | Yes, consolidates experts into prototypes | Cross-layer weight reuse only, no extra passes | No looping |
| Training-Free Looped Transformers ([2605.23872](https://arxiv.org/html/2605.23872v1)) [FT] | Yes (Qwen3-30B-A3B, DeepSeek-V2-Lite, Qwen1.5-MoE) | No | Yes, loops 4 mid layers at inference | No pruning, no training; small gains |
| SlimQwen ([2605.08738](https://arxiv.org/html/2605.08738v1)) [FT] | Yes (Qwen3-Next-80B-A3B) | Yes: depth, width, experts | No | No looping; shows pruned init beats from-scratch at 120B–400B tokens |
| Foil / How to Loop MoE ([2609.35751](https://arxiv.org/abs/2609.35751)) [ABS] | Not stated (likely no) | Halves expert layers by design | Yes | Design rules only |
| Expert Tying ([2606.16825](https://arxiv.org/abs/2606.16825)) [ABS], MoRE ([2609.18176](https://arxiv.org/html/2609.18176v1)), Meta Expert ([2610.27598](https://arxiv.org/pdf/2610.27598)) [SNIP] | Pretraining experiments | No | Cross-layer expert sharing, no extra passes | Not post-hoc, no looping |
| LOOM ([2610.01153](https://arxiv.org/abs/2610.01153)) [ABS], LoopMoE ([2606.04438](https://arxiv.org/html/2606.04438v1)) [SNIP] | Not stated (likely no) | No | Yes, up to 9–12 loops | Stability tricks only |
| REAP ([2510.13999](https://arxiv.org/html/2510.13999v2)) [FT], OMP-MoE, MoRA, etc. | Yes | Yes (experts) | No | Candidate first stage |

- Searches combining expert pruning with recursive or looped sharing turned up nothing that does both. Search summaries said so explicitly: "none of these results describe reusing the same MoE block across depth," and converting OLMoE or Qwen3-30B-A3B into a shared-layer looped model "appears to be an open gap." — searches over [GS-MoE](https://arxiv.org/html/2610.32009), [OMP-MoE](https://arxiv.org/pdf/2609.31631), [REAP](https://arxiv.org/pdf/2510.13999), [ConMoE](https://arxiv.org/pdf/2605.29350), [Closing the Loop](https://arxiv.org/pdf/2610.00673)

### Inferences
- **Novelty claim we can defend:** "structured pruning of a pretrained MoE (experts, expert width and/or layers) followed by conversion to a looped or shared-depth model with recovery training." The nearest prior work misses it on one axis each: Loop the Loopies has no pretrained weights; ConMoE and SlimQwen have no looping; the training-free looping paper has no pruning.
- **Baselines reviewers will expect:**
  - REAP-only pruning at the same parameter budget.
  - SlimQwen-style depth pruning plus continued pretraining at the same token budget.
  - Training-free looping on the unpruned model.
  - A from-scratch looped MoE (Loopie- or Foil-style) at matched compute, if feasible.
  - Expert Tying, MoRE or ConMoE-style sharing without extra passes.
- **Design guidance:**
  - Use a REAP-style pruning criterion, not merging, for generative quality.
  - Calibrate on in-domain data.
  - Loop adjacent or local layers.
  - Keep per-pass attention or LoRA relaxation.
  - Handle routing on repeated passes: either a frozen per-layer gate, as in the training-free paper, or per-loop routers or depth embeddings (LOOM, MoRE).
- **Budget expectation:** recovery may be expensive. SlimQwen needed 120B+ tokens for multi-axis pruning to reach about 86% of teacher performance. Relaxed Recursive Transformers ([BG]) needed tens of billions of uptraining tokens even for dense models.

### Gaps
- None of the 2026 from-scratch looped-MoE papers were read in full, so a section in one of them initializing from a pretrained MoE cannot be ruled out. Foil, LOOM and LoopMoE are the ones to check first.
- I found no arXiv listing past about 2611.xxxxx, so anything from late November or December 2026 is unchecked.
- I found no work that prunes expert *width* (intermediate size) and then loops. GS-MoE's Nyström width reduction ([2610.32009](https://arxiv.org/html/2610.32009)) is pruning only.
