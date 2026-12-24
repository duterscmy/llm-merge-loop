# Direct prior work on "prune width (or sparsify), then loop depth" for pretrained LLMs

Research date: 2026-12-09. Scope: works that combine pruning of a pretrained model (structured width / heads / experts, and after the coordinator's scope change also unstructured / N:M sparsity) with looping / layer weight sharing. Works already covered in [05-survey-dense-to-loop.md](../05-survey-dense-to-loop.md) (RRT, Concertina, FoldGPT, DeltaLLM, Retrofitted Recurrence, LoopUS, UpLoop, No Free Loop, Ouroboros, Basis Sharing, MASA, etc.) are only mentioned where something new about them was checked.

Reading-depth legend used below: **[HTML]** = read the arXiv HTML full text via a fetch tool (numbers came through a summarising fetcher, so check against the PDF before quoting); **[ABS]** = read the arXiv abstract page only; **[SNIP]** = only search-engine snippet or secondary summary.

Caveat on the tools: the fetch tool summarises pages, and the awesome-loop list (about 258k characters) was read in two of three chunks (characters 0 to 200,000). The last ~58k characters were not read.

## Q1. Is there any paper that prunes WIDTH of a pretrained LLM and then applies layer recurrence / weight sharing (or the reverse order, or joint)?

### Takeaway
I found **no paper on a pretrained text LLM that prunes width (hidden / FFN channels / heads / experts) and then loops or shares layers**, in either order or jointly. Every pretrained-LLM "prune + loop" work I found prunes **whole layers**, not width. The closest are: (a) **RR-VLM (2610.22075)**: drop layers, then loop a block, on a 1.1B VLM language backbone, with an iso-parameter win over pruning without a loop. (b) **FoldGPT** (already in the survey): block removal plus grouped sharing. (c) **TinyLoop (2612.10823)** and **LoopPrune (2611.22757)**: diffusion transformers, not LLMs. (d) A recursive ViT for semantic communication (2606.00114) that combines width selection with recursion. As far as I can tell, the "width-prune then loop" combination for LLMs is open.

### Cited Findings

**Closest match: depth-prune, then loop, with an iso-parameter control (VLM language backbone)**
- **Retrofitting Recurrent Vision-Language Models from Pretrained Backbones (RR-VLM)**. Madhav Iyengar, Andreas Geiger, Hilde Kühne. arXiv 2610.22075, submitted 2026-10-15. Base: TinyLLaVA-1.4B (22-layer TinyLlama LM). [HTML] — [arXiv abs](https://arxiv.org/abs/2610.22075), [HTML](https://arxiv.org/html/2610.22075)
  - What is pruned: **layers only**. Six contiguous layers (4–9) are removed, following McLeish et al.'s Retrofitted Recurrence recipe. That leaves a 16-layer LM with a prelude/block/coda split of 4/8/4. **No width pruning.** — [HTML](https://arxiv.org/html/2610.22075)
  - Looping: the 8-layer block runs r=6 times (4+6×8+4 = 56 traversed layers per token). A linear adapter A(s,h)=W[s;h], W∈R^{H×2H} (8.4M params), combines the loop state with the prelude output. The initial state is Gaussian noise. — [HTML](https://arxiv.org/html/2610.22075)
  - Training: S0 is text-only recovery with the backbone trained, 60B tokens (7.5B for ablations; SlimPajama 85% / FineWeb-Edu 15%). S1 aligns the projector on 493k pairs. S2 is full instruction tuning on 660k samples. KD loss is (1−λ)CE + λτ²KL against the unpruned model as teacher (S0 λ=0.5, τ=2). — [HTML](https://arxiv.org/html/2610.22075)
  - Results (9-benchmark average): unpruned baseline with the same recovery data, 1.10B LM params: **55.80**. **Pruned, no loop**, 0.84B: **52.41**. **Pruned + looped (r=6)**, 0.84B: **58.13**. The LM has 23.3% fewer parameters (−18.1% for the whole VLM). — [HTML](https://arxiv.org/html/2610.22075)
  - Ablations at 7.5B tokens with matched 56-layer compute: layout 6/4/6 at r=11 scores 52.56; 4/6/4 at r=8 scores 54.15; 4/8/4 at r=6 scores 55.75. A larger looped block is better. With a fixed r=6 at training, test-time r=5 scores GQA 43.1 and r=8 scores 50.9, so performance is brittle off the trained depth. Training with sampled depth stays at 57.8–59.5 across r=2…16. — [HTML](https://arxiv.org/html/2610.22075)
  - Closeness: **partial**. It is the clearest published "prune → loop beats prune-only at the same parameter count" result. But the pruning is depth, not width. The looped model uses about 2.5× the per-token compute of the unpruned model (56 vs 22 layers), and the training budget is large (60B tokens).

**Depth-prune + share, LLM (already in survey, re-checked)**
- **FoldGPT: Simple and Effective Large Language Model Compression Scheme**. ByteDance, arXiv 2407.00928, July 2024. Learnable-gate block-importance removal, then grouped parameter sharing where each child block = parent weights × learnable scaling coefficients, with tail-layer distillation. It claims to be the first to combine block removal and parameter sharing. **No width pruning.** [SNIP] — [arXiv](https://arxiv.org/abs/2407.00928), [HTML](https://arxiv.org/html/2407.00928v1)
- Concertina (2611.18113) does **not** compare against or combine with width pruning or sparsity. Its only width-related mention is Minitron in related work ("prunes depth and width and recovers by distillation"). It explicitly contrasts itself: folding "keeps the forward FLOPs and the KV cache of the full-depth teacher rather than reducing them as width or depth pruning does." Its matched-size baselines are RRT 2.34B, FoldGPT 2.21B and a truncated dense model, all depth-oriented. [HTML] — [arXiv HTML](https://arxiv.org/html/2611.18113)

**Prune + loop outside LLMs**
- **TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs**. Bochong Zhang, Peng-Tao Jiang, Chengcheng Liu, Bo Li, Bin Li, Xuhui Fan, Chi-Man Pun, Xiaodong Cun. arXiv 2612.10823, 2026-12-07. Structured **depth** pruning of a pretrained DiT, then reuse of retained blocks with shared weights. A learned per-block loop count ("compute-aware loop allocation") reflects that blocks differ in how sensitive they are to repetition. Recovery uses intermediate-feature distillation from the frozen teacher. DiT-XL/2 parameters drop 49.6%, and FID-50K goes from 2.27 to 2.76 (ImageNet 256). Also evaluated on JiT and Qwen-Image. The abstract gives no width pruning and no pruned-only control. [ABS] — [arXiv](https://arxiv.org/abs/2612.10823)
- **Recursive Vision Transformer with Dynamic Depth and Width Adjustment for Resource-Efficient Image Semantic Communication**. Zhilong Zhang et al., arXiv 2606.00114, 2026-05-27. Combines a recursive structure ("iteratively refine… and reduce the parameter count") with "dynamic width adjustment" that "selectively preserves important neurons and attention heads". It reports 48.7% fewer parameters. The abstract does not say whether it starts from a pretrained model. It is a ViT for semantic communication, not an LLM. [ABS] — [arXiv](https://arxiv.org/abs/2606.00114)
- **LoopPrune: Recurrent Pruning for Looped Diffusion Transformers**. Weizhong Huang, Huaijia Kou, Yan Zhang, Fei Chao, Xiawu Zheng, Liujuan Cao (Xiamen Univ. group). arXiv 2611.22757, v1 2026-11-17, v3 2026-12-04. The reverse order: it **prunes an already-looped model**. It selects a structure shared across loop positions, reconstructs and compensates the shared weights, then recovers against a fixed dense teacher. At 30% structured parameter pruning, Looped-DiT B/16 keeps 93.14% of the dense 6-benchmark average (+9.49 over the best baseline). On SDXSv3, memory drops 34.4–44.6% and speed rises 1.46–1.74×. The abstract does not say whether the pruning is along width. [ABS] — [arXiv](https://arxiv.org/abs/2611.22757)

**Combining depth reduction with width pruning (no looping)**
- **Sliding-Window / Sliding Layer Merging** (arXiv 2502.19159; a later version appears at AAAI). It merges consecutive highly similar layers and reports that "combining depth pruning with width pruning" strengthens compression. It is about 1.654% better than LLM-Pruner on zero-shot tasks at 35% pruning of Vicuna-7B. This is layer merging plus width pruning **without** re-execution. [SNIP] — [arXiv HTML](https://arxiv.org/html/2502.19159v4)
- **MoP: Mixture of Pruners** (arXiv 2602.06127, Feb 2026). At each step it picks either a width-pruning step (AMP) or a single-layer removal. Joint width + depth, no sharing or looping. [SNIP] — [arXiv HTML](https://arxiv.org/html/2602.06127v2)
- **Pruning via Merging (MKA)** (arXiv 2406.16330). Manifold-alignment layer merging, 43.75% compression of Llama3-8B with a 2.82% MMLU drop. Merging, no looping. [SNIP] — [arXiv](https://arxiv.org/pdf/2406.16330)

**Other pretrained-to-loop works found in awesome-loop that drop or merge layers (no width pruning)**
- **CHERRY: Compressed Hierarchical Experts with Recurrent Representational Yield**. Dohyeon Kwon, Youngjin Park. arXiv 2606.31796, June 2026. It "collapses" a 48-layer stack into 6 unique blocks (heal-after-merge) that are reused recurrently with "MoEE fusion". A 227M compressed model reaches loss 2.934 vs 2.926 for a 566M dense model, and MoEE fusion reaches 2.789. The abstract is unusual (metacognition, Korean leaderboard claims) and does not name the base model. **Treat with caution.** [ABS] — [arXiv](https://arxiv.org/abs/2606.31796)
- Other prune-layers-then-loop or retrofit-a-recurrent-core works listed in awesome-loop, read only as list summaries [SNIP]: Retrofitting Recurrent Depth into a Pretrained LM (2608.11233, Qwen2.5-0.5B-Instruct split into prelude / tied recurrent / coda); Learning from Recurrence (2611.33468, OLMo-2-1B); Encode-Think-Decode (2510.07358, OLMo-2 1B); One Model, Two Paths (2610.33517); LoopRes (2611.31094). None prunes width. — [awesome-loop](https://github.com/sjy1203/awesome-loop)

### Inferences
- A pretrained LLM pipeline of "Minitron/LLM-Pruner/SliceGPT-style width pruning, then RRT/Concertina-style looping" does not appear in the literature I could find, including awesome-loop (~350 loop papers, about 78% of its text read) and targeted searches. That makes it a plausible novelty claim, but it is only one recombination step away from RR-VLM/Retrofitted Recurrence (depth prune → loop) and Minitron (width prune → distil). Reviewers will likely call it incremental unless iso-parameter and iso-FLOP wins are shown.
- In all positive "prune → loop" results (RR-VLM, TinyLoop, Retrofitted Recurrence), looping **adds compute** relative to the pruned model, and often relative to the original model (RR-VLM: 56 vs 22 layers). The gain is a parameters-for-FLOPs trade, which matches the advisor's framing. An honest evaluation needs an iso-FLOP control as well as an iso-parameter one.
- Width pruning reduces per-layer FLOPs while looping increases the number of layer executions. So "prune width by x, loop by 1/x" can in principle be FLOP-neutral and parameter-reducing. No paper measures this trade-off.

### Gaps
- I did not get full text for TinyLoop, LoopPrune, CHERRY or the recursive ViT, so I could not confirm whether any of them has a hidden width-pruning component or a pruned-only control.
- The last ~58k characters of awesome-loop were not read.
- I did not run Google Scholar "cited by" on RRT, Minitron, LLM-Pruner or SliceGPT, because there is no Scholar API access in this environment. The searches here are web and arXiv only.
- No OpenReview-specific search (ICLR 2027 submissions, which would be public around now) was done.

## Q2. Compression methods that combine "fewer unique parameters" (sharing / recursion) with "smaller width": Minitron + recursion, MatFormer + recursion, MoR from pretrained, MoE expert sharing

### Takeaway
I found nothing that builds a recursive model from a width-pruned or Minitron-distilled LLM, and nothing that combines MatFormer / elastic width with recursion for LLMs. Mixture-of-Recursions only mentions uptraining from pretrained checkpoints as an option. The richest adjacent area is **MoE**. Several 2026 works reduce unique expert parameters by **sharing or tying experts across layers**, and one (ConMoE) explicitly replaces pruned experts with experts reused from neighbouring layers. That is the MoE analogue of "prune, then share across depth".

### Cited Findings
- **Minitron** (Compact Language Models via Pruning and Knowledge Distillation, NVIDIA, arXiv 2407.14679, NeurIPS 2024; and "LLM Pruning and Distillation in Practice: The Minitron Approach", arXiv 2408.11796). It width/depth-prunes Nemotron-4 15B to 8B and then 4B with distillation. Width pruning beats depth pruning **after retraining**. No sharing or looping. [SNIP] — [2407.14679](https://arxiv.org/html/2407.14679), [2408.11796](https://arxiv.org/pdf/2408.11796v4)
- **Mixture-of-Recursions** (arXiv 2507.10524, NeurIPS 2025) is trained from scratch. It names uptraining from existing pretrained checkpoints as a possible way to cut cost. I could not confirm the details of its "uptraining" table from the search snippet. No pruning. [SNIP] — [arXiv](https://arxiv.org/html/2507.10524v1), [code](https://github.com/raymin0223/mixture_of_recursions)
- **LoopFormer: Elastic-Depth Looped Transformers** (arXiv 2602.11451) is the only "elastic" entry in awesome-loop, and it is elastic **depth**, not width. [SNIP] — [awesome-loop](https://github.com/sjy1203/awesome-loop)
- **ConMoE: Expert-Pool Consolidation via Prototype Reassignment for MoE Compression**. Yilun Yao, Jiaming Pan, Elsie Dai, Peizhuang Cong, Yaoming Li, Tong Yang (Peking Univ.). arXiv 2605.29350, 2026-05-28. [HTML]
  - Method: keeps a subset of pretrained experts as "prototypes" and remaps every expert slot to a prototype, which may sit in a **neighbouring layer** (scope = 1, 2, 4, 8, 16 layers). Routers are unchanged. It is train-free and one-shot, calibrated on 128 examples per task. — [HTML](https://arxiv.org/html/2605.29350v1)
  - Bases: Qwen3-30B-A3B, DeepSeek-MoE-16B-base, OLMoE-1B-7B-0125. 25% / 50% logical routed-expert reduction. — [HTML](https://arxiv.org/html/2605.29350v1)
  - 6-task averages, ConMoE vs best pruning baseline: DeepSeek 25% 0.691 vs REAP 0.681; DeepSeek 50% 0.651 vs 0.642; OLMoE 25% 0.676 vs 0.669; OLMoE 50% 0.540 vs 0.545; **Qwen3-30B-A3B 25% 0.751 vs frequency pruning 0.754; 50% 0.717 vs 0.733**. On Qwen3, cross-layer reuse loses to plain expert pruning. — [HTML](https://arxiv.org/html/2605.29350v1)
  - Scope 1/2/4 perform similarly; scope 8/16 "degrade all tasks". 50.4% of Qwen3 routed experts have a nearest neighbour in another layer within a 4-layer scope. — [HTML](https://arxiv.org/html/2605.29350v1)
  - Closeness: **partial (MoE analogue)**. It prunes experts and shares across depth, but it shares individual experts, not whole layers, and does not re-execute layers.
- **Tying the Loop: Tied Expert Layers in MoE Language Models**. arXiv 2606.16825, 2026-06-15. The fetched abstract page lists Martin Jaggi; the repo is epfml/looped-moe, so the author list may be incomplete. It shares expert parameters across consecutive layers while keeping per-layer routing and attention, and claims "almost 2x" lower memory at "virtually no degradation" on OLMoE, Qwen3 and DeepSeek-style MoEs. The abstract does not say whether it converts pretrained checkpoints, and gives no expert-pruning comparison. [ABS] — [arXiv](https://arxiv.org/abs/2606.16825)
- **Mixture of Universal Experts (MoUE)**. Yilong Chen et al. (Baidu / CAS), arXiv 2603.04971, 2026-03-05. A single expert pool reused across layers ("depth-width transformation"). "Progressive conversion of existing MoE checkpoints yields gains of up to 4.2%." The abstract does not give the conversion method or budget. Its goal is virtual width at a fixed budget, not compression. [ABS] — [arXiv](https://arxiv.org/abs/2603.04971)
- Other cross-layer expert sharing work, from awesome-loop list summaries only [SNIP]: Meta Expert (2610.27598, matches vanilla MoE with 70–80% of experts); ReXMoE (2510.17483, routers reuse adjacent-layer experts); MoRE (2609.18176, expert pools shared across adjacent-layer groups); Intern-S2-Mobius (2608.14290, built from Qwen3.5-35B with one global FFN memory shared across layers). — [awesome-loop](https://github.com/sjy1203/awesome-loop)
- Plain MoE expert pruning on Qwen3 for comparison [SNIP]: MoRA (2610.00367, 25%/50% routed experts removed, pruned experts approximated by an affine-transformed retained proxy); PRIME (2610.13982, on Qwen3-30B-A3B 73% of removed experts merged and 27% pruned); OMP-MoE (2609.31631, 0.643 at 50% on Qwen3-30B-A3B). — [MoRA](https://arxiv.org/html/2610.00367v1), [PRIME](https://arxiv.org/pdf/2610.13982), [OMP-MoE](https://arxiv.org/html/2609.31631)

### Inferences
- For MoE, "prune experts, then share or reuse across depth" is already being explored at the **expert** granularity (ConMoE, Tying the Loop, MoUE, MoRE). A proposal to prune experts and then loop whole MoE layers would need to be positioned against these. ConMoE's Qwen3-30B-A3B result, where cross-layer reuse is slightly worse than frequency pruning, is a cautionary data point for the advisor's MoE variant.
- For dense models, nobody has started an RRT/Concertina-style fold from a Minitron/Sheared-LLaMA-style narrowed model. Concertina's own text frames width pruning as a *different* operating point (reduces FLOPs and KV) rather than a complement.

### Gaps
- I could not confirm whether "Tying the Loop" or MoUE start from pretrained checkpoints with any expert pruning first. That needs full text.
- I found no MatFormer + recursion, SliceGPT + sharing, or Dobi-SVD + sharing combination. Basis Sharing and MASA (already in the survey) share decomposed bases, not whole layers, and do not re-execute layers.

## Q3. Iso-parameter comparisons: pruned-narrow-but-looped vs pruned-without-loop vs layer-dropped

### Takeaway
No iso-parameter comparison exists for **width-pruned + looped** LLMs. The only clean iso-parameter "prune + loop vs prune-only" comparison I found is RR-VLM (depth-pruned). There, looping gives +5.7 points over the same pruned model without a loop and beats the unpruned model trained on the same recovery data. Concertina gives the iso-parameter "folded vs truncated dense" comparison already in the survey.

### Cited Findings
- RR-VLM, 0.84B LM: pruned-no-loop 52.41 vs pruned+loop(r=6) 58.13 vs unpruned 1.10B 55.80 (same recovery data, 9-benchmark average). Looping costs 56 vs 16 layer executions per token, so it is not iso-FLOP. — [HTML](https://arxiv.org/html/2610.22075)
- Concertina (from the survey): truncated dense at about half depth reaches GSM8K 0.017 vs folded 0.718 at matched training. Folding keeps teacher FLOPs and KV cache. — [arXiv HTML](https://arxiv.org/html/2611.18113)
- Minitron: width-pruned beats depth-pruned at the same parameter count after distillation. This suggests width pruning is the stronger "no loop" baseline that any prune-then-loop method must beat. [SNIP] — [2408.11796](https://arxiv.org/pdf/2408.11796v4)
- RRT (secondary characterisation): recurrent models do better at matched parameters but worse at matched FLOPs. [SNIP] — [RRT](https://arxiv.org/abs/2410.20672)
- Negative context for layer pruning in generation: pruned models recover classification more readily than generative reasoning (arXiv 2602.01997). Layer pruning induces repetitive loops in reasoning traces (arXiv 2510.22228, COLM 2026). [SNIP] — [2602.01997](https://arxiv.org/html/2602.01997v5), [2510.22228](https://arxiv.org/pdf/2510.22228)

### Inferences
- The experiment that would be novel and decisive is a 3×(budget) grid at matched unique parameters on Qwen3-8B / Llama-2-7B:
  1. width-pruned only (Minitron-style);
  2. layer-dropped only (ShortGPT-style);
  3. width-pruned + looped (proposed);
  4. layer-dropped + looped (RR-VLM / Retrofitted Recurrence style).

  It should report both iso-parameter and iso-FLOP views and use generative metrics (GSM8K), not only multiple-choice tasks.
- Our earlier finding that merge/drop + loop gives no gain at about 0.5M tokens is consistent with the literature: every positive prune+loop result uses billions of tokens (RR-VLM 7.5B–60B).

### Gaps
- No source reports a width-pruned + looped model, so no numbers exist for this cell.
- I could not verify RRT's exact iso-FLOP statement beyond the search snippet.

## Q4 (scope extension). Unstructured / N:M sparsity combined with sharing or looping; sparse masks or deltas on shared weights; pruning the shared weights of a looped model

### Takeaway
I found **no LLM work** that applies SparseGPT/Wanda/N:M sparsity and then loops or shares layers. I also found none that relaxes RRT with per-loop **sparse masks or sparse deltas** instead of LoRA. The idea "one shared weight, different binary masks per layer or pass" exists in older non-LLM or PEFT contexts: Parameter-Efficient Masking Networks (NeurIPS 2022), PROPETL (ACL 2023, masks over a shared PEFT module), and ELSA (CVPR-W 2024, nested N:M masks over one weight, but across sparsity levels, not layers). Pruning the shared block of an already-looped model has been studied only for diffusion transformers (LoopPrune, structured). Compression of looped LMs otherwise focuses on quantization.

### Cited Findings
- **Parameter-Efficient Masking Networks (PEMN)**. Yue Bai, Huan Wang, Xu Ma et al., NeurIPS 2022, arXiv 2210.06699. One fixed **random** weight prototype is repeated across layers, and different learned binary masks give each layer its function. Compression comes from storing a seed plus masks. Vision and small models, not pretrained LLMs. [SNIP] — [arXiv](https://arxiv.org/pdf/2210.06699), [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/file/427048354ac2db22d43149c51346bafd-Paper-Conference.pdf)
- **PROPETL ("One Network, Many Masks")**. arXiv 2305.17682, ACL 2023. Shares one parameter-efficient module (adapter / LoRA / prefix) across layers and tasks, with learned binary masks selecting a different subnetwork per layer. This is PEFT, not compression of backbone weights. [SNIP] — [arXiv](https://arxiv.org/abs/2305.17682v2)
- **ELSA: Exploiting Layer-wise N:M Sparsity for ViT Acceleration**. arXiv 2409.09708, CVPR 2024 workshop. One shared weight per linear module, with nested binary masks giving different N:M sparsity levels. Sharing is across sparsity configurations, not across layers. [SNIP] — [arXiv](https://arxiv.org/pdf/2409.09708)
- Super Tickets in pretrained LMs (arXiv 2105.12002) and BERT masking work learn masks over pretrained weights. Their sharing is across tasks, not layers. [SNIP] — [arXiv](https://arxiv.org/pdf/2105.12002v2.pdf)
- RRT's "relaxation" is LoRA only (rank 0 gives a pure recursive model). Searches for a sparse-delta or sparse-mask relaxation of RRT found nothing. Sparse adapters such as RoSA, SpIEL and SLoPe (N:M static masks, arXiv 2405.16325) exist but are not applied to looped models. [SNIP] — [RRT](https://arxiv.org/html/2410.20672v1), [SLoPe](https://arxiv.org/pdf/2405.16325)
- **LoopPrune** (2611.22757): prunes the **shared structure** of looped DiTs (structured, 30%, teacher-based recovery). Details are in Q1. [ABS] — [arXiv](https://arxiv.org/abs/2611.22757)
- Compression of looped LMs is otherwise about quantization. Examples: A Tilted Bowl Is Not a Slippery Slope (2609.39277, Kolawole … Virginia Smith, CMU; 8-bit final loops, more than 30 models from five families); LoopQuant (2610.16368); Loopy (2610.05265); LoopVQ and ResidualQuant (KV cache). [ABS for 2609.39277; SNIP for the others] — [2609.39277](https://arxiv.org/abs/2609.39277), [awesome-loop](https://github.com/sjy1203/awesome-loop)
- A general-pruning search returned "Compression Trinity" (2608.24070), which benchmarks SparseGPT/Wanda, quantization and low-rank on LLaMA/Gemma. It has no sharing. [SNIP] — [arXiv](https://arxiv.org/pdf/2608.24070)

### Inferences
- "Unstructured/N:M pruning → loop" has a structural tension. If each pass reuses the *same* sparse weight, sparsity only cuts parameters. If each pass uses a *different* mask over one shared dense weight (PEMN/PROPETL style), the per-pass difference is a mask. That resembles an RRT relaxation where the LoRA is replaced by a binary mask, and it costs about 1 bit per weight per pass in storage. This variant appears unexplored for pretrained LLMs and is arguably the most novel framing of the advisor's idea. Its weakness is that unstructured sparsity gives little real speedup on GPUs, and N:M (2:4) needs hardware support, while looping adds FLOPs.
- Initialising a mask-per-pass relaxation from two adjacent pretrained layers would be cheap to test training-free: shared weight = first layer, and the mask chosen to approximate the second layer. This is the analogue of the survey's suggested SVD residual experiment.

### Gaps
- No "Sharing-and-Masking" LLM paper with that name turned up. MaskLLM (learned N:M masks) has no per-layer-masks-over-shared-weights variant that I found.
- I did not search specifically for N:M sparse looped Transformers trained from scratch.

## Per-work summary table

| Work | Venue / id / date | Base | What is pruned | Looping / sharing | Budget | Key result | Closeness | Read |
|---|---|---|---|---|---|---|---|---|
| RR-VLM (Iyengar, Geiger, Kühne) | arXiv 2610.22075, Oct 2026 | TinyLLaVA-1.4B (TinyLlama 22L) | 6 layers (depth) | 4/8/4, 8-layer block ×6, linear adapter | 60B text tokens + 493k + 660k VLM samples, full params, KD | 58.13 (looped 0.84B) vs 52.41 (pruned) vs 55.80 (unpruned 1.10B) | Partial (depth, VLM) | HTML |
| TinyLoop | arXiv 2612.10823, Dec 2026 | DiT-XL/2, JiT, Qwen-Image | Blocks (depth) | Shared retained blocks, learned per-block loop counts | Feature KD; budget not in abstract | −49.6% params, FID 2.27→2.76 | Partial (depth, diffusion) | ABS |
| LoopPrune | arXiv 2611.22757, Nov 2026 | Looped DiTs, SDXSv3 | Structured 30% of shared weights | Prunes an already-looped model | Teacher-based recovery | 93.14% retained | Reverse order (diffusion) | ABS |
| FoldGPT | arXiv 2407.00928, Jul 2024 | LLMs (LLaMA family) | Blocks (depth) | Grouped sharing + scaling | Light fine-tuning + KD | Beats prior SOTA (no numbers checked) | Partial (depth) | SNIP |
| ConMoE | arXiv 2605.29350, May 2026 | Qwen3-30B-A3B, DS-MoE-16B, OLMoE | Experts | Pruned slots remapped to experts in neighbouring layers | Train-free | Qwen3 50%: 0.717 vs 0.733 for frequency pruning | Partial (MoE analogue) | HTML |
| Tying the Loop | arXiv 2606.16825, Jun 2026 | OLMoE, Qwen3, DeepSeek-style | none stated | Experts tied across consecutive layers | n/a | ~2× memory reduction, ~no loss | Tangential | ABS |
| MoUE | arXiv 2603.04971, Mar 2026 | MoE checkpoints | none stated | Single expert pool across layers | n/a | +4.2% from conversion | Tangential | ABS |
| Recursive ViT (sem-comm) | arXiv 2606.00114, May 2026 | ViT | Neurons / heads (width) | Recursive module reuse | n/a | −48.7% params | Width+recursion, but not an LLM | ABS |
| CHERRY | arXiv 2606.31796, Jun 2026 | unnamed | Layers merged 48→6 | Recurrent reuse + MoEE | n/a | 227M ≈ 566M dense loss | Partial, low credibility | ABS |
| PEMN / PROPETL / ELSA | NeurIPS'22 / ACL'23 / CVPR-W'24 | small models / PEFT / ViT | masks | One weight, per-layer (or per-level) masks | — | — | Tangential (mask-over-shared-weight idea) | SNIP |
| Sliding-window merging, MoP, MKA | 2502.19159, 2602.06127, 2406.16330 | Vicuna / LLaMA | Layers merged + width | No looping | — | e.g. +1.65% over LLM-Pruner @35% | Tangential | SNIP |
