# Ouro 预算实验 · 三个 findings 的证据（写论文用）

> 对应 Introduction 的三个 findings。每条列出：论文里的说法、现有证据、证据的状态和来源、还缺什么。
> **画图和写作用的精简数据在 `results/ouro-paper/findings-data/`（CSV + README，`experiments/ouro_findings_export.py` 生成）。**
> **F1-b、F1-c 出结果后更新到这里**（见每节末尾"待更新"，以及文末的更新记录）。实验编号和状态见 [00_status_and_plan.md](00_status_and_plan.md) 第 5 节。
>
> **结构（用户 2026-12-30 定）：** Finding 1、2 不涉及预算；预算只在 Finding 3 引入（引言开头仍一句话交代目标是有限预算推理）。
> 因此 Finding 1 改为不限预算（截到 16,384 词元）的比较：退出门 / 随机加深 / 固定 2、4 轮（F1-b、F1-c，已完成，只用 AIME24+25）；
> 1.2、1.3 的带预算比较移到 Finding 3 或附录。Finding 3 以 MATH-500 分难度（3.3）为主证据，跨基准（3.2）为补充。
>
> 通用约定：
> - 模型 Ouro-1.4B-Thinking；正确率是 5 个测试集（AIME24、AIME25、AMC23、MATH-500、OlympiadBench）的平均，合并口径只放附录；
> - 区间都是按题配对 bootstrap 的 95% 区间；区间跨 0 只写"没有显著差异"；
> - 预算 = 推理部分的串行轮数 S（每个词元的轮数之和）。真实成本按 batch 1 延迟计，见 [11-cost-accounting.md](11-cost-accounting.md)；
> - **"事后截断"**：motivation 的 32k 推理（题目不写预算，每题 AIME/AMC 16 次、其余 2 次，共 3,762 条/深度），
>   在截断点接上 `</think>` 强制作答，**作答深度和推理深度相同**；3 轮在非 2 的幂截断点上的值是对数插值。事后截断与真实预算运行差 <1 分。
>
> 主要来源：`results/ouro-paper/checks.json`（`experiments/ouro_paper_checks.py`）、`cost.json`（`experiments/ouro_cost.py`）、
> `task-depth.json` / `task-depth.png`（`experiments/ouro_task_depth.py`）。

## 实验设置一览（模型、数据、生成方式、CSV）

### 共用的三批原始数据

| 数据 | 模型 | 题目 | 生成方式 | 用在 |
|---|---|---|---|---|
| **A. motivation 推理**（不设预算） | Ouro-1.4B-Thinking（官方权重，未训练）固定 2 / 3 / 4 轮；Qwen3-1.7B（官方权重，thinking 模式，非循环参照） | 5 个测试集全集：AIME24 30 题、AIME25 30 题、AMC23 40 题（每题 16 次），MATH-500 500 题、OlympiadBench 581 题（每题 2 次），每个模型 3,762 条 | vLLM（`experiments/ouro_vllm.py sample`），题目不写预算，温度 0.7，最长 32,768 词元；在 512…32k 截断后接 `</think>`，用同一深度贪心作答（≤64 词元） | F1-b/F1-c 的固定深度对照、F2-a、F3-a/b/c |
| **B. 真实预算运行**（原模型 + 退出门） | Ouro-1.4B-Thinking，退出门 q = 0.2857（2–4 轮） | 5 个测试集全集，采样次数同上 | 自写解码（`experiments/ouro_depth_controller.py eval`），预算 4096 和 16384 串行轮数，题目写预算，温度 0.7，作答 4 轮 | F1-a、F3-d |
| **C. 不设预算的退出门 / 随机加深**（已完成） | Ouro-1.4B-Thinking；F1-b 用退出门 q = 0.2857，F1-c 每个词元以 0.38 的概率走 3 轮、否则 2 轮 | 只用 AIME24 + AIME25（60 题 × 4 次；MATH-500 用户 12-30 决定不跑）；记录在 `results/ouro-paper/f1-unbounded/` | 自写解码，题目不写预算（`--plain-prompt`），推理截到 16,384 词元后作答，作答 4 轮，温度 0.7（`scripts/slurm/ouro_unbounded_f1.sh`） | F1-b、F1-c |

- 题目文件：`results/ouro-controller/data/competition.json`（AIME24 0–29、AIME25 30–59、AMC23 60–99）、`broad.json`（MATH-500 0–499、OlympiadBench 500–1080）。
- MATH-500 难度标签：HuggingFaceH4/MATH-500，逐题核对 500/500 一致，存于 `results/ouro-paper/math500-levels.json`。
- 原始推理在集群 `$P/ouro/motivation/`（A）、`$P/ouro/rl-4096/test/base/` 和 `$P/ouro/test-16k/base/`（B）、`$P/ouro/unbounded/`（C）；评分后的中间结果在 `results/ouro-paper/`（`motivation-rows.json`、`checks.json`、`cost.json`、`task-depth.json`）。
- CSV 由 `experiments/ouro_findings_export.py` 生成，说明见 [findings-data/README.md](../../results/ouro-paper/findings-data/README.md)。

### 每个实验

| 编号 | 内容 | 模型 | 数据 | CSV |
|---|---|---|---|---|
| F1-a | 退出门下每个词元的深度分布 | 1.4B + 退出门 | B：5 个测试集，预算 4096 / 16384 | [`f1a_gate_depth_distribution.csv`](../../results/ouro-paper/findings-data/f1a_gate_depth_distribution.csv) |
| F1-b | 不设预算，退出门对固定 2 / 3 / 4 轮（截到 16,384 词元） | 1.4B + 退出门；对照为 1.4B 固定 2 / 3 / 4 轮 | C（退出门）+ A（固定深度在 16,384 处的截断），只用 AIME24+25，按题配对 | [`f1b_no_budget_16k_tokens.csv`](../../results/ouro-paper/findings-data/f1b_no_budget_16k_tokens.csv)、[`f1b_paired_diffs.csv`](../../results/ouro-paper/findings-data/f1b_paired_diffs.csv) |
| F1-c | 同平均深度的随机加深 | 1.4B 随机加深（平均 2.38 轮） | C，同上 | 同上 |
| F2-a | 截断后立即作答的正确率；截到 2k 已答对的比例；不设预算的长度 | 1.4B 固定 2 / 3 / 4 轮；Qwen3-1.7B | A：5 个测试集 | [`f2_accuracy_per_token_cut.csv`](../../results/ouro-paper/findings-data/f2_accuracy_per_token_cut.csv)、[`f2_already_right_share.csv`](../../results/ouro-paper/findings-data/f2_already_right_share.csv)、[`f2_unbounded_length.csv`](../../results/ouro-paper/findings-data/f2_unbounded_length.csv) |
| F3-a | 同等串行轮数下固定 2 / 3 / 4 轮的预算曲线 | 1.4B 固定 2 / 3 / 4 轮 | A：5 个测试集，预算 B 下 d 轮截在 B/d 词元 | [`f3a_fixed_depth_vs_budget_5bench.csv`](../../results/ouro-paper/findings-data/f3a_fixed_depth_vs_budget_5bench.csv)；对照真实运行：[`f3_posthoc_vs_real_budget.csv`](../../results/ouro-paper/findings-data/f3_posthoc_vs_real_budget.csv) |
| F3-b | 分基准的最优深度和长度 | 1.4B 固定 2 / 3 / 4 轮 | A：5 个测试集分开算 | [`f3b_per_benchmark_accuracy.csv`](../../results/ouro-paper/findings-data/f3b_per_benchmark_accuracy.csv)、[`f3b_per_benchmark_depth_gain.csv`](../../results/ouro-paper/findings-data/f3b_per_benchmark_depth_gain.csv)、[`f3b_per_benchmark_length.csv`](../../results/ouro-paper/findings-data/f3b_per_benchmark_length.csv) |
| F3-c | MATH-500 按难度分组（主证据） | 1.4B 固定 2 / 3 / 4 轮 | A：MATH-500 500 题 × 2 次，按难度分 1–2 / 3 / 4 / 5 级 | [`f3c_math500_level_accuracy.csv`](../../results/ouro-paper/findings-data/f3c_math500_level_accuracy.csv)、[`f3c_math500_level_depth_gain.csv`](../../results/ouro-paper/findings-data/f3c_math500_level_depth_gain.csv)、[`f3c_math500_L5_vs_L1-2.csv`](../../results/ouro-paper/findings-data/f3c_math500_L5_vs_L1-2.csv) |
| F3-d | 退出门对难度和任务不敏感 | 1.4B + 退出门 | B：5 个测试集，按基准和 MATH-500 难度分 | [`f3d_gate_depth_by_task.csv`](../../results/ouro-paper/findings-data/f3d_gate_depth_by_task.csv) |

## 总览

| Finding | 核心论断 | 现有证据 | 状态 | 待补 |
|---|---|---|---|---|
| 1 深度 | 大多数词元不需要全部轮数；退出门平均 2.4 轮，和固定 4 轮没有显著差异；随机加深明显更差 | 真实运行的深度分布；不设预算的退出门 / 随机加深 / 固定深度（AIME24+25） | **最终**（F1-b、F1-c 12-30 完成） | — |
| 2 长度 | 很多题远在模型停笔前就已解出 | 截断后立即作答的正确率 | **最终** | — |
| 3 取舍 | 多一轮就少写一些；最优分配随预算变，没有单一最优深度；随难度变 | 同等串行轮数下 2/3/4 轮对比；分基准、分难度；门控对难度不敏感 | 可以定稿：MATH-500 分难度为主证据（事后截断，与真实运行差 <1 分） | — |

---

## Finding 1：大多数词元不需要全部轮数

**论文说法（Introduction）：** *Most tokens do not need all the loops. Ouro comes with an exit gate ... With this gate, most tokens
stop early. For the same total number of loops, this is also more accurate than giving every token the same depth.*

**措辞提醒：**
- 门控规则规定最少 2 轮，所以写 "most tokens stop after two loops" 比 "stop early" 准确；
- 退出门是 Ouro 自带的，这里是**发现**，不是我们的贡献；
- "same total number of loops" 指串行轮数 S。

### 1.0 不设预算：退出门、随机加深、固定深度（F1-b、F1-c，最终；正文用这一节）

设置：原模型，题目不写预算，推理截到 16,384 词元后用 4 轮作答，温度 0.7。**只用 AIME24 + AIME25**（60 题；用户 12-30 决定不跑 MATH-500）。
退出门 q 0.2857；随机加深每个词元以 0.38 的概率走 3 轮（平均深度和退出门相同）；退出门和随机加深每题 4 次，固定深度取 motivation 推理在 16,384 处的截断（每题 16 次）。
按题配对 bootstrap，每个年份内重抽题目，取两年平均。数据：[`f1b_no_budget_16k_tokens.csv`](../../results/ouro-paper/findings-data/f1b_no_budget_16k_tokens.csv)、[`f1b_paired_diffs.csv`](../../results/ouro-paper/findings-data/f1b_paired_diffs.csv)。

| | AIME24 | AIME25 | 平均 | 每词元轮数 | 加深词元比例 | 平均长度 | 串行轮数 |
|---|---|---|---|---|---|---|---|
| 固定 2 轮 | 26.9 | 22.9 | 24.9 | 2 | 0% | 12,724 | 25,447 |
| 固定 3 轮 | 46.2 | 36.0 | 41.1 | 3 | 100% | 11,258 | 33,774 |
| 固定 4 轮 | 53.3 | 38.8 | 46.0 | 4 | 100% | 10,907 | 43,628 |
| **退出门（F1-b）** | 51.7 | 37.5 | **44.6** | 2.37 | 36.8% | 11,142 | 26,453 |
| 随机加深（F1-c） | 39.2 | 26.7 | 32.9 | 2.38 | 38.1% | 12,211 | 29,074 |

| 对比 | AIME24 | AIME25 | 两年平均 |
|---|---|---|---|
| 退出门 − 固定 4 轮 | −1.7 [−8.1, +5.2] | −1.2 [−7.5, +5.2] | −1.5 [−6.0, +3.1] |
| 退出门 − 固定 3 轮 | +5.4 [−1.0, +12.3] | +1.5 [−4.2, +7.7] | +3.4 [−0.8, +8.0] |
| 退出门 − 固定 2 轮 | **+24.8 [+15.8, +34.4]** | **+14.6 [+7.1, +22.9]** | **+19.7 [+13.8, +25.9]** |
| 随机加深 − 退出门 | **−12.5 [−23.3, −3.3]** | **−10.8 [−20.0, −2.5]** | **−11.7 [−18.8, −5.4]** |
| 随机加深 − 固定 4 轮 | **−14.2 [−21.7, −7.1]** | **−12.1 [−18.5, −5.6]** | **−13.1 [−18.2, −8.3]** |
| 随机加深 − 固定 2 轮 | **+12.3 [+3.5, +21.9]** | +3.8 [−2.5, +10.6] | **+8.0 [+2.7, +13.9]** |

（加粗为显著；其余区间含 0，没有显著差异。两个年份方向都一致，单年的区间更宽。）

- 退出门每个词元平均 2.37 轮，串行轮数比固定 4 轮少 39%，正确率和固定 4 轮没有显著差异；
- 同样的平均深度随机分配，比退出门低 11.7 分：**挑哪些词元加深才是关键**。
- 写法提醒：只有 60 道难题，区间宽，只能写"没有显著差异"，不能写"一样好"。AIME 是最难的一档；深度分布（1.1）覆盖全部 5 个测试集。

### 1.1 门控下每个词元的深度（真实运行，最终）

| 预算 | 平均每词元轮数 | 停在第 2 轮 | 走到第 3 轮及以上 | 走到第 4 轮 |
|---|---|---|---|---|
| 4096 | 2.40 | 60.2% | 39.8% | 0.6% |
| 16384 | 2.38 | 63.9% | 36.1% | 0.5% |

来源：`cost.json`（原模型 + 退出门 q 0.2857 的完整测试）。数据：[`f1a_gate_depth_distribution.csv`](../../results/ouro-paper/findings-data/f1a_gate_depth_distribution.csv)。

### 1.2 同等串行轮数下，退出门对固定深度（带预算：新结构下移到 Finding 3 或附录）

**(a) 真实预算运行（只有固定 2 轮可直接比）：**

| 预算 | 固定 2 轮 | 退出门 | 差（配对） |
|---|---|---|---|
| 4096 | 36.0 | 39.4 | +3.4 [+2.0, +4.9] |
| 16384 | 46.7 | 58.4 | +11.7（固定 2 轮是弱基线） |

**(b) 和该预算下最好的固定深度比**（固定深度来自事后截断曲线，按实际平均用量插值；`cost.json`）：

| 预算 | 最好的固定深度 | 退出门减它 |
|---|---|---|
| 4096 | 2 轮 | +4.1 [+2.7, +5.6] |
| 16384 | 3 轮 | +5.0 [+3.5, +6.5] |

事后截断和真实运行的对照：固定 2 轮 35.1 对 36.0（4096）、47.3 对 46.7（16k），固定 3 轮 35.1 对 34.3（4096），差别都在 1 分以内。

**延迟口径：** 门控有 KV 补算，按 batch 1 延迟算时，上面的领先在延迟/串行轮数之比 L/S 低于 1.30（4096）、1.48（16k）时保持；
实测 L/S ≈ 1.01（MI355X、batch 1、bf16；短推理 1.011，长推理 1.014，其中补算 0.6–0.9%、门控读出 0.4–0.5%），远低于打平点（[11-cost-accounting.md](11-cost-accounting.md)，`results/ouro-paper/latency-timing-{short,long}.json`）。

### 1.3 同等长度下，退出门不输固定 4 轮（插值；已由 1.0 取代，仅备查）

| 预算 | 退出门平均长度 | 退出门正确率 | 同长度下固定 2 / 3 / 4 轮（插值） |
|---|---|---|---|
| 4096 | 1,555 词元，2.40 轮/词元 | 39.4 | 31.9 / 37.1 / 37.4 |
| 16384 | 4,538 词元，2.38 轮/词元 | 58.4 | 42.9 / 52.6 / 54.4 |

即每个词元平均只用约 2.4 轮，正确率仍比同长度的固定 4 轮高 2.0、4.0 分。按平均长度插值，两边的长度分布不同，正文改用 F1-b。
来源：`checks.json` 的 "gate vs fixed depth at equal mean length"。

### 1.4 挑对词元才有用（早期试验；已由 1.0 的 F1-c 取代，仅备查）

- 现有只有早期试验（[03-pilot-no-training.md](03-pilot-no-training.md)）：373 道难题上，随机加深 52.4，熵规则 60.7。不是退出门，也不是完整测试集。
  早期试验和 F1-c 的区别：那次对照的是熵规则（不是退出门），只用 373 道筛过的难题，预算 4096，随机加深到 4 轮（18% 的词元）；F1-c 对照退出门，用完整 5 个测试集，不设预算（截到 16,384 词元），随机加深到 3 轮，平均深度和退出门相同（2.38 轮）。
- F1-c：不限预算下按退出门的平均深度随机加深（见下）。

### 待更新（Finding 1）

- [x] **F1-b、F1-c**：12-30 完成，只用 AIME24+25（MATH-500 用户决定不跑），结果见 1.0
- [x] 测速：实测 L/S ≈ 1.01，已填入 1.2（12-30）

---

## Finding 2：很多题远在模型停笔前就已解出

**论文说法：** *Many problems are solved long before the model stops writing. When we cut the reasoning early and ask for the answer right away,
the model is often already correct. ... Standard reasoning models behave in a similar way.*

### 2.1 截到 2k 词元时已经答对的比例（最终）

分母：截到 32k 时最终答对的推理；分子：其中在 2,048 词元截断处（或更早的截断点）已经答对的。

| 模型 | 5 个测试集平均 | 合并口径 | 不限预算的平均长度（5 个平均） |
|---|---|---|---|
| Ouro 2 轮 | 59.1% | 73.0% | 10,849 |
| Ouro 3 轮 | 59.2% | 71.4% | 8,852 |
| Ouro 4 轮 | **59.9%** | 70.6% | 8,478 |
| Qwen3-1.7B（普通模型） | 52.7% | 64.5% | 11,728 |

- 只看 2,048 截断点本身（不算更早的点），合并口径 Ouro 4 轮 69.2%、Qwen3 62.9%。
- 和 L1、s1、ThinkPrune 等工作的动机一致，论文里不当作新发现。

### 2.2 各截断点的正确率（事后截断，5 个测试集平均）

| 截断（词元） | 512 | 1k | 2k | 4k | 8k | 16k | 32k |
|---|---|---|---|---|---|---|---|
| Ouro 2 轮 | 17.0 | 27.0 | 35.1 | 42.1 | 47.3 | 50.4 | 51.1 |
| Ouro 3 轮 | 18.6 | 30.7 | 41.4 | 51.6 | 58.0 | 62.2 | 63.4 |
| Ouro 4 轮 | 18.3 | 29.8 | 42.5 | 53.5 | 60.0 | 65.3 | 66.1 |
| Qwen3-1.7B | 15.4 | 26.7 | 37.2 | 46.4 | 55.9 | 61.6 | 63.6 |

来源：`checks.json` 的 "motivation accuracy per cut" 和 "motivation lengths and early answers"。数据：[`f2_accuracy_per_token_cut.csv`](../../results/ouro-paper/findings-data/f2_accuracy_per_token_cut.csv)、[`f2_already_right_share.csv`](../../results/ouro-paper/findings-data/f2_already_right_share.csv)、[`f2_unbounded_length.csv`](../../results/ouro-paper/findings-data/f2_unbounded_length.csv)。

### 待更新（Finding 2）

- F2-b（画图）12-30 取消：数据见 `findings-data/f2_*.csv`，图由写作 agent 画

---

## Finding 3：深度和长度此消彼长，最优分配随预算和难度变化

**论文说法：** *Thinking deeper means writing less, and the best balance depends on the budget. ... When the budget is small, it is better
to use fewer loops and write longer. When the budget is large, it is better to use more loops on each token. No single depth works best
for every budget.*

**措辞提醒：** 4 轮只在 32k 才追平 3 轮、64k 才明显最好，写 "more loops" 可以，不要写 "all loops"。

### 3.1 同等串行轮数下的固定深度（初步）

事后截断：预算 B 下，d 轮的推理截在 B/d 个词元；* 为插值。5 个测试集平均（`checks.json`）：

| 串行轮数预算 | 2 轮 | 3 轮 | 4 轮 | 最优 |
|---|---|---|---|---|
| 2k | **27.0** | 23.6* | 18.3 | 2 轮 |
| 4k | **35.1** | **35.1*** | 29.8 | 2 轮 = 3 轮 |
| 8k | 42.1 | **45.6*** | 42.5 | 3 轮 |
| 16k | 47.3 | **54.3*** | 53.5 | 3 轮 |
| 32k | 50.4 | 59.8* | **60.0** | 3 轮 ≈ 4 轮 |
| 64k | 51.1 | 62.7* | **65.3** | 4 轮 |

- 数据：[`f3a_fixed_depth_vs_budget_5bench.csv`](../../results/ouro-paper/findings-data/f3a_fixed_depth_vs_budget_5bench.csv)；事后截断和真实运行的对照：[`f3_posthoc_vs_real_budget.csv`](../../results/ouro-paper/findings-data/f3_posthoc_vs_real_budget.csv)。
- 不限预算时，2 轮比 4 轮多写 28% 的词元（10,849 对 8,478），正确率仍低 15 分（51.1 对 66.1）：轮数少时模型写得更长，但补不回质量。

### 3.2 分基准（初步；导师建议的任务相关证据）

4 轮、不限预算的平均长度：MATH-500 3.1k，AMC23 5.9k，OlympiadBench 7.7k，AIME24 12.3k，AIME25 13.4k（AIME 约为 MATH-500 的 4 倍）。

各预算下最优的固定深度（`task-depth.json`，图 `task-depth.png`）：

| 基准 | 2k | 4k | 8k | 16k | 32k | 64k |
|---|---|---|---|---|---|---|
| MATH-500 | 2 | 2 = 3 | 3 | 3 = 4 | 3 = 4 | 3 = 4 |
| OlympiadBench | 2 = 3 | 2 = 3 | 3 | 3 = 4 | 3 = 4 | 3 = 4 |
| AMC23 | 2 | 2 = 3 | 3 | 3 = 4 | 3 = 4 | 4 |
| AIME24 | 2 = 3 | 2 = 3 | 3 = 4 | 3 = 4 | 3 = 4 | 4 |
| AIME25 | 2 = 3 | 2 = 3 | 2 = 3 | 3 = 4 | 3 = 4 | 3 = 4 |

数据：[`f3b_per_benchmark_accuracy.csv`](../../results/ouro-paper/findings-data/f3b_per_benchmark_accuracy.csv)、[`f3b_per_benchmark_depth_gain.csv`](../../results/ouro-paper/findings-data/f3b_per_benchmark_depth_gain.csv)、[`f3b_per_benchmark_length.csv`](../../results/ouro-paper/findings-data/f3b_per_benchmark_length.csv)。

（只列显著最好的深度；"=" 表示和最好的深度配对差没有显著差异，只比较相邻深度。）

- 3 轮相对 2 轮开始显著更好的预算：MATH-500、OlympiadBench、AMC23、AIME24 都是 8k，AIME25 是 16k。
- 跨基准的差异只是部分显著。以"3 轮比 2 轮多出的收益"计，预算 8k 时 MATH-500 比 AIME25 高 6.8 [+2.8, +11.6]，
  比 AIME24 是 −0.4 [−5.0, +4.0]，没有显著差异（AIME 每年只有 30 题，区间宽）。
- **按任务固定选一个深度几乎没有收益：** 在一半样本上为每个基准选深度、另一半上评估，最多只比所有任务共用一个深度高 0.8 分（预算 4k）。
  所以**不要写**"不同任务应该用不同的固定深度"。

### 3.3 MATH-500 按难度分组（初步；最干净的任务相关证据）

难度标签来自 HuggingFaceH4/MATH-500，按题目顺序逐题核对（500/500 一致），存于 `results/ouro-paper/math500-levels.json`。

| 难度 | 题数 | 4 轮长度 | 2k：3 轮减 2 轮 | 16k：3 轮减 2 轮 |
|---|---|---|---|---|
| 1–2 级 | 133 | 1.4k | −0.8 [−4.4, +2.7] | +3.8 [+0.8, +7.1] |
| 3 级 | 105 | 2.1k | −3.4 [−8.0, +1.3] | +6.9 [+3.1, +11.3] |
| 4 级 | 128 | 3.3k | −7.0 [−11.8, −2.4] | +4.8 [+0.8, +8.9] |
| 5 级 | 134 | 5.6k | −7.7 [−12.3, −3.1] | +11.5 [+6.7, +16.4] |

- 数据：[`f3c_math500_level_accuracy.csv`](../../results/ouro-paper/findings-data/f3c_math500_level_accuracy.csv)、[`f3c_math500_level_depth_gain.csv`](../../results/ouro-paper/findings-data/f3c_math500_level_depth_gain.csv)、[`f3c_math500_L5_vs_L1-2.csv`](../../results/ouro-paper/findings-data/f3c_math500_L5_vs_L1-2.csv)。
- **难题对深度更敏感，两个方向都是：** 预算紧时，多一轮让 5 级题比 1–2 级多亏 6.9 [−12.9, −0.9]；
  预算松时，多一轮让 5 级题多赚 7.8 [+2.1, +13.6]。

### 3.4 Ouro 的退出门对难度和任务不敏感（真实运行，最终）

| | 1–2 级 | 3 级 | 4 级 | 5 级 |
|---|---|---|---|---|
| 加深的词元比例（16k） | 35% | 35% | 34% | 34% |
| 写的词元数（16k） | 1.3k | 1.9k | 2.7k | 3.9k |
| 加深的词元比例（4096） | 36% | 36% | 34% | 36% |

跨基准也一样：4096 下 36–42%，16k 下 34–39%。门只看当前词元，不看题目难度和剩余预算，所以每类题都按差不多的比例加深。
这直接支撑"需要在预算下学习分配"的方法动机。数据：[`f3d_gate_depth_by_task.csv`](../../results/ouro-paper/findings-data/f3d_gate_depth_by_task.csv)。

**建议加在 finding 3 后面的一句：**

> The best balance also depends on the problem. Harder problems need several times more tokens, and they gain the most from extra
> loops when the budget is loose but lose the most when it is tight. Ouro's exit gate does not see this: it deepens about 35% of
> tokens at every difficulty level.

### 待更新（Finding 3）


---

## 更新记录

| 日期 | 内容 |
|---|---|
| 2026-12-30 | F1 配对差拆成 AIME24、AIME25 和两年平均（`f1b_paired_diffs.csv` 加 benchmark 列） |
| 2026-12-30 | F1-b、F1-c 完成（只用 AIME24+25，MATH-500 用户决定不跑）：退出门 − 固定 4 轮 −1.5 [−6.0, +3.1] 没有显著差异；随机加深 − 退出门 −11.7 [−18.8, −5.4]；写入 1.0 |
| 2026-12-30 | 加"实验设置一览"：每个实验的模型、数据、生成方式和 CSV 链接；各小节补 CSV 链接 |
| 2026-12-30 | 取消 F3-f |
| 2026-12-30 | 导出精简数据到 `results/ouro-paper/findings-data/`；取消 F2-b（画图）和 F3-e |
| 2026-12-30 | F1-b、F1-c 精简为 AIME24+25 和 MATH-500 两个测试集，重交为 43023029–43023034 |
| 2026-12-30 | F1-c 一度取消，用户随后决定恢复，重交为 43022949–43022953 |
| 2026-12-30 | 实验统一改名为 F1-a…F3-f / R-1…（见 00 第 5 节），清理已取消的实验 |
| 2026-12-30 | 结构改为 Finding 1、2 不涉及预算；提交 U1（退出门不限预算）和 U4（随机加深不限预算）；M2 取消，M1 降为附录 |
| 2026-12-30 | 测速完成：L/S ≈ 1.01，填入 1.2 |
| 2026-12-29 | 建立文档：汇总 checks.json、cost.json 和新做的分基准、分难度分析（`ouro_task_depth.py`）。M1、M2、M4、M6 未完成 |
