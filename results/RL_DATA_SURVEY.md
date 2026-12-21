# 调研：在 Ouro 上做"按预算"强化学习，该用什么训练和评测数据

2026-12-21。起因：现在的 RL 只用 GSM8K + MATH 训练和评测，太像玩具。这里整理三类资料：在 Ouro / 循环模型上做 RL 的工作、
控制推理长度或预算的 RL 工作、工业界技术报告里的 RL 数据，最后给出方案。论文页面由调研子任务读取，标"未核实"的是没读到原文的。

## 1. 直接相关：在 Ouro / 循环模型上做 RL

| 工作 | 做了什么 | 训练数据 | 评测 | 结果 |
|---|---|---|---|---|
| [Ouro（2510.25741）](https://arxiv.org/abs/2510.25741) 第 4.5 节 | 原作者在 SFT 之后试 RLVR（DAPO、GRPO），固定 4 轮 | [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) | AIME24/25、OlympiadBench、BeyondAIME、HLE、SuperGPQA、GPQA | 没超过 SFT 的模型 |
| [RLTT（2602.10520）](https://arxiv.org/abs/2602.10520)，ICML'26 | 把奖励分配到每一轮的隐状态；对照组是普通 GRPO | MATH 训练集 | MATH500、AIME24、AIME26、BeyondAIME、GSM8K；迁移到 ARC-C、MMLU-ST、GPQA、MBPP | 1.4B 上普通 GRPO 让 MATH500 从 73.2 到 77.4，数学平均 39.6 → 41.7；RLTT 46.0。回答最长 2048 词元，4 轮 |
| [Closing the Loop（2610.00673）](https://arxiv.org/abs/2610.00673) | 自己训的 1.4B 循环模型上做 RLTT | GSM8K、MATH | MMLU-Pro、GPQA-D、GSM8K、MATH500、AIME25/26、OlympiadBench、HumanEval+、MBPP+、LiveCodeBench、IFEval、IFBench、BFCL | 6 次里只有 1 次有效；作者认为 MATH 有 77% 能做对，组内奖励没有差别 |
| [Think-at-Hard（2511.08577）](https://arxiv.org/abs/2511.08577) | 按词元决定是否多算一轮，只做 SFT | 10 万条 Open-R1 Mixture-of-Thoughts（数学、问答、代码各约 1/3） | GSM8K、MATH500、AMC23、AIME25、OlympiadBench、MBPP+、HumanEval+、GPQA-D、MMLU-STEM | — |
| [Huginn（2502.05171）](https://arxiv.org/abs/2502.05171) | 3.5B 循环深度模型，没有 RL；后续工作 LSRL 只在 500 道 GSM8K 上做 GRPO（未核实） | — | — | — |

要点：在 Ouro 上做 RL 的提升都不大（原作者没提升，RLTT 普通 GRPO 约 +2）。它们都没有固定总预算，也不把预算写进提示。

## 2. 直接相关：控制推理长度 / 预算的 RL

| 工作 | 模型 | 训练数据 | 评测 | 长度或预算 |
|---|---|---|---|---|
| [L1 / LCPO（2503.04697）](https://arxiv.org/abs/2503.04697) | DeepScaleR-1.5B | [DeepScaleR-40k](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) | AIME25、MATH、AMC、OlympiadBench；分布外 GPQA、LSAT、MMLU | 目标长度写进提示，训练时从 100–4000 随机取；评测 512 / 1K / 2K / 3.6K |
| [BudgetThinker（2508.17196）](https://arxiv.org/abs/2508.17196) | R1-Distill 1.5B/7B | SFT 4.1 万条；RL 1.4 万条（PRM800K 的 MATH + Eurus-2 的 AMC/AIME） | MATH500、AMC23、AIME24 | 预算写进提示并插入控制词元；RL 预算从 6K 逐步降到 2K |
| [Elastic Reasoning（2505.05315）](https://arxiv.org/abs/2505.05315) | DeepScaleR-1.5B；DeepCoder-14B | 数学 DeepScaleR；代码 DeepCoder 约 2.4 万条 | AIME24、MATH500、AMC、OlympiadBench、Minerva；LiveCodeBench、Codeforces、HumanEval+ | 思考和作答分开给预算，训练时 1K + 1K |
| [ThinkPrune（2504.01296）](https://arxiv.org/abs/2504.01296) | R1-Distill-1.5B 等 | 2470 道 AIME/AMC | MATH500、AIME24、AMC23、OlympiadBench | 长度上限 4K → 3K → 2K |
| [ShorterBetter（2504.21370）](https://arxiv.org/abs/2504.21370) | R1-Distill 1.5B/7B | DeepScaleR-40k | AIME/AMC/Olympiad/Minerva；分布外 MathQA、MMLU、BBH、LiveCodeBench、MBPP、HumanEval | 训练 6K，评测 16K |
| [Training LMs to Reason Efficiently（2502.04463）](https://arxiv.org/abs/2502.04463) | R1-Distill 1.5B/7B | 约 3200 道 NuminaMath | GSM8K、MATH500、AIME24；分布外 CommonsenseQA、BBH | 32K |
| [AdaptThink（2505.13417）](https://arxiv.org/abs/2505.13417) | R1-Distill 1.5B/7B | DeepScaleR-40k | GSM8K、MATH500、AIME24；分布外 MMLU | 16K |
| [Concise Reasoning via RL（2504.05185）](https://arxiv.org/abs/2504.05185) | R1-Distill、Qwen2.5-Math | 只用 4–8 道 MATH 5 级题 | MATH500、AIME24、AMC23、MMLU-STEM | 未核实 |
| [ProRL（2505.24864）](https://arxiv.org/abs/2505.24864)（不控长度，但数据最像我们要的） | R1-Distill-1.5B | 约 13.6 万道：DeepScaleR 数学 4 万、Eurus-2 代码 2.4 万、SCP-116K 理科 2.5 万、Reasoning Gym 逻辑 3.7 万、Llama-Nemotron 指令遵循 1 万 | AIME24/25、AMC、MATH、Minerva、OlympiadBench、HumanEval+、LiveCodeBench、GPQA-D、IFEval、Reasoning Gym | 训练 8K–16K |

要点：1.5B 级别的预算/长度工作，训练集最常用 DeepScaleR-40k；评测一般是 AIME24/25、AMC23、MATH500、OlympiadBench，
再加 GPQA、MMLU 或代码作为分布外检查。只用 GSM8K + MATH 的是 [SimpleRL-Zoo](https://arxiv.org/abs/2503.18892) 和 RLTT 这类。

## 3. Ouro 论文本身的数据

- Thinking 版本的 SFT：约 830 万条，数学 350 万（OpenThoughts3、AceReason-1.1-SFT）、代码 320 万、科学 81 万、对话 77 万；
  最长 32K 词元，训练 2 遍（论文第 4.4 节，表 6）。
- Thinking 版本只测 AIME24/25、OlympiadBench、BeyondAIME、HLE、SuperGPQA、GPQA，不测 MATH500。1.4B、4 轮：AIME24 65.0、
  AIME25 46.3、OlympiadBench 71.6、GPQA 45.5（表 9）。论文没写评测时的最大生成长度和采样次数；用大模型打分。
- 轮数：1.4B 在 4–5 轮最好，1 轮几乎为 0，6–8 轮下降（表 12）。
- 基础模型测 MMLU、MMLU-Pro、BBH、ARC-C、HellaSwag、Winogrande、GSM8K、MATH500、HumanEval(+)、MBPP(+)。

## 4. 工业界技术报告里的 RL 数据

| 报告 | RL 数据 | 难度筛选 | 其他 |
|---|---|---|---|
| [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | 数学 2.6 万、代码 2.5 万、理科选择 2.2 万、逻辑 1.5 万、通用 7.8 万 | 未详述 | 小模型用蒸馏，称小模型做大规模 RL 不如蒸馏 |
| [Qwen3](https://arxiv.org/abs/2505.09388) | 推理 RL 只用 3995 对"难但能学会"的题，之后再做通用 RL | 去掉不用思维链就能答对的题 | 0.6B–30B 都用蒸馏；8B 上在线蒸馏比 RL 好且只用约 1/10 算力 |
| [Kimi k1.5](https://arxiv.org/abs/2501.12599) | 理科、代码、通用推理 | 按 10 次采样的通过率；去掉选择题、判断题、证明题 | 按 (1 − 通过率) 加权采样 |
| [MiMo-7B](https://arxiv.org/abs/2505.07608) | 数学约 10 万、代码约 3 万 | 16 次中通过率 > 90% 的去掉，但保留 10% 简单题 | 代码按测试难度给部分分 |
| [Skywork-OR1](https://arxiv.org/abs/2505.22312) | 数学约 10.5 万、代码 1.37 万 | 去掉全对和全错，之后只剩 37–46% | 每个阶段在线再筛 |
| [AceReason-Nemotron](https://arxiv.org/abs/2505.16400) | 数学约 4.9 万、代码 8520 | 只留 16 次中做对 ≤ 6 次的难题效果更好 | 先数学后代码；代码检查比数学慢约 140 倍 |
| [POLARIS](https://hkunlp.github.io/blog/2025/Polaris) | 数学 5.3 万（DeepScaleR + AReaL） | 去掉 8/8 全对；只留 ≤ 4/8 的反而更差 | 博客，非论文 |
| [Magistral](https://arxiv.org/abs/2506.10910) | 数学 3.8 万（从 69.9 万筛出）、代码 3.5 万 | 16 次通过率两轮筛 | 只训数学也提升代码，反之亦然 |
| [Tülu 3](https://arxiv.org/abs/2411.15124) | GSM8K + MATH + [RLVR-IFeval](https://huggingface.co/datasets/allenai/RLVR-IFeval) 1.5 万，共约 3 万 | 无 | 指令遵循用 Python 规则检查 |
| [OLMo 3 Think](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B) | 数学 3 万、指令遵循 3 万、代码 2.1 万、对话 2.1 万 | 有离线筛选，阈值未核实 | — |
| [DeepCoder](https://www.together.ai/blog/deepcoder) | 代码 2.4 万 | 只留官方解能通过、至少 5 个测试的题 | 只给全对奖励，部分分容易被钻空子 |

所有报告的 RL 生成长度都在 8K–40K，**没有在 512–1024 词元下做的**。

## 5. 判断

1. 难题和短预算冲突：AIME 级别的题在 1K 词元内基本写不完，奖励全为 0。换更难的数据，预算要同时放大到 2K–8K 词元，轮数随预算选
   （预实验：预算大时 3 轮最好）。
2. 固定总预算是我们和 Ouro 原作者、RLTT 的区别，要保留。它们在长预算下训练，提升很小；我们的提升来自"在预算内写完"。
3. 瓶颈是生成速度。官方 vLLM 只到 [v0.26.0](https://pypi.org/project/vllm/0.26.0/) 支持 Ouro（之后在
   [#49786](https://github.com/vllm-project/vllm/pull/49786) 删掉了），循环轮数由配置里的 `total_ut_steps` 决定。

## 6. 方案

- **阶段 0（摸底，正在做）：** 原模型在 2 / 3 / 4 轮 × 1K / 2K / 4K 词元下测 MATH500、AIME24/25、AMC23、OlympiadBench；
  DAPO-17k 和 DeepScaleR 各抽 300 题，2 轮下每题 4 次，看通过率分布。同时安装 vLLM 0.26.0，验证它和我们的实现结果一致。
  GPQA-Diamond 需要 Hugging Face 授权，暂缺。
- **阶段 1：** 训练数据换成 DeepScaleR + DAPO-17k + MATH，按原模型在对应预算下的通过率筛选（去掉全对和全错）；
  预算从 1K / 2K / 4K 词元随机取；奖励和算法不变。
- **阶段 2：** 加入约 15–20% 的 RLVR-IFeval（规则检查，不需要打分模型）。
- **阶段 3（可选）：** 加入约 15% 函数级 Python 代码题（KodCode / AceCode 风格，跑单元测试）。按 AceReason 的经验放在数学之后。
- **评测：** 上面的数学集加 IFEval、MBPP+ / HumanEval+（GPQA-D 拿到授权后加），在 1K / 2K / 4K / 8K 词元的固定预算下画曲线，
  再在长预算下测一次，确认长推理没有变差。

风险：小模型上蒸馏可能比 RL 更好（DeepSeek-R1、Qwen3）；长预算下提升可能很小（Ouro 原作者的 RL 没提升），
所以结果要画成"预算–正确率"曲线；RLTT 和 Closing the Loop 已发表，需要细读并讲清差异。
